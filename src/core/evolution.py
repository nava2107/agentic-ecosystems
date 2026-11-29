"""evolutionary search over communication networks

python src/core/evolution.py --deterministic --runs 30          # fast test without the llm
python src/core/evolution.py --population 6 --generations 5 --runs 3

an individual is a network: eight undirected pairs of agents 0-7 (same budget as the ring)
fitness is the mean accuracy from run_simulation over the training seeds
new networks come from mutation only (move one edge), crossover is not used
selection: the best N_ELITES survive unchanged, the rest are mutated tournament winners
the ring is always part of the first generation as a baseline

two kinds of repetition:
    --seeds        the task cases used as fitness during the search (training cases)
    --runs         independent searches, each with its own rng seed (rng_seed, rng_seed+1, ...)
after the search, the best network of every run and the ring are tested on --test-seeds,
task cases that were never used during evolution, so the comparison is fair

fitness cache: every (network, task seed) pair is simulated once and the accuracy is reused,
also across runs. the llm runs at temperature 0, so a repeat would mostly give the same answer,
but a lucky or unlucky score is kept too. the unseen test cases are there to catch that.

progress is saved after every generation. if a run crashes, --resume <file> loads the saved
scores, replays the search (same rng seeds give the same choices) and only simulates what's new.
"""
import argparse
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from uuid import uuid4

import networkx as nx

import simulation
from simulation import DEFAULT_SAVE_DIR, N_AGENTS, PROJECT_ROOT, build_neighbors, run_simulation

ALL_PAIRS = [[a, b] for a in range(N_AGENTS) for b in range(a + 1, N_AGENTS)]
RING = [[agent, (agent + 1) % N_AGENTS] for agent in range(N_AGENTS)]
N_ELITES = 2
TOURNAMENT_SIZE = 2
MAX_ATTEMPTS = 1000  # max tries for the retry loops so they can't get stuck
SAVE_DIR = PROJECT_ROOT / "results" / "evolution"


def normalize(network):
    # same network, same key: sorted pairs in sorted order
    return sorted(sorted(pair) for pair in network)


def is_valid(network):
    try:
        build_neighbors(network)
        return True
    except ValueError:
        return False


def random_network(rng):
    for _ in range(MAX_ATTEMPTS):
        network = rng.sample(ALL_PAIRS, N_AGENTS)
        if is_valid(network):
            return normalize(network)
    raise RuntimeError("could not find a valid random network")


def mutate(network, rng):
    # removing one edge and adding one that was not there, until the network is valid
    for _ in range(MAX_ATTEMPTS):
        edges = [pair.copy() for pair in network]
        edges.pop(rng.randrange(len(edges)))
        edges.append(rng.choice([pair for pair in ALL_PAIRS if pair not in network]))
        if is_valid(edges):
            return normalize(edges)
    raise RuntimeError(f"could not find a valid mutation of {network}")


def network_measures(network):
    """network measures from lecture 5, to explain why a network scores well"""
    graph = nx.Graph(network)
    degrees = [degree for _, degree in graph.degree()]
    return {
        "diameter": nx.diameter(graph),
        "average_shortest_path": round(nx.average_shortest_path_length(graph), 3),
        "max_degree": max(degrees),
        "degree_sequence": sorted(degrees, reverse=True),
        "max_betweenness": round(max(nx.betweenness_centrality(graph).values()), 3),
        "average_clustering": round(nx.average_clustering(graph), 3),
    }


def simulator_fingerprint():
    """which simulator version made the scores, so we never mix in scores from an older one
    (the hash changes if anything in simulation.py changes, like the prompt or word pool)"""
    code = Path(simulation.__file__).read_bytes()
    return {
        "model": simulation.MODEL,
        "options": dict(simulation.MODEL_OPTIONS),
        "simulation_py_sha256": hashlib.sha256(code).hexdigest(),
    }


def check_settings(population_size, generations, seeds, test_seeds, runs, rng_seed):
    def int_list(values, name):
        if not isinstance(values, (list, tuple)) or not values or \
                any(type(value) is not int for value in values):
            raise ValueError(f"{name} must be a non-empty list of integers")
        if len(set(values)) != len(values):
            raise ValueError(f"{name} contains the same seed twice")

    if type(population_size) is not int or population_size <= N_ELITES:
        raise ValueError(f"population must be an integer larger than {N_ELITES}")
    if type(generations) is not int or generations < 0:
        raise ValueError("generations must be an integer >= 0")
    if type(runs) is not int or runs < 1:
        raise ValueError("runs must be an integer >= 1")
    if type(rng_seed) is not int:
        raise ValueError("rng_seed must be an integer")
    int_list(seeds, "seeds")
    int_list(test_seeds, "test_seeds")
    if set(seeds) & set(test_seeds):
        raise ValueError("test seeds must not be used as training seeds")


def evolve(population_size, generations, seeds, rng_seed, *, client=None, cache=None,
           save_runs=True, on_generation=None):
    """one search. the cache stores accuracy per (network, seed) and can be shared between runs"""
    rng = random.Random(rng_seed)
    cache = {} if cache is None else cache
    new_simulations = 0

    def accuracy(network, seed):
        nonlocal new_simulations
        key = (json.dumps(network), seed)
        if key not in cache:
            run = run_simulation(
                network, task_seed=seed, verbose=False, client=client,
                save_dir=DEFAULT_SAVE_DIR if save_runs else None,
                network_name="evolution",
            )
            cache[key] = run["accuracy"]
            new_simulations += 1
        return cache[key]

    def fitness(network):
        return mean(accuracy(network, seed) for seed in seeds)

    def tournament(scored):
        return max(rng.sample(scored, TOURNAMENT_SIZE), key=lambda item: item[1])[0]

    population = [normalize(RING)]
    for _ in range(MAX_ATTEMPTS):
        if len(population) == population_size:
            break
        candidate = random_network(rng)
        if candidate not in population:
            population.append(candidate)
    else:
        raise RuntimeError("could not fill the first generation with different networks")

    history = []
    duplicates_allowed = 0
    for generation in range(generations + 1):
        scored = sorted(
            ((network, fitness(network)) for network in population),
            key=lambda item: item[1],
            reverse=True,
        )
        history.append({
            "generation": generation,
            "best_fitness": scored[0][1],
            "mean_fitness": mean(score for _, score in scored),
            "unique_networks": len({json.dumps(network) for network in population}),
            "best_network": scored[0][0],
            "population": [{"connections": n, "fitness": s} for n, s in scored],
        })
        print(f"  generation {generation}: best {scored[0][1]:.3f}  "
              f"mean {history[-1]['mean_fitness']:.3f}  "
              f"unique {history[-1]['unique_networks']}/{population_size}", flush=True)
        if on_generation is not None:
            on_generation()
        if generation == generations:
            break

        # the best networks survive as they are, the rest are mutated tournament winners
        # if a child is already in the population we draw a new one, to keep the variety
        population = [network for network, _ in scored[:N_ELITES]]
        while len(population) < population_size:
            for _ in range(MAX_ATTEMPTS):
                child = mutate(tournament(scored), rng)
                if child not in population:
                    break
            else:
                duplicates_allowed += 1  # basically never happens with 8 agents
            population.append(child)

    best_network, best_fitness = max(
        ((entry["best_network"], entry["best_fitness"]) for entry in history),
        key=lambda item: item[1],
    )
    return {
        "rng_seed": rng_seed,
        "best_network": best_network,
        "best_fitness": best_fitness,
        "ring_fitness": fitness(normalize(RING)),
        "new_simulations": new_simulations,
        "duplicates_allowed": duplicates_allowed,
        "history": history,
    }


def test_on_unseen_cases(networks, test_seeds, accuracy):
    """testing the best networks and the ring on task cases evolution never saw"""
    ring = normalize(RING)
    ring_scores = [accuracy(ring, seed) for seed in test_seeds]
    tested = []
    for network in networks:
        scores = [accuracy(network, seed) for seed in test_seeds]
        differences = [a - b for a, b in zip(scores, ring_scores)]
        tested.append({
            "connections": network,
            "test_accuracy_per_seed": scores,
            "test_mean": mean(scores),
            "difference_to_ring_per_seed": differences,
            "mean_difference_to_ring": mean(differences),
            "seeds_better_equal_worse": [
                sum(d > 0 for d in differences),
                sum(d == 0 for d in differences),
                sum(d < 0 for d in differences),
            ],
            "measures": network_measures(network),
        })
    return {
        "test_seeds": list(test_seeds),
        "ring": {
            "test_accuracy_per_seed": ring_scores,
            "test_mean": mean(ring_scores),
            "measures": network_measures(ring),
        },
        "evolved": tested,
    }


def write_json(path, data):
    # writing to a temp file first so a crash can't leave a half-written file
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.replace(temporary, path)


def run_experiment(population_size=6, generations=5, seeds=(1, 2, 3),
                   test_seeds=tuple(range(101, 111)), runs=1, rng_seed=0, *,
                   client=None, deterministic=False, save_path=None, resume=None):
    """runs the independent searches, then tests the best network from each on unseen cases"""
    seeds, test_seeds = list(seeds), list(test_seeds)
    check_settings(population_size, generations, seeds, test_seeds, runs, rng_seed)
    if deterministic and client is None:
        from deterministic_client import DeterministicClient
        client = DeterministicClient()

    settings = {
        "population": population_size,
        "generations": generations,
        "seeds": seeds,
        "test_seeds": test_seeds,
        "runs": runs,
        "rng_seeds": [rng_seed + i for i in range(runs)],
        "elites": N_ELITES,
        "tournament_size": TOURNAMENT_SIZE,
        "mutation": "move one edge, network must stay connected with 8 edges",
        "crossover": None,
        "fitness": "mean accuracy over the training seeds",
        "fitness_cache": "each (network, seed) simulated once, reused across runs",
        "duplicate_offspring": "redrawn, up to MAX_ATTEMPTS times",
        "deterministic": deterministic,
        "simulator": simulator_fingerprint(),
    }

    cache = {}
    if resume is not None:
        saved = json.loads(Path(resume).read_text())
        if saved["settings"]["simulator"] != settings["simulator"]:
            raise ValueError("the simulator has changed since this file was saved, "
                             "so its scores can't be reused")
        if saved["settings"] != settings:
            raise ValueError("the settings must be the same as in the file you resume")
        cache = {(entry["connections"], entry["seed"]): entry["accuracy"]
                 for entry in saved["simulations"]}
        save_path = Path(resume)
        print(f"Resuming with {len(cache)} saved simulations", flush=True)

    if save_path is None:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        label = "deterministic_" if deterministic else ""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        save_path = SAVE_DIR / f"evolution_{label}{timestamp}_{uuid4().hex[:8]}.json"
    save_path = Path(save_path)
    if resume is None and save_path.exists():
        # only --resume is allowed to write over its own file
        raise ValueError(f"{save_path} already exists")

    result = {"settings": settings, "finished": False, "searches": [], "test": None}

    def save():
        result["simulations"] = [
            {"connections": key, "seed": seed, "accuracy": value}
            for (key, seed), value in cache.items()
        ]
        write_json(save_path, result)

    for i in range(runs):
        print(f"\nSEARCH {i + 1}/{runs} (rng seed {rng_seed + i})", flush=True)
        search = evolve(population_size, generations, seeds, rng_seed + i, client=client,
                        cache=cache, save_runs=not deterministic, on_generation=save)
        result["searches"].append(search)
        save()

    def accuracy(network, seed):
        key = (json.dumps(network), seed)
        if key not in cache:
            run = run_simulation(network, task_seed=seed, verbose=False, client=client,
                                 save_dir=None if deterministic else DEFAULT_SAVE_DIR,
                                 network_name="evolution_test")
            cache[key] = run["accuracy"]
        return cache[key]

    print(f"\nTESTING on unseen seeds {test_seeds}", flush=True)
    result["test"] = test_on_unseen_cases(
        [search["best_network"] for search in result["searches"]], test_seeds, accuracy)

    differences = [entry["mean_difference_to_ring"] for entry in result["test"]["evolved"]]
    result["summary"] = {
        "ring_test_mean": result["test"]["ring"]["test_mean"],
        "evolved_test_mean_per_run": [e["test_mean"] for e in result["test"]["evolved"]],
        "mean_difference_to_ring": mean(differences),
        "std_difference_to_ring": stdev(differences) if len(differences) > 1 else None,
        "runs_better_than_ring": sum(d > 0 for d in differences),
        "networks_evaluated": len({key for key, _ in cache}),
    }
    result["finished"] = True
    save()
    print(f"Results saved to: {save_path}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3],
                        help="training task seeds, used as fitness during the search")
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(range(101, 111)),
                        help="unseen task seeds for the final comparison with the ring")
    parser.add_argument("--runs", type=int, default=1, help="number of independent searches")
    parser.add_argument("--rng-seed", type=int, default=0,
                        help="rng seed of the first search, the next ones count up")
    parser.add_argument("--deterministic", action="store_true",
                        help="perfect python forwarding instead of the llm (fast testing)")
    parser.add_argument("--resume", help="evolution file to continue after a crash")
    args = parser.parse_args()

    try:
        result = run_experiment(args.population, args.generations, args.seeds,
                                args.test_seeds, args.runs, args.rng_seed,
                                deterministic=args.deterministic, resume=args.resume)
    except ValueError as error:
        parser.error(str(error))

    summary = result["summary"]
    print(f"\nRing on unseen seeds: {summary['ring_test_mean']:.3f}")
    print("Evolved on unseen seeds: "
          + ", ".join(f"{score:.3f}" for score in summary["evolved_test_mean_per_run"]))
    print(f"Mean difference to ring: {summary['mean_difference_to_ring']:+.3f}")
    print(f"Runs better than the ring: {summary['runs_better_than_ring']}/{args.runs}")
    print(f"Networks evaluated: {summary['networks_evaluated']}")


if __name__ == "__main__":
    main()
