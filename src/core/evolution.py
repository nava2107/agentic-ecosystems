"""evolutionary search over communication networks

python src/core/evolution.py --population 6 --generations 5 --seeds 1

an individual is a network: eight undirected pairs of agent IDs 0..7
fitness is the mean accuracy from run_simulation over the given task seeds
new networks come from mutation only (move one edge), crossover is not used
the ring is always part of the first generation as a baseline
each simulation is still saved by run_simulation in results/runs
the evolution summary is saved in results/evolution
"""
import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from simulation import N_AGENTS, build_neighbors, run_simulation

ALL_PAIRS = [[a, b] for a in range(N_AGENTS) for b in range(a + 1, N_AGENTS)]
RING = [[agent, (agent + 1) % N_AGENTS] for agent in range(N_AGENTS)]
N_ELITES = 2
TOURNAMENT_SIZE = 2


def normalize(network):
    # Same network, same key: sorted pairs in sorted order.
    return sorted(sorted(pair) for pair in network)


def is_valid(network):
    try:
        build_neighbors(network)
        return True
    except ValueError:
        return False


def random_network(rng):
    while True:
        network = rng.sample(ALL_PAIRS, N_AGENTS)
        if is_valid(network):
            return normalize(network)


def mutate(network, rng):
    # Remove one edge and add one that was not there, until the network is valid.
    while True:
        edges = [pair.copy() for pair in network]
        edges.pop(rng.randrange(len(edges)))
        edges.append(rng.choice([pair for pair in ALL_PAIRS if pair not in network]))
        if is_valid(edges):
            return normalize(edges)


def evolve(population_size, generations, seeds, rng_seed, *, client=None):
    rng = random.Random(rng_seed)
    cache = {}

    def fitness(network):
        key = json.dumps(network)
        if key not in cache:
            runs = [
                run_simulation(network, task_seed=seed, verbose=False, client=client)
                for seed in seeds
            ]
            cache[key] = mean(run["accuracy"] for run in runs)
            print(f"  {network} -> {cache[key]:.3f}", flush=True)
        return cache[key]

    def tournament(scored):
        return max(rng.sample(scored, TOURNAMENT_SIZE), key=lambda item: item[1])[0]

    population = [normalize(RING)]
    while len(population) < population_size:
        candidate = random_network(rng)
        if candidate not in population:
            population.append(candidate)

    history = []
    for generation in range(generations + 1):
        print(f"\nGENERATION {generation}", flush=True)
        scored = sorted(
            ((network, fitness(network)) for network in population),
            key=lambda item: item[1],
            reverse=True,
        )
        history.append({
            "generation": generation,
            "best_fitness": scored[0][1],
            "mean_fitness": mean(score for _, score in scored),
            "best_network": scored[0][0],
            "population": [{"connections": n, "fitness": s} for n, s in scored],
        })
        print(f"Best: {scored[0][1]:.3f}  Mean: {history[-1]['mean_fitness']:.3f}", flush=True)
        if generation == generations:
            break

        # The best networks survive unchanged; the rest are mutated tournament winners.
        population = [network for network, _ in scored[:N_ELITES]]
        while len(population) < population_size:
            population.append(mutate(tournament(scored), rng))

    best_key = max(cache, key=cache.get)
    return {
        "settings": {
            "population": population_size,
            "generations": generations,
            "seeds": seeds,
            "rng_seed": rng_seed,
            "elites": N_ELITES,
            "tournament_size": TOURNAMENT_SIZE,
        },
        "best_network": json.loads(best_key),
        "best_fitness": cache[best_key],
        "ring_fitness": cache[json.dumps(normalize(RING))],
        "networks_evaluated": len(cache),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--rng-seed", type=int, default=0, help="Seed for the evolution itself.")
    args = parser.parse_args()
    if args.population <= N_ELITES:
        parser.error(f"--population must be larger than {N_ELITES}.")

    result = evolve(args.population, args.generations, args.seeds, args.rng_seed)
    print(f"\nBest network: {result['best_network']}")
    print(f"Best fitness: {result['best_fitness']:.3f} (ring: {result['ring_fitness']:.3f})")
    print(f"Networks evaluated: {result['networks_evaluated']}")

    folder = Path("results/evolution")
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    output_path = folder / f"evolution_{timestamp}.json"
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
