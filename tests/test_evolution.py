"""tests for src/core/evolution.py, using the deterministic client so ollama is not needed

run from the project folder: python -m pytest tests -q
"""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "core"))

import evolution
from deterministic_client import DeterministicClient
from evolution import RING, is_valid, mutate, normalize, random_network, run_experiment
from simulation import expected_forwarding_accuracy, build_neighbors


class CountingClient(DeterministicClient):
    """deterministic client that counts how many model calls were made"""

    def __init__(self):
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        return super().chat(**kwargs)


def small(tmp_path, **kwargs):
    settings = dict(population_size=4, generations=3, seeds=[1, 2], test_seeds=[101, 102],
                    runs=2, rng_seed=0, deterministic=True,
                    save_path=tmp_path / "evolution.json")
    settings.update(kwargs)
    return run_experiment(**settings)


def test_mutation_moves_exactly_one_edge_and_stays_valid():
    rng = random.Random(0)
    network = normalize(RING)
    for _ in range(200):
        child = mutate(network, rng)
        assert is_valid(child) and len(child) == 8
        assert len({tuple(p) for p in network} - {tuple(p) for p in child}) == 1
        network = child


def test_random_networks_are_valid():
    rng = random.Random(1)
    for _ in range(50):
        assert is_valid(random_network(rng))


def test_populations_have_no_duplicates(tmp_path):
    result = small(tmp_path, population_size=6, generations=5)
    for search in result["searches"]:
        for generation in search["history"]:
            assert generation["unique_networks"] == 6
        assert search["duplicates_allowed"] == 0


def test_ring_is_in_first_generation(tmp_path):
    result = small(tmp_path)
    for search in result["searches"]:
        first = [entry["connections"] for entry in search["history"][0]["population"]]
        assert normalize(RING) in first


def test_best_fitness_never_drops_with_elitism(tmp_path):
    result = small(tmp_path, generations=6)
    for search in result["searches"]:
        best = [generation["best_fitness"] for generation in search["history"]]
        assert best == sorted(best)


def test_fitness_matches_perfect_forwarding(tmp_path):
    # with the deterministic client every network scores exactly its ideal accuracy
    result = small(tmp_path)
    for search in result["searches"]:
        ideal = expected_forwarding_accuracy(build_neighbors(search["best_network"]))[-1]
        assert search["best_fitness"] == pytest.approx(ideal)
    assert result["test"]["ring"]["test_mean"] == pytest.approx(0.875)


def test_independent_runs_use_different_rng_seeds(tmp_path):
    result = small(tmp_path, runs=3, rng_seed=10)
    assert [s["rng_seed"] for s in result["searches"]] == [10, 11, 12]
    assert result["settings"]["rng_seeds"] == [10, 11, 12]
    assert len(result["test"]["evolved"]) == 3


def test_same_rng_seed_repeats_the_search(tmp_path):
    a = small(tmp_path, save_path=tmp_path / "a.json")
    b = small(tmp_path, save_path=tmp_path / "b.json")
    assert a["searches"] == b["searches"]


def test_test_uses_only_unseen_seeds(tmp_path):
    result = small(tmp_path)
    test = result["test"]
    assert test["test_seeds"] == [101, 102]
    for entry in test["evolved"]:
        assert len(entry["test_accuracy_per_seed"]) == 2
        assert sum(entry["seeds_better_equal_worse"]) == 2
        assert "diameter" in entry["measures"]


def test_each_network_and_seed_is_simulated_once(tmp_path):
    client = CountingClient()
    result = small(tmp_path, client=client)
    pairs = result["simulations"]
    assert len(pairs) == len({(p["connections"], p["seed"]) for p in pairs})
    assert client.calls == 24 * len(pairs)  # 24 model calls per simulation


@pytest.mark.parametrize("bad", [
    dict(population_size=2),
    dict(generations=-1),
    dict(runs=0),
    dict(seeds=[]),
    dict(seeds=[1, 1]),
    dict(seeds=[1, 101]),          # overlaps with the test seeds
    dict(test_seeds=[1.5]),
    dict(rng_seed="0"),
])
def test_bad_settings_rejected_before_any_simulation(tmp_path, bad):
    client = CountingClient()
    with pytest.raises(ValueError):
        small(tmp_path, client=client, **bad)
    assert client.calls == 0


def test_progress_is_saved_during_the_search(tmp_path, monkeypatch):
    path = tmp_path / "evolution.json"
    original = evolution.evolve
    snapshots = []

    def watching_evolve(*args, **kwargs):
        def on_generation():
            kwargs["on_generation"]()
            snapshots.append(json.loads(path.read_text()))
        return original(*args, **{**kwargs, "on_generation": on_generation})

    monkeypatch.setattr(evolution, "evolve", watching_evolve)
    small(tmp_path, save_path=path, runs=1, generations=3)
    assert len(snapshots) == 4  # generation 0 to 3
    assert all(snapshot["finished"] is False for snapshot in snapshots)
    assert len(snapshots[-1]["simulations"]) > len(snapshots[0]["simulations"]) - 1
    assert json.loads(path.read_text())["finished"] is True


def test_resume_replays_without_new_simulations(tmp_path):
    path = tmp_path / "evolution.json"
    first = small(tmp_path, save_path=path)
    client = CountingClient()
    again = small(tmp_path, save_path=None, resume=path, client=client)
    assert client.calls == 0
    for a, b in zip(again["searches"], first["searches"]):
        assert a["history"] == b["history"]
        assert a["new_simulations"] == 0  # everything came from the saved file


def test_resume_with_other_settings_rejected(tmp_path):
    path = tmp_path / "evolution.json"
    small(tmp_path, save_path=path)
    with pytest.raises(ValueError):
        small(tmp_path, save_path=None, resume=path, generations=4)


def test_resume_refuses_scores_from_a_changed_simulator(tmp_path):
    path = tmp_path / "evolution.json"
    small(tmp_path, save_path=path)
    saved = json.loads(path.read_text())
    saved["settings"]["simulator"]["simulation_py_sha256"] = "older version"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="simulator has changed"):
        small(tmp_path, save_path=None, resume=path)


def test_new_experiment_never_overwrites_a_file(tmp_path):
    path = tmp_path / "evolution.json"
    path.write_text("earlier result")
    with pytest.raises(ValueError):
        small(tmp_path, save_path=path)
    assert path.read_text() == "earlier result"


def test_default_file_names_are_unique(tmp_path, monkeypatch):
    monkeypatch.setattr(evolution, "SAVE_DIR", tmp_path)
    small(tmp_path, save_path=None, runs=1, generations=0)
    small(tmp_path, save_path=None, runs=1, generations=0)
    assert len(list(tmp_path.glob("evolution_deterministic_*.json"))) == 2
