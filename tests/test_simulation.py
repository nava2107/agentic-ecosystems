"""Handoff checks for src/core/simulation.py (no Ollama needed).

Run from the project folder:  python -m pytest tests -q
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "core"))

import simulation  # noqa: E402
from deterministic_client import DeterministicClient  # noqa: E402
from simulation import POSITIONS, build_neighbors, measure, run_simulation  # noqa: E402

NETWORKS = Path(__file__).resolve().parents[1] / "networks"
RING = json.loads((NETWORKS / "ring.json").read_text())
STAR = json.loads((NETWORKS / "star.json").read_text())


def run(connections, seed=1, client=None, **kwargs):
    return run_simulation(connections, task_seed=seed, verbose=False,
                          client=client or DeterministicClient(), save_dir=None, **kwargs)


class FixedReplyClient:
    """Fake model that always answers with the same text."""
    backend = "test"

    def __init__(self, content):
        self.content = content

    def chat(self, **kwargs):
        return SimpleNamespace(message=SimpleNamespace(content=self.content))


# ---- deterministic forwarding --------------------------------------------

def test_ring_forwarding_matches_theory():
    result = run(RING)
    assert result["accuracy_by_round"] == [0.125, 0.375, 0.625, 0.875]
    assert result["accuracy_by_round"] == result["ideal_accuracy_by_round"]
    assert result["invalid_responses"] == 0


def test_default_ring_equals_ring_file():
    a, b = run(None), run(RING)
    assert a["history"] == b["history"]
    assert a["neighbors"] == b["neighbors"]


def test_star_forwarding_matches_theory():
    result = run(STAR)
    assert result["accuracy_by_round"] == result["ideal_accuracy_by_round"]
    assert result["accuracy_by_round"][2:] == [1.0, 1.0]  # diameter 2
    assert result["complete_agents"] == 8


# ---- fresh states between runs -------------------------------------------

def strip_timing(result):
    return {k: v for k, v in result.items() if k not in ("elapsed_seconds", "environment")}


def test_runs_are_independent():
    first = run(RING, seed=1)
    run(STAR, seed=2)
    first["history"][0]["states"][0]["position_1"] = "tampered"
    again = run(RING, seed=1)
    assert again["history"][0]["states"][0]["position_1"] != "tampered"
    assert strip_timing(again) == strip_timing(run(RING, seed=1))


def test_seed_changes_task_but_same_seed_repeats():
    assert run(RING, seed=1)["answer"] == run(RING, seed=1)["answer"]
    assert run(RING, seed=1)["answer"] != run(RING, seed=2)["answer"]


@pytest.mark.parametrize("seed", ["1", 1.0, True, None])
def test_seed_must_be_integer(seed):
    with pytest.raises(ValueError):
        run(RING, seed=seed)


# ---- network validation --------------------------------------------------

BAD_NETWORKS = {
    "too_few": RING[:7],
    "too_many": RING + [[0, 4]],
    "self_loop": RING[:7] + [[3, 3]],
    "duplicate": RING[:7] + [[1, 0]],
    "out_of_range": RING[:7] + [[0, 8]],
    "negative": RING[:7] + [[-1, 2]],
    "bool": RING[:7] + [[True, 7]],
    "float": RING[:7] + [[7.0, 0]],
    "not_a_pair": RING[:7] + [[0, 1, 2]],
    "disconnected": [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4]],
    "not_a_list": "ring",
}


@pytest.mark.parametrize("name", BAD_NETWORKS)
def test_invalid_networks_rejected_before_model_calls(name):
    class MustNotBeCalled:
        backend = "test"

        def chat(self, **kwargs):
            raise AssertionError("model was called")

    with pytest.raises(ValueError):
        run(BAD_NETWORKS[name], client=MustNotBeCalled())


def test_row_order_does_not_change_neighbours():
    assert build_neighbors(list(reversed(STAR))) == build_neighbors(STAR)
    assert build_neighbors([[b, a] for a, b in RING]) == build_neighbors(RING)


# ---- scoring -------------------------------------------------------------

def test_measure():
    answer = {p: f"w{i}" for i, p in enumerate(POSITIONS)}
    states = {agent: {p: None for p in POSITIONS} for agent in range(8)}
    states[0] = dict(answer)                                   # 8 correct
    states[1] = {**answer, "position_1": "wrong"}              # 7 correct
    states[2]["position_2"] = answer["position_2"]             # 1 correct
    states[3]["position_1"] = answer["position_2"]             # wrong slot: 0
    scores = measure(states, answer)
    assert scores["accuracy"] == (8 + 7 + 1) / 64
    assert scores["complete_agents"] == 1


# ---- error handling and the communication budget -------------------------

def test_malformed_output_is_invalid_and_keeps_state():
    result = run(RING, client=FixedReplyClient("not json"))
    assert result["invalid_responses"] == 24
    assert result["accuracy_by_round"] == [0.125] * 4


def test_oversized_output_is_invalid():
    huge = json.dumps({p: "x" * 100 for p in POSITIONS})
    result = run(RING, client=FixedReplyClient(huge))
    assert result["invalid_responses"] == 24
    assert result["communication"]["largest_message_chars"] <= simulation.MAX_MESSAGE_CHARS


def test_connection_errors_abort_and_save_nothing(tmp_path):
    class Broken:
        backend = "test"

        def chat(self, **kwargs):
            raise ConnectionError("Ollama is down")

    with pytest.raises(ConnectionError):
        run_simulation(RING, task_seed=1, verbose=False, client=Broken(), save_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_every_valid_network_fits_the_context():
    # With 8 edges the largest possible degree is 7 (star).
    budget = simulation.check_context_budget(build_neighbors(STAR))
    assert budget["max_incoming_messages"] == 7
    assert budget["worst_case_prompt_tokens"] <= budget["available_prompt_tokens"]


def test_context_overflow_rejected(monkeypatch):
    monkeypatch.setitem(simulation.MODEL_OPTIONS, "num_ctx", 1024)
    with pytest.raises(ValueError):
        run(STAR)


def test_underestimated_prompt_tokens_abort():
    class Overcounting(DeterministicClient):
        def chat(self, **kwargs):
            response = super().chat(**kwargs)
            response.prompt_eval_count = 10_000
            return response

    with pytest.raises(RuntimeError):
        run(RING, client=Overcounting())


def test_communication_is_measured_identically_for_networks():
    ring, star = run(RING), run(STAR)
    for result in (ring, star):
        comm = result["communication"]
        assert comm["max_message_chars_allowed"] == simulation.MAX_MESSAGE_CHARS
        assert comm["message_deliveries"] == 16 * 3  # 8 edges, both directions, 3 rounds
        assert comm["total_message_chars"] == sum(comm["message_chars_per_round"])
    assert star["communication"]["max_incoming_messages"] == 7


# ---- logging -------------------------------------------------------------

def test_saved_file_contains_everything(tmp_path):
    result = run_simulation(STAR, task_seed=3, verbose=False, client=DeterministicClient(),
                            save_dir=tmp_path, network_name="star")
    files = list(tmp_path.glob("run_star_seed3_*.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text())
    for key in ("system_prompt", "model", "model_info", "settings", "connections",
                "connections_input", "task_seed", "communication", "accuracy",
                "history", "calls", "answer", "environment"):
        assert key in saved, key
    assert saved["system_prompt"] == simulation.SYSTEM_PROMPT
    assert saved["settings"]["options"] == simulation.MODEL_OPTIONS
    assert saved["connections_input"] == STAR
    assert len(saved["calls"]) == 24
    assert saved["accuracy"] == result["accuracy"]
    # The exact user prompt of every call is stored.
    first = saved["calls"][0]
    assert json.loads(first["user_prompt"])["records_to_combine"][-1] == \
        saved["history"][0]["states"][str(first["agent"])]


# ---- run information -----------------------------------------------------

class FakeOllamaClient(DeterministicClient):
    """Pretends to be Ollama (backend 'ollama') so the saved run information can be checked."""
    backend = "ollama"

    def __init__(self, version="0.0.test", size=4_000, size_vram=3_000):
        self._client = SimpleNamespace(
            get=lambda path: SimpleNamespace(json=lambda: {"version": version}))
        self.size, self.size_vram = size, size_vram

    def list(self):
        return SimpleNamespace(models=[
            SimpleNamespace(model=simulation.MODEL, digest="sha256:test", details=None)])

    def ps(self):
        return SimpleNamespace(models=[SimpleNamespace(
            model=simulation.MODEL, size=self.size, size_vram=self.size_vram)])

    def chat(self, **kwargs):
        response = super().chat(**kwargs)
        response.prompt_eval_count = 1  # always below the estimate
        return response


def test_offline_run_is_labelled_as_test():
    result = run(RING)
    assert result["run_type"] == "offline-test"
    assert result["llm_calls"] == 0
    assert result["model_calls"] == 24
    env = result["environment"]
    assert env["ollama_server_version"] is None
    assert env["model_placement"] is None
    assert result["settings"]["ollama_host"] is None


def test_llm_run_records_server_and_hardware():
    result = run(RING, client=FakeOllamaClient())
    assert result["run_type"] == "llm"
    assert result["llm_calls"] == 24
    env = result["environment"]
    assert env["ollama_server_version"] == "0.0.test"
    assert env["model_placement"] == {
        "size_bytes": 4_000, "size_vram_bytes": 3_000, "gpu_fraction": 0.75}
    for key in ("system", "machine", "cpu", "cpu_count", "memory_bytes"):
        assert key in env["hardware"], key
    assert result["model_info"]["digest"] == "sha256:test"


def test_missing_server_information_does_not_stop_run():
    client = FakeOllamaClient()
    client._client = None  # version request fails
    client.ps = lambda: (_ for _ in ()).throw(ConnectionError("ps failed"))
    result = run(RING, client=client)
    assert result["environment"]["ollama_server_version"] is None
    assert result["environment"]["model_placement"] is None
    assert result["accuracy"] == result["ideal_accuracy_by_round"][-1]


def test_saved_file_describes_the_run(tmp_path):
    run_simulation(RING, task_seed=2, verbose=False, client=FakeOllamaClient(),
                   save_dir=tmp_path, network_name="ring")
    saved = json.loads(next(tmp_path.glob("run_ring_seed2_*.json")).read_text())
    assert saved["run_type"] == "llm"
    assert saved["environment"]["ollama_server_version"] == "0.0.test"
    assert saved["environment"]["hardware"]["cpu_count"] is not None
    assert saved["communication"]["message_deliveries"] == 48
