"""Offline stand-in for the Ollama client: merges records with plain Python.

It follows the same rule the system prompt gives the model, so any network
can be checked without the LLM:

    from deterministic_client import DeterministicClient
    run_simulation(connections, task_seed=1, client=DeterministicClient())

The result should match expected_forwarding_accuracy(...) exactly.
"""
import json
from types import SimpleNamespace

from simulation import POSITIONS


class DeterministicClient:
    backend = "deterministic-forwarding"

    def chat(self, model, messages, format=None, options=None):
        records = json.loads(messages[-1]["content"])["records_to_combine"]
        merged = {}
        for position in POSITIONS:
            words = {record[position] for record in records if record[position] is not None}
            # One word -> keep it. No word or conflicting words -> null.
            merged[position] = words.pop() if len(words) == 1 else None
        return SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(merged)),
            prompt_eval_count=None,
            eval_count=None,
        )
