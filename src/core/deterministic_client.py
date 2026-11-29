"""fake ollama client that merges the records in plain python instead of using the llm

follows the same rules as the system prompt, so we can test any network without ollama:
- from deterministic_client import DeterministicClient
- run_simulation(connections, task_seed=1, client=DeterministicClient())

the result should be exactly the same as expected_forwarding_accuracy(...)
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
            # one word: keep it, no word or two different words: null
            merged[position] = words.pop() if len(words) == 1 else None
        return SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(merged)),
            prompt_eval_count=None,
            eval_count=None,
        )
