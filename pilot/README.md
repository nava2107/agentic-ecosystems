# Pilot experiments

These are the early tests we ran before adding evolution (report Section 4.1, Table 1). The goal was to check that the simulation works and to find a model, prompt and record format that let the agents merge records reliably. The scripts here are old versions and were changed between runs, so they do not exactly reproduce every log. The final code is in `src/core/`.

Accuracy is the share of correct words at the correct positions over all 8 agents after 3 rounds. With perfect merging, the ring reaches 0.875 (12.5% → 37.5% → 62.5% → 87.5%), since the agent on the opposite side is 4 steps away.

## 1. First checks (qwen2.5:3b)

| Script | What it tests | Result |
|---|---|---|
| `scripts/check_model.py` | Python → Ollama → model works | model answered |
| `scripts/two_agents.py` | one agent sends weather info, the other uses it | basic communication works |
| `scripts/three_agents.py` | chain A–B–C, only A knows the info | info moves one link per round (B in round 1, C in round 2) |

## 2. First 8-agent ring (qwen2.5:3b)

Script: `scripts/ring_baseline_old.py`. Fixed message (`maple | river | cobalt | lantern | meadow | silver | pebble | sunrise`), agent i knows word i, records as plain lists, prompt separates the agent's own record (`your_current_slots`) from `received_messages`. No log file was saved; the results are written up in `pilot_results.md`.

- Accuracy by round: 0.125 → 0.156 → 0.203 → **0.234** (expected 0.875)
- The model moved words to wrong positions, dropped words and forgot its own word, even though all answers passed the format check (0 invalid)
- The same run with Python merging gave exactly the expected values, so the communication code was correct and the problem was the LLM merge

## 3. Record format and prompt changes

Script: `scripts/ring_baseline.py` (changed over time). Records now use labelled positions (`position_1` … `position_8`) and all records go into one `records_to_combine` list. According to our notes, the labelled positions alone did not help; removing the difference between the agent's own record and the received records did.

| Log | Model | Words | Prompt | Accuracy |
|---|---|---|---|---|
| `logs/ring_3b_01.txt` | qwen2.5:3b | fixed message | short merge prompt | 0.719 |
| `logs/ring_7b_01.txt` | qwen2.5:7b | fixed message | short merge prompt | 0.859 |
| `logs/ring_7b_seed1_01.txt` | qwen2.5:7b | random, 32-word pool | short merge prompt | 0.797 |
| `logs/ring_7b_seed2_01.txt` | qwen2.5:7b | random, 32-word pool | short merge prompt | 0.750 |
| `logs/ring_7b_seed3_01.txt` | qwen2.5:7b | random, 32-word pool | short merge prompt | 0.766 |
| `logs/nature_7b_original_seed1.txt` | qwen2.5:7b | random, 20 nature words | short merge prompt | 0.703 |
| `logs/nature_7b_simple_seed1.txt` | qwen2.5:7b | random, 20 nature words | step-by-step prompt | 0.781 |
| `logs/nature_llama31_8b_simple_seed1.txt` | llama3.1:8b | random, 20 nature words | step-by-step prompt | 0.875 |
| `logs/nature_llama31_8b_simple_seed2.txt` | llama3.1:8b | random, 20 nature words | step-by-step prompt | 0.859 |
| `logs/nature_llama31_8b_simple_seed3.txt` | llama3.1:8b | random, 20 nature words | step-by-step prompt | 0.859 |

"Random" means the 8 words and the position each agent starts with are drawn from the task seed. The step-by-step prompt is the one used in the final model. llama3.1:8b with this prompt got close to the ring's cap of 0.875, so we kept this setup.

## 4. Checks after moving the code to `src/core/`

| Log | What it tests | Accuracy |
|---|---|---|
| `logs/llama_ring_from_file_seed1_01.txt` | ring loaded from `networks/ring.json` | 0.875 |
| `logs/llama_ring_callable_seed1_01.txt` | same run through the reusable `run_simulation` function | 0.875 |

Both match the earlier llama3.1:8b result on seed 1, so the refactored code behaves the same.

Early JSON runs from the new code, in an older output format. All seeds were run again later with the final format, and those runs are in `results/runs/`.

| Log | What it tests | Accuracy |
|---|---|---|
| `logs/run_seed1_20261025T174037_a1921e44….json` | first run saved as JSON by `run_simulation` (ring) | 0.875 |
| `logs/run_ring_seed1_20261122T124338_a95e5800….json` | ring, llama3.1:8b | 0.875 |
| `logs/run_star_seed1_20261122T124530_0af7fe0f….json` | star + 1 edge, llama3.1:8b | 1.0 |
| `logs/run_ring_deterministic_seed1_20261122T124127_81149c7e….json` | ring, perfect forwarding (no LLM) | 0.875 |
| `logs/run_star_deterministic_seed1_20261122T124127_52d6d068….json` | star + 1 edge, perfect forwarding (no LLM) | 1.0 |
