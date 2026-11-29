# PILOT EXPERIMENT 
**PILOT RESULT RUN 1**
## Goal
Checking if the simulation actually works before adding evolution.
## Quick checks

Tested Python -> Ollama -> qwen2.5:3b.

2 agents:
- one agent sent weather info
- other agent could use it
> basic communication works

3-agent chain:
- R0: only A knows info
- R1: B gets it
- R2: C gets it through B

> propagation looked correct here
> seems to follow 1 edge / round

## 8-agent ring test

### Setup

- qwen2.5:3b
- Ollama
- 8 agents
- ring network
- 2 neighbours each
- 8 edges total
- 3 communication rounds
- temp = 0
- max tokens = 128
- context = 2048

message: `maple | river | cobalt | lantern | meadow | silver | pebble | sunrise`
each agent starts with 1 word in the correct position
initial states are assigned directly in Python

then each round:
1. agent gets neighbours' states from previous round
2. LLM merges info
3. all agents update at the same time

LLM never gets the full answer

## What should happen
Ring = info spreads 1 step left + right each round.

| Round | words known / agent | expected accuracy |
| 0 | 1/8 | 12.5% |
| 1 | 3/8 | 37.5% |
| 2 | 5/8 | 62.5% |
| 3 | 7/8 | 87.5% |

opposite agent is 4 edges away
> 3 rounds cannot give everyone all 8 words

## What happened

| Round | accuracy | fully correct agents |
| 0 | 12.5% | 0/8 |
| 1 | 15.6% | 0/8 |
| 2 | 20.3% | 0/8 |
| 3 | 23.4% | 0/8 |

other:
- invalid structure: 0
- LLM calls: 24
- message deliveries: 48
- runtime: 29.2 sec
- ~1.22 sec / model call

> runtime only for this test

## Problem (FIXED)

LLM is "bad" at merging the states
- moves words to wrong positions
- drops info
- forgets words it already knew
- sometimes writes `"null"` instead of actual `null`

example: 
agent 1 originally had:
`[null, river, null, ...]`
after round 1:
- `"river"` -> position 1
- `"cobalt"` -> position 2
> ended up with 0 correctly positioned words...

## Validator problem

Validator only checks:
- list has 8 items
- item = string OR null
so `invalid responses = 0` does not mean the outputs were correct

## Current conclusion

simulation communication looked correct in the tiny 2/3-agent tests, but 8-agent test performed way below expected

most obvious issue rn:
> qwen2.5:3b + current prompt/state format does not reliably preserve + merge information

## Next tests

### 1. No LLM / Python merge

replacing LLM update with deterministic Python merge
Expected: `12.5% -> 37.5% -> 62.5% -> 87.5%`
 --> WORKS CORRECTLY

### 2. Label positions explicitly

Instead of: `[null, "river", null, ...]`, trying something like:

```json
{
  "position_1": null,
  "position_2": "river",
  "position_3": null
}
```
>maybe easier for LLM to keep positions fixed?
--> DIDNT WORK, HOWEVER REMOVING THE DISCTINCTION BETWEEN “my record” AND “received records” WORKED


**PILOT RESULT RUN 2**
the later pilot runs (labelled positions, new prompt, random words, switch to llama3.1:8b) are summarised in `README.md` in this folder, with the log files in `logs/`.