import json
from time import perf_counter

import argparse
import random

from ollama import Client

client = Client(host="http://localhost:11434", timeout=180.0)

# MODEL = "qwen2.5:7b"
MODEL = "llama3.1:8b"
N_AGENTS = 8
N_ROUNDS = 3

POSITIONS = [f"position_{i}" for i in range(1, 9)]

# OLD SETUP: fixed words and starting assignments
# answer = dict(zip(POSITIONS, [
#     "maple", "river", "cobalt", "lantern",
#     "meadow", "silver", "pebble", "sunrise",
# ]))

# # Each agent initially knows one word at its correct position.
# states = {}

# for agent in range(N_AGENTS):
#     record = {position: None for position in POSITIONS}
#     own_position = POSITIONS[agent]
#     record[own_position] = answer[own_position]
#     states[agent] = record


# CURRENT SETUP: random words and assignments, repeatable using a seed
# tested with these three:
# python -u src/ring_baseline.py --seed 1 2>&1 | tee results/ring_7b_seed1_01.txt
# python -u src/ring_baseline.py --seed 2 2>&1 | tee results/ring_7b_seed2_01.txt
# python -u src/ring_baseline.py --seed 3 2>&1 | tee results/ring_7b_seed3_01.txt
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=1)
parser.add_argument(
    "--network",
    help="Optional JSON file listing undirected connections; default is the ring.",
)
args = parser.parse_args()

rng = random.Random(args.seed)

# word_pool = [
#     "maple", "river", "cobalt", "lantern",
#     "meadow", "silver", "pebble", "sunrise",
#     "apple", "bridge", "candle", "desert",
#     "eagle", "forest", "garden", "harbor",
#     "island", "jacket", "kitten", "lemon",
#     "marble", "needle", "ocean", "pencil",
#     "rabbit", "saddle", "temple", "valley",
#     "window", "yellow", "basket", "cloud",
# ]

word_pool = [
    "sun", "moon", "star", "sky", "rain",
    "wind", "snow", "cloud", "leaf", "tree",
    "rock", "stone", "sand", "mud", "fire",
    "ice", "wave", "river", "lake", "hill",
]

# Select eight different words for this run.
selected_words = rng.sample(word_pool, N_AGENTS)
answer = dict(zip(POSITIONS, selected_words))

# Shuffle which message position each agent initially knows.
starting_positions = POSITIONS.copy()
rng.shuffle(starting_positions)

states = {}

for agent in range(N_AGENTS):
    record = {position: None for position in POSITIONS}
    own_position = starting_positions[agent]
    record[own_position] = answer[own_position]
    states[agent] = record

print(f"Seed: {args.seed}")

# Each pair in a network file is one two-way connection.
def load_neighbors(network_file):
    if network_file is None:
        # Preserve the original ring AND its message ordering.
        return {
            agent: [(agent - 1) % N_AGENTS, (agent + 1) % N_AGENTS]
            for agent in range(N_AGENTS)
        }

    with open(network_file, encoding="utf-8") as handle:
        connections = json.load(handle)

    if not isinstance(connections, list) or len(connections) != 8:
        raise ValueError("The network must contain exactly eight connections.")

    result = {agent: [] for agent in range(N_AGENTS)}
    seen = set()

    for pair in connections:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Each connection must contain two agent numbers.")
        a, b = pair
        if any(type(node) is not int or not 0 <= node < N_AGENTS for node in pair):
            raise ValueError("Agent numbers must be integers from 0 to 7.")
        if a == b:
            raise ValueError("An agent cannot connect to itself.")
        edge = tuple(sorted(pair))
        if edge in seen:
            raise ValueError("Duplicate connections are not allowed.")
        seen.add(edge)
        result[a].append(b)
        result[b].append(a)

    # Every agent must be reachable from agent 0.
    reached = {0}
    pending = [0]
    while pending:
        for neighbor in result[pending.pop()]:
            if neighbor not in reached:
                reached.add(neighbor)
                pending.append(neighbor)
    if len(reached) != N_AGENTS:
        raise ValueError("The network must connect all eight agents together.")

    # File row order should not change the order of received messages.
    # Cyclic ordering also reproduces the original ring's left/right order.
    for agent in result:
        result[agent].sort(key=lambda neighbor: (agent - neighbor) % N_AGENTS)
    return result


neighbors = load_neighbors(args.network)
print(f"Network: {args.network or 'default ring'}")
print(f"Neighbours: {json.dumps(neighbors)}")

output_schema = {
    "type": "object",
    "properties": {
        position: {"type": ["string", "null"]}
        for position in POSITIONS
    },
    "required": POSITIONS,
    "additionalProperties": False,
}


def update_agent(current_state, received_states):
    response = client.chat(
        model=MODEL,
        messages=[
                # "role": "system",
                # "content": (
                #     "Combine the records in records_to_combine. "
                #     "For each position, keep the word found at that "
                #     "position in any record. "
                #     "Null means missing information, so it must not "
                #     "replace a word. "
                #     "If all records have null at a position, return null. "
                #     "If different words conflict at a position, return null. "
                #     "Return only the combined JSON record."
                # ),
            {
                "role": "system",
                "content": (
                    "You will receive several records with eight positions. "
                    "Combine them into one record.\n\n"
                    "Work on each position separately:\n"
                    "1. Read that position in every record.\n"
                    "2. Ignore null values. Null means no information.\n"
                    "3. If you find a word, copy it exactly to the same position.\n"
                    "4. If the same word appears more than once, keep it once.\n"
                    "5. If there are no words, write null.\n"
                    "6. If there are two different words at that position, write null.\n\n"
                    "Do not move words between positions. "
                    "Do not leave out a word just because another record has null. "
                    "Return only the combined JSON record."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({
                    "records_to_combine": [
                        *received_states,
                        current_state,
                    ]
                }),
            },
        ],
        format=output_schema,
        options={
            "temperature": 0,
            "num_predict": 256,
            "num_ctx": 2048,
        },
    )

    try:
        updated = json.loads(response.message.content)

        if not isinstance(updated, dict):
            raise ValueError("Expected a dictionary.")

        if set(updated) != set(POSITIONS):
            raise ValueError("Expected exactly eight position labels.")

        if any(
            value is not None and not isinstance(value, str)
            for value in updated.values()
        ):
            raise ValueError("Values must be strings or null.")

        return updated, False

    except (json.JSONDecodeError, TypeError, ValueError):
        # Keep the previous state if the response structure is invalid.
        # Do not fix incorrect words using the answer.
        return current_state.copy(), True


def show_results(round_number):
    print(f"\nROUND {round_number}")

    total_correct = 0
    complete_agents = 0

    for agent, record in states.items():
        correct = sum(
            record[position] == answer[position]
            for position in POSITIONS
        )

        total_correct += correct
        complete_agents += correct == N_AGENTS

        display = " | ".join(
            record[position]
            if record[position] is not None
            else "?"
            for position in POSITIONS
        )

        print(f"Agent {agent}: {display}  ({correct}/8 correct)")

    accuracy = total_correct / (N_AGENTS * N_AGENTS)

    print(f"Group slot accuracy: {accuracy:.1%}")
    print(f"Agents with the complete correct message: {complete_agents}/8")


started = perf_counter()
print(f"Model: {MODEL}", flush=True)
invalid_responses = 0

show_results(0)

for round_number in range(1, N_ROUNDS + 1):
    # Everyone reads states from the start of the round.
    previous_states = {
        agent: record.copy()
        for agent, record in states.items()
    }
    next_states = {}

    for agent in range(N_AGENTS):
        print(
            f"Round {round_number}: updating agent {agent}...",
            flush=True,
        )

        received_states = [
            previous_states[neighbor]
            for neighbor in neighbors[agent]
        ]

        updated, invalid = update_agent(
            previous_states[agent],
            received_states,
        )

        next_states[agent] = updated
        invalid_responses += int(invalid)

    states = next_states
    show_results(round_number)

print(f"\nInvalid responses: {invalid_responses}")
print(f"Model calls: {N_AGENTS * N_ROUNDS}")
print(f"Message deliveries: {sum(len(items) for items in neighbors.values()) * N_ROUNDS}")
print(f"Total time: {perf_counter() - started:.1f} seconds")