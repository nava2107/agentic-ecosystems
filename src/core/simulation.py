"""reusable simulator

can be used with:

from simulation import run_simulation

result = run_simulation(connections, task_seed=1, verbose=False)
score = result["accuracy"]

run_simulation(connections, task_seed=1) returns accuracy between 0 and 1
connections are eight undirected pairs of agent IDs 0..7, none selects the ring
message-length accounting and automatic result files are still follow-up work
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import random
from time import perf_counter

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


def build_neighbors(connections=None):
    if connections is None:
        # Preserve the original ring AND its message ordering.
        return {
            agent: [(agent - 1) % N_AGENTS, (agent + 1) % N_AGENTS]
            for agent in range(N_AGENTS)
        }

    if not isinstance(connections, (list, tuple)) or len(connections) != 8:
        raise ValueError("The network must contain exactly eight connections.")

    result = {agent: [] for agent in range(N_AGENTS)}
    seen = set()

    for pair in connections:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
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


def create_task(task_seed):
    rng = random.Random(task_seed)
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
    
    return answer, states

output_schema = {
    "type": "object",
    "properties": {
        position: {"type": ["string", "null"]}
        for position in POSITIONS
    },
    "required": POSITIONS,
    "additionalProperties": False,
}


def update_agent(client, current_state, received_states):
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


def measure(states, answer):
    correct = [
        sum(record[p] == answer[p] for p in POSITIONS)
        for record in states.values()
    ]
    return {
        "accuracy": sum(correct) / (N_AGENTS * len(POSITIONS)),
        "complete_agents": sum(count == len(POSITIONS) for count in correct),
    }


def show_results(round_number, states, answer):
    print(f"\nROUND {round_number}")
    for agent, record in states.items():
        correct = sum(record[p] == answer[p] for p in POSITIONS)
        display = " | ".join(record[p] if record[p] is not None else "?" for p in POSITIONS)
        print(f"Agent {agent}: {display}  ({correct}/8 correct)")
    scores = measure(states, answer)
    print(f"Group slot accuracy: {scores['accuracy']:.1%}")
    print(f"Agents with the complete correct message: {scores['complete_agents']}/8")


def run_simulation(
    connections=None,
    task_seed=1,
    verbose=True,
    *,
    client=None,
    save_dir="results/runs",
):
    """Run a fresh three-round LLM simulation and return a result dictionary.

    Supply an edge list directly; no file is required by the evolution code.
    client is optional, for reusing an Ollama client or offline testing.
    Connection errors abort the run rather than becoming fitness scores.
    """
    neighbors = build_neighbors(connections)
    answer, states = create_task(task_seed)
    if client is None:
        from ollama import Client
        client = Client(host="http://localhost:11434", timeout=180.0)

    started = perf_counter()
    invalid_responses = 0
    model_calls = 0
    message_deliveries = 0
    history = []

    def observe(round_number):
        history.append({
            "round": round_number,
            "states": {agent: record.copy() for agent, record in states.items()},
            **measure(states, answer),
        })
        if verbose:
            show_results(round_number, states, answer)

    if verbose:
        print(f"Seed: {task_seed}")
        print(f"Neighbours: {json.dumps(neighbors)}")
        print(f"Model: {MODEL}", flush=True)
    observe(0)

    for round_number in range(1, N_ROUNDS + 1):
        previous_states = {agent: record.copy() for agent, record in states.items()}
        next_states = {}
        for agent in range(N_AGENTS):
            if verbose:
                print(f"Round {round_number}: updating agent {agent}...", flush=True)
            received_states = [previous_states[neighbor].copy() for neighbor in neighbors[agent]]
            message_deliveries += len(received_states)
            model_calls += 1
            updated, invalid = update_agent(client, previous_states[agent].copy(), received_states)
            next_states[agent] = updated
            invalid_responses += int(invalid)
        states = next_states
        observe(round_number)

    result = {
        **measure(states, answer),
        "task_seed": task_seed,
        "model": MODEL,
        "rounds": N_ROUNDS,
        "connections": [[a, b] for a in neighbors for b in neighbors[a] if a < b],
        "invalid_responses": invalid_responses,
        "model_calls": model_calls,
        "message_deliveries": message_deliveries,
        "elapsed_seconds": perf_counter() - started,
        "answer": answer.copy(),
        "history": history,
    }
    if verbose:
        print(f"\nInvalid responses: {invalid_responses}")
        print(f"Model calls: {model_calls}")
        print(f"Message deliveries: {message_deliveries}")
        print(f"Total time: {result['elapsed_seconds']:.1f} seconds")
    if save_dir is not None:
        folder = Path(save_dir)
        folder.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc)
        unique_id = uuid4().hex
        filename = (
            f"run_seed{task_seed}_"
            f"{timestamp.strftime('%Y%m%dT%H%M%S')}_"
            f"{unique_id}.json"
        )
        output_path = folder / filename
        result["saved_at_utc"] = timestamp.isoformat()
        result["saved_to"] = str(output_path)
        # Exclusive creation prevents overwriting an existing result.
        with output_path.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
        if verbose:
            print(f"Results saved to: {output_path}")

    return result
