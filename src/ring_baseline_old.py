import json
from time import perf_counter

from ollama import Client

client = Client(host="http://localhost:11434", timeout=180.0)

MODEL = "qwen2.5:3b"
N_AGENTS = 8
N_ROUNDS = 3

# only the initialization and scoring uses the complete answer
# individual agents never get the whole list,
answer = [
    "maple", "river", "cobalt", "lantern",
    "meadow", "silver", "pebble", "sunrise",
]

# initially, each agent knows one word
states = {}

for agent in range(N_AGENTS):
    slots = [None] * N_AGENTS
    slots[agent] = answer[agent]
    states[agent] = slots

# ring: each agent has a left and a right neighbour
neighbors = {
    agent: [
        (agent - 1) % N_AGENTS,
        (agent + 1) % N_AGENTS,
    ]
    for agent in range(N_AGENTS)
}

# requiring an answer with eight slots
output_schema = {
    "type": "object",
    "properties": {
        "slots": {
            "type": "array",
            "items": {"type": ["string", "null"]},
            "minItems": N_AGENTS,
            "maxItems": N_AGENTS,
        }
    },
    "required": ["slots"],
    "additionalProperties": False,
}


def update_agent(current_state, received_states):
    """The agent sees its own state and its neighbours' messages only."""
    local_information = {
        "your_current_slots": current_state,
        "received_messages": received_states,
    }

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Reconstruct an eight-word message from partial records. "
                    "Each array position represents the same word position, null meaning unknown. "
                    "Keep words you already know. Fill unknown positions using words supplied at those positions in received messages. "
                    "If received words conflict, leave that position unknown. Never guess missing words. "
                    "Return a JSON object with one key, slots, containing exactly eight strings or null values."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(local_information),
            },
        ],
        format=output_schema,
        options={
            "temperature": 0,
            "num_predict": 128,
            "num_ctx": 2048,
        },
    )

    try:
        updated = json.loads(response.message.content)["slots"]

        if not isinstance(updated, list) or len(updated) != N_AGENTS:
            raise ValueError("Expected eight slots.")

        if any(
            value is not None and not isinstance(value, str)
            for value in updated
        ):
            raise ValueError("Slots must contain strings or null.")

        return updated, False

    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # preserving the previous state if the response has invalid structure
        # we dont correct factual errors using the answer
        return current_state.copy(), True


def show_results(round_number):
    print(f"\nROUND {round_number}")
    total_correct = 0
    complete_agents = 0

    for agent, slots in states.items():
        correct = sum(
            observed == expected
            for observed, expected in zip(slots, answer)
        )

        total_correct += correct
        complete_agents += correct == N_AGENTS

        display = " | ".join(
            word if word is not None else "?"
            for word in slots
        )
        print(f"Agent {agent}: {display}  ({correct}/8 correct)")

    accuracy = total_correct / (N_AGENTS * N_AGENTS)

    print(f"Group slot accuracy: {accuracy:.1%}")
    print(f"Agents with the complete correct message: {complete_agents}/8")


started = perf_counter()
invalid_responses = 0

show_results(0)

for round_number in range(1, N_ROUNDS + 1):
    # snapshot: no agent can read another agent's new state this round
    previous_states = {
        agent: slots.copy()
        for agent, slots in states.items()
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
print(f"Message deliveries: {N_AGENTS * 2 * N_ROUNDS}")
print(f"Total time: {perf_counter() - started:.1f} seconds")