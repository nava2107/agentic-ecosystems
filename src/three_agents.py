from ollama import Client

client = Client(host="http://localhost:11434")

# synchronous updating
# each agent starts with its own information
states = {
    "A": "It is snowing outside.",
    "B": "No weather information.",
    "C": "No weather information.",
}

# connections that determine who receives whose messages
neighbors = {
    "A": ["B"],
    "B": ["A", "C"],
    "C": ["B"],
}


def update_agent(current_state, incoming_messages):
    received = "\n".join(
        f"- {message}" for message in incoming_messages
    )

    response = client.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You maintain a brief record of weather observations. "
                    "Use only observations in your current record or received messages. Do not infer temperature, wind, or clothing advice. "
                    "If there are no observations, reply exactly: 'No weather information.' "
                    "Otherwise, state the known observation in one short sentence."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Your current record: {current_state}\n\n"
                    f"Received messages:\n{received}\n\n"
                    "Return your updated weather record."
                ),
            },
        ],
        options={"temperature": 0, "num_predict": 64},
    )

    return response.message.content.strip()


def show_states(round_number):
    print(f"\nROUND {round_number}")
    for agent, state in states.items():
        print(f"{agent}: {state}")


show_states(0)

for round_number in range(1, 3):
    # freezing the states from the start of this round
    previous_states = states.copy()
    next_states = {}

    for agent in previous_states:
        incoming_messages = [
            previous_states[neighbor]
            for neighbor in neighbors[agent]
        ]

        next_states[agent] = update_agent(
            current_state=previous_states[agent],
            incoming_messages=incoming_messages,
        )

    # applying all updates together after every agent has responded
    states = next_states
    show_states(round_number)