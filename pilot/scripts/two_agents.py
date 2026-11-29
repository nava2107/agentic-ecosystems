from ollama import Client

client = Client(host="http://localhost:11434")
MODEL = "qwen2.5:3b"


def ask_agent(private_information, incoming_message=None):
    """Give an agent only its own information and any received message."""
    prompt = f"Your private information: {private_information}\n"

    if incoming_message is not None:
        prompt += f"Message from another agent: {incoming_message}\n"

    prompt += (
        "\nWould you recommend a warm coat for going outside? "
        "Explain briefly. If you do not have enough information, say so."
    )

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are one agent in a simulation. "
                    "Use your supplied information and general knowledge. "
                    "Do not invent observations about the weather. "
                    "Answer in one short sentence."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0, "num_predict": 80},
    )

    return response.message.content


# each agent has its own information
agent_a = {
    "private_information": "It is snowing outside.",
}

agent_b = {
    "private_information": (
        "Someone wants to go outside. You have no weather observation."
    ),
}

# agent B does not receive agent A´s information yet
print("AGENT B: BEFORE RECEIVING A MESSAGE")
agent_b["answer_before"] = ask_agent(agent_b["private_information"])
print(agent_b["answer_before"])

# agent A shares its information directly
message = agent_a["private_information"]

print("\nMESSAGE FROM AGENT A TO AGENT B")
print(message)

# agent B receives that information
print("\nAGENT B: AFTER RECEIVING THE MESSAGE")
agent_b["answer_after"] = ask_agent(
    agent_b["private_information"],
    incoming_message=message,
)
print(agent_b["answer_after"])