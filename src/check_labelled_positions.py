import json
from time import perf_counter

from ollama import Client

client = Client(host="http://localhost:11434", timeout=180.0)

POSITIONS = [f"position_{i}" for i in range(1, 9)]


def make_record(known_words):
    record = {position: None for position in POSITIONS}
    record.update(known_words)
    return record


# represents one agent and its two neighbours
current = make_record({"position_4": "lantern"})
left_message = make_record({"position_3": "cobalt"})
right_message = make_record({"position_5": "meadow"})

schema = {
    "type": "object",
    "properties": {
        position: {"type": ["string", "null"]}
        for position in POSITIONS
    },
    "required": POSITIONS,
    "additionalProperties": False,
}

started = perf_counter()

response = client.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "system",
            "content": (
                "Combine the records in records_to_combine. "
                "For each position, keep the word found at that position "
                "in any record. Null means missing information, so it "
                "must not replace a word. "
                "If all records have null at a position, return null. "
                "If different words conflict at a position, return null. "
                "Return only the combined JSON record."
            ),
        },
        {
            "role": "user",
            "content": json.dumps({
            "records_to_combine": [left_message, right_message, current],
        }),
        },
    ],
    format=schema,
    options={
        "temperature": 0,
        "num_predict": 256,
        "num_ctx": 2048,
    },
)

elapsed = perf_counter() - started

print("RAW MODEL RESPONSE:")
print(response.message.content)

# the expected result is used for checking aftr the model responds
expected = make_record({
    "position_3": "cobalt",
    "position_4": "lantern",
    "position_5": "meadow",
})

try:
    observed = json.loads(response.message.content)

    if observed == expected:
        print("\nPASS: all positions and unknown values are correct.")
    else:
        print("\nFAIL: the response differs from the expected record.")
        print("Expected:")
        print(json.dumps(expected, indent=2))

except json.JSONDecodeError:
    print("\nFAIL: the response is not valid JSON.")

print(f"\nTime: {elapsed:.2f} seconds")