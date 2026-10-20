from time import perf_counter
from ollama import Client

client = Client(host="http://localhost:11434")

start = perf_counter()

response = client.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "user",
            "content": "If it is snowing outside, is the weather cold or warm? Answer in one short sentence.",
        }
    ],
    options={"temperature": 0, "num_predict": 64},
)

print("Model response:", response.message.content)
print(f"Time taken: {perf_counter() - start:.2f} seconds")