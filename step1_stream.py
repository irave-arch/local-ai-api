import sys

import ollama

MODEL = "qwen3.5:4b"

question = " ".join(sys.argv[1:]) or "Explain what a GPU does in two sentences."

stream = ollama.chat(
    model=MODEL,
    messages=[{"role": "user", "content": question}],
    stream=True,  # send each piece as soon as it is ready
    think=False,  # skip the private reasoning, so the answer starts sooner
)

for chunk in stream:
    print(chunk.message.content, end="", flush=True)
print()
