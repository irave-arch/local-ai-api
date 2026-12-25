"""Step 5: measure speed and memory for several models.

uv run benchmark.py                          tests the three default models
uv run benchmark.py qwen3.5:2b gemma4:12b    tests the models you name
"""

import statistics
import sys
import time
from pathlib import Path

import ollama

DEFAULT_MODELS = ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"]
PROMPT = "Explain how a computer turns source code into a running program."
RUNS = 3
OPTIONS = {"num_predict": 256, "num_ctx": 4096, "temperature": 0}


def run_once(model: str) -> tuple[float, float]:
    """Return (seconds until the first token, tokens per second)."""
    start = time.perf_counter()
    first = None
    for chunk in ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        options=OPTIONS,
        think=False,
        stream=True,
    ):
        if first is None and chunk.message.content:
            first = time.perf_counter() - start
    # The last chunk carries Ollama's own counters. Durations are in nanoseconds.
    return first or 0.0, chunk.eval_count / chunk.eval_duration * 1e9


def measure(model: str) -> str:
    ollama.pull(model)
    # Empty the memory first, so that models don't compete for it.
    for loaded in ollama.ps().models:
        ollama.generate(model=loaded.model, keep_alive=0)
    run_once(model)  # warm-up: loads the model, and is not counted
    runs = [run_once(model) for _ in range(RUNS)]
    first = statistics.median(r[0] for r in runs)
    speed = statistics.median(r[1] for r in runs)
    loaded = next(m for m in ollama.ps().models if m.model == model)
    on_gpu = loaded.size_vram / loaded.size * 100
    return f"| {model} | {speed:.1f} | {first:.2f} | {loaded.size / 1e9:.1f} | {on_gpu:.0f}% |"


rows = [
    "| Model | Tokens per second | First token (s) | Memory (GB) | On GPU |",
    "| --- | --- | --- | --- | --- |",
]
for name in sys.argv[1:] or DEFAULT_MODELS:
    print(f"Testing {name}...", flush=True)
    rows.append(measure(name))

table = "\n".join(rows)
Path("benchmark.md").write_text(table + "\n")
print(f"\n{table}\n\nSaved to benchmark.md")
