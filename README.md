# Local AI API

A small web service that sends questions to an AI model on your own GPU and streams back the answer. No data leaves your computer.

## Run it

You need Docker and an NVIDIA GPU with 8 GB of memory.

```bash
docker compose up --build
```

The first start downloads a model of about 4 GB. When you see `Uvicorn running`, open a second terminal:

```bash
curl -N http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Why is the sky blue?"}'
```

You can also try it in the browser at http://localhost:8000/docs.

No NVIDIA GPU? This version is slower but works:

```bash
docker compose -f compose.yaml -f compose.cpu.yaml up --build
```

To use another model, put its name first: `MODEL=qwen3.5:2b docker compose up --build`

## Endpoints

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Says whether the model is ready |
| `POST /ask` | Streams an answer as plain text |
| `POST /extract-job` | Turns a job advert into JSON with a fixed set of fields |

## Benchmark

Measured on: Lenovo LOQ, NVIDIA RTX 5060 Ti (8 GB), Windows 11 with WSL 2

| Model | Tokens per second | First token (s) | Memory (GB) | On GPU |
| --- | --- | --- | --- | --- |
| qwen3.5:2b | 142.2 | 0.03 | 2.4 | 100% |
| qwen3.5:4b | 104.7 | 0.05 | 3.1 | 100% |
| qwen3.5:9b | 47.3 | 0.09 | 6.3 | 87% |

Run it yourself with `uv run benchmark.py`. You need [Ollama](https://ollama.com) and [uv](https://docs.astral.sh/uv/).

## Tests

```bash
uv run pytest
```

The tests use a fake model, so they run without a GPU.
