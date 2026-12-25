"""A small API in front of a model that runs on your own GPU."""

import logging
import os
from collections.abc import AsyncIterator

import httpx
import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

MODEL = os.getenv("MODEL", "qwen3.5:4b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# The longest silence allowed from Ollama. The first request also loads the model.
TIMEOUT_SECONDS = float(os.getenv("TIMEOUT_SECONDS", "120"))

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Local AI API")
client = ollama.AsyncClient(
    host=OLLAMA_URL, timeout=httpx.Timeout(TIMEOUT_SECONDS, connect=5)
)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


def to_http_error(error: Exception) -> HTTPException:
    """Turn a failure in Ollama into a message the caller can act on."""
    if isinstance(error, httpx.TimeoutException):
        return HTTPException(504, "The model took too long to answer.")
    if isinstance(error, ollama.ResponseError):
        if error.status_code == 404:
            return HTTPException(503, f"Model not found. Run: ollama pull {MODEL}")
        return HTTPException(502, "The model returned an error.")
    return HTTPException(503, "Can't reach Ollama. Is it running?")


# What the ollama library raises when something goes wrong.
OLLAMA_ERRORS = (httpx.HTTPError, ollama.ResponseError, ConnectionError)


@app.get("/health")
async def health() -> dict[str, str]:
    try:
        await client.show(MODEL)
    except OLLAMA_ERRORS as error:
        raise to_http_error(error) from error
    return {"status": "ok", "model": MODEL}


@app.post("/ask")
async def ask(body: Question) -> StreamingResponse:
    """Stream the answer as plain text."""
    try:
        chunks = await client.chat(
            model=MODEL,
            messages=[{"role": "user", "content": body.question}],
            stream=True,
            think=False,
        )
        # Wait for the first piece here. Once streaming starts, the 200 status is
        # already sent, and it is too late to report an error with a status code.
        first = await anext(chunks)
    except OLLAMA_ERRORS as error:
        log.warning("ask failed: %r", error)
        raise to_http_error(error) from error

    async def answer() -> AsyncIterator[str]:
        yield first.message.content or ""
        try:
            async for chunk in chunks:
                yield chunk.message.content or ""
        except OLLAMA_ERRORS as error:
            log.warning("stream stopped: %r", error)
            yield "\n[The answer was cut off by an error.]"

    return StreamingResponse(answer(), media_type="text/plain; charset=utf-8")


class JobText(BaseModel):
    text: str = Field(min_length=20, max_length=8000)


class Job(BaseModel):
    """The JSON that the model must return."""

    title: str
    company: str | None
    location: str | None
    skills: list[str]
    min_years_experience: int | None


@app.post("/extract-job")
async def extract_job(body: JobText) -> Job:
    """Turn a job advert into JSON that matches the Job schema."""
    schema = Job.model_json_schema()
    messages = [
        {
            "role": "system",
            "content": "Extract the job details from the user's text. Use null when "
            f"a detail is missing. Reply only with JSON for this schema: {schema}",
        },
        {"role": "user", "content": body.text},
    ]
    # Never trust the model's output: check it, and try again if it is wrong.
    for attempt in range(1, 4):
        try:
            response = await client.chat(
                model=MODEL,
                messages=messages,
                format=schema,
                think=False,
                options={"temperature": 0, "seed": attempt, "num_predict": 1000},
            )
        except OLLAMA_ERRORS as error:
            log.warning("extract failed: %r", error)
            raise to_http_error(error) from error
        try:
            return Job.model_validate_json(response.message.content or "")
        except ValidationError as error:
            log.warning("attempt %d: JSON did not match: %s", attempt, error)
    raise HTTPException(502, "The model did not return valid JSON. Try again.")
