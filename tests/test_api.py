"""These tests replace the model with a fake one, so they need no GPU."""

import httpx
import ollama
import pytest
from fastapi.testclient import TestClient

from app import main

GOOD = '{"title":"AI Engineer","company":null,"location":"Berlin","skills":["Python"],"min_years_experience":2}'
ADVERT = {"text": "AI Engineer in Berlin, Python, 2 years of experience."}


def chunk(text):
    return ollama.ChatResponse(message=ollama.Message(role="assistant", content=text))


@pytest.fixture
def api(monkeypatch):
    """Return a function that sets the fake replies and gives back a test client."""

    def build(*replies):
        queue = list(replies)

        async def chat(stream=False, **_):
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if not stream:
                return chunk(reply)

            async def pieces():
                for piece in reply:
                    if isinstance(piece, Exception):
                        raise piece
                    yield chunk(piece)

            return pieces()

        monkeypatch.setattr(main.client, "chat", chat)
        return TestClient(main.app)

    return build


def test_ask_streams_the_answer(api):
    response = api(["Hel", "lo"]).post("/ask", json={"question": "Hi"})
    assert response.status_code == 200
    assert response.text == "Hello"


def test_ask_rejects_an_empty_question(api):
    assert api().post("/ask", json={"question": ""}).status_code == 422


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (httpx.ReadTimeout("slow"), 504),
        (ConnectionError("down"), 503),
        (ollama.ResponseError("missing", 404), 503),
        (ollama.ResponseError("broken", 500), 502),
    ],
)
def test_errors_before_the_first_word_have_a_status(api, error, status):
    assert api([error]).post("/ask", json={"question": "Hi"}).status_code == status


def test_an_error_mid_answer_is_visible(api):
    response = api(["Hel", httpx.ReadError("lost")]).post(
        "/ask", json={"question": "Hi"}
    )
    assert response.text.endswith("[The answer was cut off by an error.]")


def test_extract_retries_after_bad_json(api):
    response = api("Sure! Here it is", GOOD).post("/extract-job", json=ADVERT)
    assert response.json()["title"] == "AI Engineer"


def test_extract_gives_up_after_three_attempts(api):
    response = api("no", "no", "no").post("/extract-job", json=ADVERT)
    assert response.status_code == 502
