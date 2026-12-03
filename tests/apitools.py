"""What the API tests share: one known key, two questions, an LLM that answers in pieces, and a few helpers.

The `api` fixture itself is in conftest.py, so every test file can ask for it.
"""
import hashlib
import json

from cv_rag.api.client import events
from cv_rag.models import LLM

KEY = "a-key-for-the-tests"
HASH = hashlib.sha256(KEY.encode()).hexdigest()
AUTH = {"X-API-Key": KEY}
FACT = {"question": "What does Tamar Klein mainly program in?"}
LIST = {"question": "Which candidates know Kubernetes?"}


class PiecesLLM(LLM):
    """An LLM whose answer arrives in the given pieces."""
    name = "pieces"

    def __init__(self, *pieces):
        self.pieces, self.calls = pieces, 0

    def chat(self, system, user, max_tokens=300):
        self.calls += 1
        return "".join(self.pieces).strip()

    def stream(self, system, user, max_tokens=300):
        self.calls += 1
        yield from self.pieces


def previous_of(p, item) -> list:
    """The conversation memory a follow-up starts from, replayed as evaluate() does."""
    previous = []
    for earlier in item.get("history", []):
        previous = [h["doc_id"] for h in p.ask(earlier, [], generate=False).hits]
    return previous


def body_of(p, item) -> dict:
    return {"question": item["question"], "history": item.get("history", []), "previous": previous_of(p, item)}


def untimed(result: dict) -> dict:
    """Everything but the timings, as JSON carries it."""
    return json.loads(json.dumps({k: v for k, v in result.items() if k != "timings"}))


def stream_of(client, body, **more) -> list:
    reply = client.post("/api/v1/stream", json=body, headers=AUTH, **more)
    assert reply.status_code == 200 and reply.headers["content-type"].startswith("text/event-stream")
    return list(events(reply.text.splitlines()))
