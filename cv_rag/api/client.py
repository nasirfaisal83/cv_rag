"""A small client for this API: what the demo uses in API mode. Standard library only, like the LLM client in models.py.

Everything that can go wrong becomes one error type, ApiFailed, whose message is safe to show to the user: it is
either the API's own fixed sentence or a plain statement that the server cannot be reached. The key is sent in a
header and never appears in a message.
"""
from __future__ import annotations

import http.client
import json
import pathlib
import re
import urllib.error
import urllib.parse
import urllib.request


QUESTION, HISTORY, PREVIOUS = 1000, 10, 20         # what the API accepts in one request (api/schemas.py)
CHAT_QUESTION, ANSWER, CITED = 8000, 6000, 40      # and in one turn of the chat (a long job ad fits)
BODY = 30_000                                      # bytes: the API refuses a body over 32 KB (api/limits.py)
CHUNK_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}#(?:\d{1,4}|title)$")
CUT = (OSError, http.client.HTTPException, ValueError)    # how an answer that stops in the middle shows itself


class ApiFailed(RuntimeError):
    """The API could not be reached, or it refused the request. `status`: the HTTP status it answered with, or None
    when it gave none (not reached, stopped in the middle, or the request was refused here before it was sent)."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status, self.code = status, code


def events(lines):
    """(event name, data) for each event of a server-sent event stream. A blank line ends an event; a line that
    starts with ':' is a keep-alive comment."""
    name, data = "message", []
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        line = line.rstrip("\r\n")
        if not line:
            if data:
                yield name, json.loads("\n".join(data))
            name, data = "message", []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield name, json.loads("\n".join(data))


def encoded(body: dict) -> bytes:
    """A request body as it is sent: UTF-8 JSON. Not ASCII escapes: those make "·" or "é" six bytes, and a long answer
    in the chat's turns would pass the API's 32 KB on its own."""
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


class ApiClient:
    def __init__(self, url: str, key: str = "", timeout: float = 300):
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError("CV_RAG_API_URL must start with http:// or https://")
        self.url, self.key, self.timeout = url.rstrip("/"), key, timeout

    def _open(self, path: str, body: dict | None = None):
        request = urllib.request.Request(
            self.url + path, data=None if body is None else encoded(body),
            headers={"X-API-Key": self.key, "Content-Type": "application/json"}, method="GET" if body is None else "POST")
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)  # noqa: S310  (http or https only: checked above)
        except urllib.error.HTTPError as e:                 # the API answered, with an error: show its own sentence
            try:
                error = json.load(e)["error"]
                message, code = error["message"], str(error.get("code") or "")[:40] or None
            except (ValueError, KeyError, TypeError, AttributeError):
                message, code = "no further detail.", None
            raise ApiFailed(f"The API answered {e.code}: {message}", e.code, code) from e
        except OSError as e:                                # refused connections, timeouts, DNS
            raise ApiFailed(f"The API at {self.url} cannot be reached ({type(e).__name__}).") from e

    @staticmethod
    def _body(question: str, history, previous, generate: bool) -> dict:
        """One request as the API accepts it. The question must fit: it is the user's, and is not cut silently.
        The history is only context, and it is whatever the chat holds, a question the API refused included: it is
        trimmed to fit, so that one refused question cannot make every later request invalid."""
        question = question.strip()
        if not question:
            raise ApiFailed("Type a question first.")
        if len(question) > QUESTION:
            raise ApiFailed(f"A question can have at most {QUESTION} characters. This one has {len(question)}.")
        history = [h.strip()[:QUESTION] for h in history if h and h.strip()][-HISTORY:]
        previous = list(dict.fromkeys(p for p in previous if isinstance(p, str) and re.fullmatch(r"[a-z0-9-]{1,64}", p)))[:PREVIOUS]
        return {"question": question, "history": history, "previous": previous, "generate": bool(generate)}

    @staticmethod
    def _seen(reply, seen: dict | None) -> None:
        """Note the id the API gave this answer (its X-Request-ID): it is the id of the answer's trace, and what
        feedback() names. `seen` is a dict of the caller's; None when the caller does not want it."""
        if seen is not None:
            seen["trace_id"] = reply.headers.get("X-Request-ID") or ""

    @staticmethod
    def _chat_body(question: str, turns, conversation: str | None = None) -> dict:
        """One chat turn as the API accepts it. The question is the user's and must fit, whole. The earlier turns are
        context: each is cut to what the API accepts, and the OLDEST whole turns are dropped until the body, encoded as
        it is sent, fits. An answer is never cut in the middle of the turns that are kept.
        `conversation`: an id for this conversation (32 hex characters), sent only when it is one."""
        question = question.strip()
        if not question:
            raise ApiFailed("Type a question first.")
        if len(question) > CHAT_QUESTION:
            raise ApiFailed(f"A message can have at most {CHAT_QUESTION} characters. This one has {len(question)}.")
        kept = []
        for t in turns or []:
            asked = str(t.get("question") or "").strip()[:CHAT_QUESTION]
            if asked:
                kept.append({"question": asked, "answer": str(t.get("answer") or "")[:ANSWER],
                             "cited": [c for c in (t.get("cited") or []) if isinstance(c, str) and CHUNK_ID.match(c)][:CITED]})
        body = {"question": question, "turns": kept[-HISTORY:]}
        while len(body["turns"]) > 1 and len(encoded(body)) > BODY:
            body["turns"] = body["turns"][1:]
        while body["turns"] and len(encoded(body)) > BODY:          # the newest turn alone is too long: its answer is cut
            last = body["turns"][-1]
            body["turns"][-1] = dict(last, answer=last["answer"][:len(last["answer"]) // 2])
            if not last["answer"]:
                body["turns"] = []
        if isinstance(conversation, str) and re.fullmatch(r"[0-9a-f]{32}", conversation):
            body["conversation"] = conversation
        return body

    def chat(self, question: str, turns=(), conversation: str | None = None, seen: dict | None = None) -> dict:
        """One turn of the chat (POST /api/v1/chat). `turns`: [{question, answer, cited}], oldest first."""
        with self._open("/api/v1/chat", self._chat_body(question, turns, conversation)) as reply:
            self._seen(reply, seen)
            try:
                return json.load(reply)
            except CUT as e:
                raise ApiFailed(f"The API stopped answering ({type(e).__name__}).") from e

    def health(self) -> dict:
        """GET /health: whether the API is up. It needs no key and says nothing else."""
        with self._open("/health") as reply:
            try:
                return json.load(reply)
            except CUT as e:
                raise ApiFailed(f"The API stopped answering ({type(e).__name__}).") from e

    def feedback(self, trace_id: str, score: int, comment: str = "") -> bool:
        """Mark an answer as right (1) or wrong (-1) (POST /api/v1/feedback). Whether the API recorded it."""
        with self._open("/api/v1/feedback", {"trace_id": trace_id, "score": score, "comment": comment[:500]}) as reply:
            try:
                return json.load(reply).get("status") == "recorded"
            except CUT as e:
                raise ApiFailed(f"The API stopped answering ({type(e).__name__}).") from e

    def ask_agentic(self, question: str, history=(), previous=(), generate: bool = True, seen: dict | None = None) -> dict:
        with self._open("/api/v1/ask-agentic", self._body(question, history, previous, generate)) as reply:
            self._seen(reply, seen)
            try:
                return json.load(reply)
            except CUT as e:
                raise ApiFailed(f"The API stopped answering ({type(e).__name__}).") from e

    def stream(self, question: str, history=(), previous=(), generate: bool = True, seen: dict | None = None):
        """(event, data) as they arrive: "meta", then "text" (the whole answer so far), then "done" or "error"."""
        with self._open("/api/v1/stream", self._body(question, history, previous, generate)) as reply:
            self._seen(reply, seen)
            try:
                yield from events(reply)
            except CUT as e:
                raise ApiFailed(f"The API stopped answering ({type(e).__name__}).") from e

    def cv_file(self, candidate_id: str, doc_id: str, folder) -> pathlib.Path:
        """Download one CV's file into `folder` and return where it is. The file name is built here, from the doc id:
        nothing the server sends decides where a file is written."""
        path = f"/api/v1/cvs/{urllib.parse.quote(candidate_id, safe='')}/file?version={urllib.parse.quote(doc_id, safe='')}"
        with self._open(path) as reply:
            suffix = pathlib.PurePosixPath(urllib.parse.unquote(reply.headers.get_filename() or "")).suffix
            try:
                data = reply.read()
            except CUT as e:
                raise ApiFailed(f"The API stopped answering ({type(e).__name__}).") from e
        name = re.sub(r"[^A-Za-z0-9-]", "_", doc_id) + (suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,5}", suffix) else "")
        target = pathlib.Path(folder) / name
        target.write_bytes(data)
        return target
