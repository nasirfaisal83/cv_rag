"""The three models, loaded once and shared. All free, all local by default.

  embedder  all-MiniLM-L6-v2 (384 dims, 90 MB): one normalized vector per text, for similarity search.
  reranker  ms-marco-MiniLM-L-6-v2 cross-encoder (90 MB): reads question + passage TOGETHER and
            returns a relevance logit (> 0 clearly relevant, < -8 clearly not). Slower per pair
            than an embedding, far more accurate: used to reorder the candidates and to refuse.
  llm       CV_RAG_LLM=hf      Qwen2.5-1.5B-Instruct on this machine (default: private, slow on CPU)
            CV_RAG_LLM=openai  any OpenAI-compatible server: OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL
            CV_RAG_LLM=none    no generation: the answer is the cited passages (fastest demo)
"""
from __future__ import annotations

import json
import os
import pathlib
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np

from . import timeline

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_dotenv(path: pathlib.Path = ROOT / ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment. Variables already set in the shell win.
    Keeps API keys out of the code and out of git (.env is ignored; .env.example is the template)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.split(" #")[0].strip().strip("'\""))


if not os.getenv("CV_RAG_NO_DOTENV"):      # the tests set this: they must never pick up a developer's hosted LLM or key
    load_dotenv()

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")


class LLMUnavailable(RuntimeError):
    """The LLM could not be reached or did not answer. Callers catch this one type, not raw network errors."""


class Embedder:
    name = EMBED_MODEL

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(list(texts), normalize_embeddings=True, batch_size=64)
        return np.asarray(v, dtype=np.float32)


class Reranker:
    name = RERANK_MODEL

    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(RERANK_MODEL)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]


# ---------------------------------------------------------------- the LLM: three ways to ask, one way to fail
JSON_HINT = " Reply with one JSON object and nothing else."


def extract_json(text: str):
    """The first JSON object in a model's reply. Models wrap JSON in prose or a ```json fence more often than not."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def structured_reply(raw: str | None, schema) -> tuple[object | None, str | None]:
    """(validated object, None), or (None, why). The three reasons are counted by callers, never hidden:
    'llm_unavailable' (no reply), 'invalid_json' (not JSON), 'schema_invalid' (JSON of the wrong shape)."""
    if not raw:
        return None, "llm_unavailable"
    try:
        data = extract_json(raw)
    except ValueError:
        return None, "invalid_json"
    try:
        return schema.model_validate(data), None
    except Exception:  # noqa: BLE001  (pydantic.ValidationError; kept generic so this module needs no pydantic import)
        return None, "schema_invalid"


def sse_text(lines, usage: dict | None = None):
    """The text pieces of an OpenAI-style event stream: 'data: {json}' lines, ended by 'data: [DONE]'.
    The token counts, when the server sends them (in a last piece with no text, if the request asked for them), are
    copied into `usage`, when a dict is handed in."""
    for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        if usage is not None and isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
            usage.update(chunk["usage"])
        try:
            piece = chunk["choices"][0]["delta"].get("content")
        except (KeyError, IndexError, AttributeError):      # as before: a piece with no text in it (the one with the counts)
            continue
        if piece:
            yield piece


@dataclass(frozen=True)
class ToolCall:
    """One function call the model asked for. `arguments` is the JSON text exactly as sent: the caller parses and
    checks it, so a malformed call is a counted failure, not an exception here."""
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolReply:
    """One reply of a model that may call tools: text, calls, and why it stopped ("length" = cut off)."""
    content: str | None
    calls: tuple = ()
    finish: str = ""


class LLM:
    """What every LLM here offers. chat() is the one method a subclass must write; the other two build on it.
      chat(system, user)               → text, or None when there is no LLM (CV_RAG_LLM=none)
      structured(system, user, schema) → (object validated by the pydantic `schema`, None) or (None, reason)
      stream(system, user)             → the answer as it is written, piece by piece
      chat_tools(messages, tools)      → a ToolReply: only an OpenAI-compatible server can (the chat agent's LLM)
    A model that cannot be reached raises LLMUnavailable from chat() and stream(); structured() reports it as a reason."""
    name = "llm"

    def chat_tools(self, messages: list[dict], tools: list[dict], tool_choice="required", max_tokens: int = 900) -> ToolReply:
        raise LLMUnavailable(f"{self.name} cannot call tools: the chat needs an OpenAI-compatible model (CV_RAG_LLM=openai)")

    def chat(self, system: str, user: str, max_tokens: int = 300) -> str | None:
        raise NotImplementedError

    def structured(self, system: str, user: str, schema, max_tokens: int = 300) -> tuple[object | None, str | None]:
        try:
            return structured_reply(self.chat(system + JSON_HINT, user, max_tokens), schema)
        except LLMUnavailable:
            return None, "llm_unavailable"

    def stream(self, system: str, user: str, max_tokens: int = 300):
        text = self.chat(system, user, max_tokens)          # no token stream: the whole answer arrives as one piece
        if text:
            yield text


class HFLocalLLM(LLM):
    def __init__(self):
        from transformers import pipeline
        self.name = f"hf:{HF_MODEL}"
        self.pipe = pipeline("text-generation", model=HF_MODEL)

    def chat(self, system: str, user: str, max_tokens: int = 300) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = self.pipe(messages, max_new_tokens=max_tokens, do_sample=False, return_full_text=False)
        return out[0]["generated_text"].strip()


class OpenAICompatLLM(LLM):
    """Any OpenAI-compatible server, over plain HTTP. It is also where an LLM call is REPORTED to the timeline of the
    running question (timeline.py): when it started and ended, the model, the token counts the server sent, and
    how it ended, also when it failed. With no timeline (tracing off) nothing is reported and nothing is different."""

    def __init__(self):
        self.base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.getenv("OPENAI_API_KEY", "not-needed")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.name = f"openai:{self.model}"
        self.usage_in_streams = True        # ask a stream for its token counts, until a server refuses a request for them

    def _post(self, system: str, user: str, max_tokens: int, **extra):
        return self._send(max_tokens, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)

    def _send(self, max_tokens: int, **extra):
        body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens, **extra}
        req = urllib.request.Request(f"{self.base}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:                 # the server answered, with an error status
            raise LLMUnavailable(f"{self.name} at {self.base} answered HTTP {e.code}") from e
        except OSError as e:                                # URLError, timeouts, refused connections, DNS
            raise LLMUnavailable(f"{self.name} at {self.base} cannot be reached ({type(e).__name__})") from e

    @staticmethod
    def _asked(system: str, user: str) -> list[dict]:
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def chat(self, system: str, user: str, max_tokens: int = 300, **extra) -> str:
        call = timeline.llm_call("chat", self.model)
        status, usage, finish, text = "unavailable", None, "", None
        try:
            with self._post(system, user, max_tokens, **extra) as r:
                try:
                    data = json.load(r)
                    text = data["choices"][0]["message"]["content"].strip()
                except (OSError, ValueError, KeyError, IndexError, AttributeError) as e:
                    status = "unreadable"
                    raise LLMUnavailable(f"{self.name} sent a reply that cannot be read ({type(e).__name__})") from e
                usage, finish, status = data.get("usage"), str(data["choices"][0].get("finish_reason") or ""), "ok"
                return text
        finally:
            if call is not None:
                call.close(status, usage, finish, asked=self._asked(system, user) if call.full else None, reply=text)

    def structured(self, system: str, user: str, schema, max_tokens: int = 300) -> tuple[object | None, str | None]:
        try:        # JSON mode: the server guarantees syntactically valid JSON; the schema is still checked here
            raw = self.chat(system + JSON_HINT, user, max_tokens, response_format={"type": "json_object"})
        except LLMUnavailable:
            return None, "llm_unavailable"
        return structured_reply(raw, schema)

    def stream(self, system: str, user: str, max_tokens: int = 300):
        """The answer piece by piece. A stream says how many tokens it used only when the request asks for it
        (stream_options). It is asked for only while a timeline is listening. A server that refuses such a request
        (400, 422, … but not a wrong key or a rate limit) is asked again as it always was; when that works, it is
        never asked for its counts again: reporting must not cost an answer."""
        call = timeline.llm_call("stream", self.model)          # read at the first piece (timeline.py, rule 2)
        usage, written, status = {}, [], "closed"               # closed: whoever read it stopped before the end
        counted = {"stream_options": {"include_usage": True}} if call is not None and self.usage_in_streams else {}
        try:
            try:
                reply = self._post(system, user, max_tokens, stream=True, **counted)
            except LLMUnavailable as e:
                code = getattr(e.__cause__, "code", None)
                if not counted or not isinstance(code, int) or not 400 <= code < 500 or code in (401, 403, 429):
                    raise
                reply = self._post(system, user, max_tokens, stream=True)
                self.usage_in_streams = False       # it answers without: the request for its counts was what it refused
            with reply as r:
                try:
                    for piece in sse_text((line.decode("utf-8", "ignore") for line in r), usage):
                        if call is not None and call.full:
                            written.append(piece)
                        yield piece
                    status = "ok"
                except OSError as e:
                    raise LLMUnavailable(f"{self.name} stopped answering ({type(e).__name__})") from e
        except LLMUnavailable:
            status = "unavailable"
            raise
        finally:
            if call is not None:
                call.close(status, usage, asked=self._asked(system, user) if call.full else None,
                           reply="".join(written) if call.full else None)

    def chat_tools(self, messages: list[dict], tools: list[dict], tool_choice="required", max_tokens: int = 900) -> ToolReply:
        """One round of function calling. One call at a time (parallel_tool_calls off): every call gets its own answer
        before the next round, and passages are numbered in the order they were asked for."""
        call = timeline.llm_call("chat_tools", self.model)
        status, usage, reply = "unavailable", None, None
        try:
            with self._send(max_tokens, messages=messages, tools=tools, tool_choice=tool_choice, parallel_tool_calls=False) as r:
                try:
                    data = json.load(r)
                    choice = data["choices"][0]
                    message = choice["message"]
                    calls = tuple(ToolCall(str(c["id"]), str(c["function"]["name"]), c["function"].get("arguments") or "")
                                  for c in message.get("tool_calls") or [])
                    reply = ToolReply((message.get("content") or "").strip() or None, calls, choice.get("finish_reason") or "")
                except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError) as e:
                    status = "unreadable"
                    raise LLMUnavailable(f"{self.name} sent a reply that cannot be read ({type(e).__name__})") from e
                usage, status = data.get("usage"), "ok"
                return reply
        finally:
            if call is not None:
                said = None
                if call.full and reply is not None:
                    said = {"content": reply.content, "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in reply.calls]}
                call.close(status, usage, str(reply.finish) if reply else "", asked=list(messages) if call.full else None,
                           reply=said, tool_calls=len(reply.calls) if reply else 0)


class NoLLM(LLM):
    """Retrieval only: the pipeline shows the cited passages instead of a generated answer."""
    name = "none"

    def chat(self, system: str, user: str, max_tokens: int = 300) -> str | None:
        return None


class CountingLLM(LLM):
    """The LLM of one request: every call is counted, so the result can say how many were made.
    The agent wraps its LLM in one, and so does the API, which pays for calls from a daily budget."""

    def __init__(self, llm):
        self.inner, self.name, self.calls = llm, llm.name, 0

    def chat(self, system, user, max_tokens=300):
        self.calls += 1
        return self.inner.chat(system, user, max_tokens)

    def structured(self, system, user, schema, max_tokens=300):
        self.calls += 1
        return self.inner.structured(system, user, schema, max_tokens)

    def stream(self, system, user, max_tokens=300):
        self.calls += 1
        yield from self.inner.stream(system, user, max_tokens)

    def chat_tools(self, messages, tools, tool_choice="required", max_tokens=900):
        self.calls += 1
        return self.inner.chat_tools(messages, tools, tool_choice, max_tokens)


class Capped(LLM):
    """The LLM, for at most `most` calls: a paid measurement must not cost more than was agreed. The call after the
    last one fails as an unreachable model does (LLMUnavailable), so whatever runs stops the way it stops for an
    outage, and says so."""

    def __init__(self, inner, most: int):
        self.inner, self.name, self.base, self.most, self.calls = inner, inner.name, getattr(inner, "base", ""), most, 0

    def _count(self):
        if self.calls >= self.most:
            raise LLMUnavailable(f"the limit of {self.most} LLM calls for this run is reached")
        self.calls += 1

    def chat(self, system, user, max_tokens=300):
        self._count()
        return self.inner.chat(system, user, max_tokens)

    def structured(self, system, user, schema, max_tokens=300):
        try:
            self._count()
        except LLMUnavailable:
            return None, "llm_unavailable"
        return self.inner.structured(system, user, schema, max_tokens)

    def stream(self, system, user, max_tokens=300):
        self._count()
        yield from self.inner.stream(system, user, max_tokens)

    def chat_tools(self, messages, tools, tool_choice="required", max_tokens=900):
        self._count()
        return self.inner.chat_tools(messages, tools, tool_choice, max_tokens)


_CACHE: dict = {}
_BUILDING = threading.Lock()        # the API answers from several threads: two that arrive together must not load a model twice


def _built_apart(build):
    """Build a model on a thread of its own, and wait for it.

    Why: the first import of a large library (torch, sentence-transformers, transformers) can keep the call stack it
    was imported from, for as long as the program runs. Called straight from Pipeline.__init__, that stack holds the
    pipeline, so the first pipeline of a program could never be let go of, and neither could the version of the index
    it reads (measured: a server that had moved to a new version kept its first one on the disk until it ended).
    A thread started only for this has nothing on its stack but the loader."""
    box: dict = {}

    def run():
        try:
            box["model"] = build()
        except BaseException as e:  # noqa: BLE001  (handed to the caller below)
            box["error"] = e
    thread = threading.Thread(target=run, name="cv_rag-load-model")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["model"]


def get_embedder() -> Embedder:
    with _BUILDING:
        if "embedder" not in _CACHE:       # not setdefault(key, Embedder()): that would load a new model on every call
            _CACHE["embedder"] = _built_apart(Embedder)
        return _CACHE["embedder"]


def get_reranker() -> Reranker:
    with _BUILDING:
        if "reranker" not in _CACHE:
            _CACHE["reranker"] = _built_apart(Reranker)
        return _CACHE["reranker"]


def get_llm():
    with _BUILDING:
        if "llm" not in _CACHE:
            choice = os.getenv("CV_RAG_LLM", "hf").lower()
            _CACHE["llm"] = _built_apart({"openai": OpenAICompatLLM, "none": NoLLM}.get(choice, HFLocalLLM))
        return _CACHE["llm"]
