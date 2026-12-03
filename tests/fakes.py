"""Fake models for the tests: deterministic, instant, and unable to reach anything.

Imported by conftest.py after it has cleaned the environment, and by the test files that need one directly.
"""
import re
import zlib

import numpy as np

from cv_rag.index import tokenize
from cv_rag.models import LLM, LLMUnavailable, OpenAICompatLLM


class FakeEmbedder:
    """Deterministic 64-dim vectors from word hashes: similar words → similar vectors. Good enough to test plumbing.
    crc32, not hash(): Python salts hash() per process, which made retrieval differ from run to run.
    Each text also gets a tiny fingerprint of its own. Without it, texts with the same words in the same buckets
    score exactly the same, and the vector store returns ties in an order that changes from one index build to the next."""
    name = "fake"

    def encode(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, zlib.crc32(tok.encode()) % 64] += 1.0
            for j in range(3):
                out[i, zlib.crc32(f"{j}|{t}".encode()) % 64] += 0.003 * (j + 1)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class FakeReranker:
    """Word overlap between query and passage, scaled to the cross-encoder's rough range (-10 .. 10)."""
    name = "fake"

    def score(self, query, texts):
        q = set(tokenize(query))
        return [20 * len(q & set(tokenize(t))) / max(len(q), 1) - 10 for t in texts]


class FakeLLM(LLM):
    """A deterministic LLM with no memory: what it says depends only on the prompt it is handed.
    structured() and stream() come from cv_rag.models.LLM and are built on chat(), as for the real ones."""
    name = "fake"

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def chat(self, system, user, max_tokens=300):
        self.calls.append((system, user))
        if "Stand-alone question:" in user:                      # the follow-up rewrite prompt of query.rewrite
            earlier = user.split("Earlier question:", 1)[1].split("\n", 1)[0].strip().rstrip("?")
            follow = user.split("Follow-up:", 1)[1].split("\n", 1)[0].strip().rstrip("?")
            return f"{earlier}, {follow[0].lower()}{follow[1:]}?"
        question = user.rsplit("Question:", 1)[-1].strip()       # the grounded answer prompt of pipeline.build_prompt
        passages = user.count("\n[")                             # each numbered passage starts on its own line
        return f"Fake answer to “{question}” from {passages} passages [1]."


class ScriptedLLM(LLM):
    """Replies come from a queue, in order. An exception in the queue is raised. Used to drive one exact path."""
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, system, user, max_tokens=300):
        self.calls.append((system, user))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FailingLLM(LLM):
    """Every call fails the way a dead endpoint does."""
    name = "failing"

    def __init__(self):
        self.calls = 0

    def chat(self, system, user, max_tokens=300):
        self.calls += 1
        raise LLMUnavailable("the fake endpoint is down")


class ScriptedToolLLM(LLM):
    """The chat agent's LLM, from a script: each reply is a tool call ("tool_name", {arguments}), a list of them, or an
    exception to raise. An empty script raises IndexError: it proves the LLM was not called (again).
    `seen` keeps the messages and the tool choice of every call, to check what the LLM was shown."""
    name = "scripted-tools"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, system, user, max_tokens=300):
        """A plain call (structured(), e.g. the eval's connection test): the next reply must be its text."""
        self.seen.append({"system": system, "user": user})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, str), "the script expected a tool call here, not a plain call"
        return reply

    def chat_tools(self, messages, tools, tool_choice="required", max_tokens=900):
        import json
        from cv_rag.models import ToolCall, ToolReply
        self.seen.append({"messages": [dict(m) for m in messages], "choice": tool_choice})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):                              # plain text, no tool call
            return ToolReply(reply, ())
        calls = reply if isinstance(reply, list) else [reply]
        n = len(self.seen)
        return ToolReply(None, tuple(ToolCall(f"call_{n}_{i}", name, args if isinstance(args, str) else json.dumps(args))
                                     for i, (name, args) in enumerate(calls)), "tool_calls")


def answer(text, kind="cvs"):
    """The final_answer call of a script."""
    return ("final_answer", {"text": text, "kind": kind})


class ChatFakeLLM(FakeLLM):
    """FakeLLM that can also hold the chat: it searches the CVs for the last user message, then answers from the first
    passage it got, citing it. Named like an OpenAI-compatible model, so the API lets it chat."""
    name = "openai:fake"

    def chat_tools(self, messages, tools, tool_choice="required", max_tokens=900):
        import json
        from cv_rag.models import ToolCall, ToolReply
        self.calls.append(("chat_tools", messages[-1].get("content") or ""))
        n = len(self.calls)
        if messages[-1]["role"] == "user":
            asked = messages[-1]["content"][:200]
            return ToolReply(None, (ToolCall(f"c{n}", "search_cvs", json.dumps({"query": asked, "people": None, "city": None,
                                                                                 "min_years": None, "leave_out": None})),))
        found = re.search(r"^\[(\d+)\] (.+?) · ", messages[-1]["content"] or "", re.M)
        text = f"From the CVs: {found.group(2)} [{found.group(1)}]." if found else "Nothing found."
        return ToolReply(None, (ToolCall(f"c{n}", "final_answer", json.dumps({"text": text, "kind": "cvs" if found else "ask_back"})),))


class OverHTTP(OpenAICompatLLM):
    """The real OpenAI client with only its HTTP call replaced: `_send` answers what a server would send (a JSON reply,
    or an event stream), token counts included, from the fake LLM `inner`. Everything the client does around a call
    is therefore the real code: reading the reply and its `usage`, and REPORTING the call to the question's timeline
    (cv_rag/timeline.py). The other fakes replace the client itself, so with them no LLM call is ever reported.
      usage=False               the server sends no token counts
      refuses_stream_options    it refuses a stream that asks for them, as an older server does: True is HTTP 400,
                                a number is that status
    `sent` keeps every request body; `requests` counts them."""

    def __init__(self, inner, usage: bool = True, refuses_stream_options: bool = False):
        self.inner, self.with_usage, self.refuses = inner, usage, refuses_stream_options
        self.base, self.key, self.model, self.name = "http://llm.invalid/v1", "no-key", "gpt-4o-mini", "openai:fake"
        self.usage_in_streams = True
        self.sent: list[dict] = []

    @property
    def requests(self) -> int:
        return len(self.sent)

    def _send(self, max_tokens, **extra):
        import io
        import json
        import urllib.error
        self.sent.append(extra)
        messages = extra["messages"]
        usage = {"prompt_tokens": 100 + len(self.sent), "completion_tokens": 7, "total_tokens": 107 + len(self.sent),
                 "prompt_tokens_details": {"cached_tokens": 3}}
        counts = {"usage": usage} if self.with_usage else {}
        if "tools" in extra:                                    # one round of function calling
            reply = self.inner.chat_tools(messages, extra["tools"], extra.get("tool_choice"), max_tokens)
            message = {"role": "assistant", "content": reply.content,
                       "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                      for c in reply.calls]}
            body = {"choices": [{"message": message, "finish_reason": reply.finish or "tool_calls"}], **counts}
            return io.BytesIO(json.dumps(body).encode())
        if extra.get("stream") and self.refuses and "stream_options" in extra:
            try:
                raise urllib.error.HTTPError(self.base, 400 if self.refuses is True else int(self.refuses), "Refused", None, None)
            except urllib.error.HTTPError as e:
                raise LLMUnavailable(f"{self.name} at {self.base} answered HTTP {e.code}") from e
        text = self.inner.chat(messages[0]["content"], messages[1]["content"], max_tokens)
        if extra.get("stream"):
            pieces = re.findall(r"\S+\s*", text or "")
            lines = [f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n" for piece in pieces]
            if self.with_usage and (extra.get("stream_options") or {}).get("include_usage"):
                lines.append(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n")
            return io.BytesIO(("".join(lines) + "data: [DONE]\n\n").encode())
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], **counts}).encode())
