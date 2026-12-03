"""Paid replies, kept: a measurement with the real LLM is recorded call by call, so that a change to a RULE (a check,
a tool's answer that the LLM already saw is not one) can be measured again for free.

  Recorder   passes every call on and appends one JSON line per call: which kind, a hash of exactly what was sent,
             and the reply. The file holds questions, CV passages and answers: keep it on this machine (the scratch
             folder, or traces/, which is git-ignored and readable by its owner only).
  Replayer   answers from such a file, in order. A call whose request differs from the recorded one stops the
             replay (ReplayDiffers): from that call on, the LLM would have seen something else, so its old reply
             says nothing. Nothing is sent anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib

from ...models import LLM, LLMUnavailable, ToolCall, ToolReply


class ReplayDiffers(LLMUnavailable):
    """The replayed run asked the LLM something the recorded run did not."""


def request_hash(kind: str, *parts) -> str:
    return hashlib.sha256(json.dumps([kind, *parts], sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:24]


class Recorder(LLM):
    def __init__(self, inner, path):
        self.inner, self.name, self.base = inner, inner.name, getattr(inner, "base", "")
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, kind: str, key: str, reply) -> None:
        """One line, in a file only its owner can read: created so, and made so again before every write (a file
        that existed already, made by another program, may have been readable by others)."""
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, (json.dumps({"kind": kind, "request": key, "reply": reply}, ensure_ascii=False) + "\n").encode("utf-8"))
        finally:
            os.close(fd)

    def chat(self, system, user, max_tokens=300):
        reply = self.inner.chat(system, user, max_tokens)
        self._write("chat", request_hash("chat", system, user), reply)
        return reply

    def structured(self, system, user, schema, max_tokens=300):
        found, reason = self.inner.structured(system, user, schema, max_tokens)
        self._write("structured", request_hash("structured", system, user, schema.__name__),
                    {"value": found.model_dump() if found is not None else None, "reason": reason})
        return found, reason

    def chat_tools(self, messages, tools, tool_choice="required", max_tokens=900):
        reply = self.inner.chat_tools(messages, tools, tool_choice, max_tokens)
        self._write("chat_tools", request_hash("chat_tools", messages, tools, tool_choice),
                    {"content": reply.content, "finish": reply.finish,
                     "calls": [[c.id, c.name, c.arguments] for c in reply.calls]})
        return reply


class Replayer(LLM):
    def __init__(self, path, name: str = "openai:replayed"):
        self.lines = [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.name, self.base, self.at = name, "", 0

    def _next(self, kind: str, key: str):
        if self.at >= len(self.lines):
            raise ReplayDiffers(f"the recording has {len(self.lines)} calls; call {self.at + 1} was not recorded")
        line = self.lines[self.at]
        if line["kind"] != kind or line["request"] != key:
            raise ReplayDiffers(f"call {self.at + 1} asks something the recorded run did not")
        self.at += 1
        return line["reply"]

    def chat(self, system, user, max_tokens=300):
        return self._next("chat", request_hash("chat", system, user))

    def structured(self, system, user, schema, max_tokens=300):
        reply = self._next("structured", request_hash("structured", system, user, schema.__name__))
        return (schema.model_validate(reply["value"]) if reply["value"] is not None else None), reply["reason"]

    def chat_tools(self, messages, tools, tool_choice="required", max_tokens=900):
        reply = self._next("chat_tools", request_hash("chat_tools", messages, tools, tool_choice))
        return ToolReply(reply["content"], tuple(ToolCall(*c) for c in reply["calls"]), reply["finish"])
