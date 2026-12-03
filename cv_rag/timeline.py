"""What happened inside one question, in order: each step, each tool call, each LLM call, with its start and its end.

`Result.timings` says how long the steps took, summed by name. A timeline keeps every one apart and in its place, so a
trace can show the question as it ran: think, act (search_cvs), think, act (match_job), think. It is what Langfuse
draws (services/langfuse.py); with tracing off there is no timeline, and every reporter below does nothing.

The timeline of the running question is held in a context variable, so that the pipeline, the graph nodes, the tools
and the LLM client can report to it without one more argument on every function between them. Four rules keep that
safe, and each has a test:

  1. It is made active inside ONE plain function call (`with timeline.active():`), never around a `yield`. The API
     and Gradio run every piece of a stream in another context, where the setting is gone; a stream therefore
     carries its timeline itself and makes it active only while one piece is produced.
  2. A reporter reads `current()` once, when it starts, and keeps that reference. A stream that is closed early (its
     reader left) then still reports its LLM call, from wherever the closing happens.
  3. Whoever writes the trace is handed the timeline and seals it: nothing is added afterwards.
  4. Text (a prompt, a reply, a tool's arguments and result) is kept on an event ONLY when the timeline was made with
     full=True. On any other timeline it is dropped at the door: what was never kept cannot be sent.

Times are nanoseconds since the timeline began, read from the steady clock. The wall clock is read once (`began`):
it is too coarse on this machine to tell which step lies inside which.

This module imports nothing from the project: models.py and pipeline.py report to it, and neither may depend on a
service.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

KINDS = ("step", "tool", "llm")
FINISHES = {"stop", "length", "tool_calls", "content_filter", "function_call"}     # why an LLM stopped: fixed words only
USAGE = ("prompt_tokens", "completion_tokens", "total_tokens")

_CURRENT: ContextVar["Timeline | None"] = ContextVar("cv_rag_timeline", default=None)


@dataclass
class Event:
    kind: str                       # one of KINDS
    name: str                       # a fixed word: the step's, the tool's or the LLM method's name
    start: int                      # nanoseconds since the timeline began
    end: int
    facts: dict = field(default_factory=dict)     # numbers and fixed words: the model, tokens, a status
    text: dict | None = None        # {"input": …, "output": …}: only on a timeline made with full=True


class Timeline:
    def __init__(self, full: bool = False):
        self.full = full
        self.began = time.time_ns()                 # the one reading of the wall clock
        self._zero = time.perf_counter_ns()
        self.events: list[Event] = []
        self.sealed = False

    def now(self) -> int:
        return time.perf_counter_ns() - self._zero

    def add(self, kind: str, name: str, start: int, end: int | None = None, facts: dict | None = None,
            text: dict | None = None) -> None:
        """One event that has ended. Ignored once the timeline is sealed. `text` is dropped unless this is a full one."""
        if self.sealed:
            return
        self.events.append(Event(kind, name, start, self.now() if end is None else end, dict(facts or {}),
                                 dict(text) if self.full and text else None))

    @contextmanager
    def active(self):
        """Make this the timeline of whatever runs inside the block. Inside one plain function call only (rule 1)."""
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)

    def seal(self) -> list[Event]:
        """The events, in the order they started; nothing can be added after this."""
        self.sealed = True
        return sorted(self.events, key=lambda e: (e.start, -e.end))

    def tokens(self) -> dict:
        """What the LLM calls of this question used: {"input": n, "output": n}, {} when no call reported any."""
        calls = [e.facts for e in self.events if e.kind == "llm" and "tokens_in" in e.facts]
        return {"input": sum(f["tokens_in"] for f in calls), "output": sum(f.get("tokens_out", 0) for f in calls)} if calls else {}


def current() -> Timeline | None:
    return _CURRENT.get()


@contextmanager
def watching(timeline: Timeline | None):
    """`with timeline.active()` for a timeline that may be None (tracing is off): then the block just runs."""
    if timeline is None:
        yield None
        return
    with timeline.active():
        yield timeline


@contextmanager
def span(kind: str, name: str):
    """Report the block as one event of the running question. Does nothing (and yields None) when there is no
    timeline. The block may put "facts" and "text" into the dict it is given; text is built only if `note["full"]`."""
    timeline = _CURRENT.get()                       # read once, at the start (rule 2)
    if timeline is None:
        yield None
        return
    note = {"full": timeline.full}
    start = timeline.now()
    try:
        yield note
    finally:
        timeline.add(kind, name, start, facts=note.get("facts"), text=note.get("text"))


def step(name: str):
    """A plain function (never a generator) whose every call is one step of the running question."""
    def wrap(function):
        @wraps(function)
        def run(*args, **kwargs):
            with span("step", name):
                return function(*args, **kwargs)
        return run
    return wrap


def usage_facts(usage) -> dict:
    """The token counts of an OpenAI-style `usage` object, as facts: whole numbers under fixed names, nothing else of
    what the server sent. {} when there is none (a server that does not count, a stream that was not asked)."""
    if not isinstance(usage, dict):
        return {}
    def number(value):
        return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 10 ** 9 else None
    asked, written = number(usage.get("prompt_tokens")), number(usage.get("completion_tokens"))
    if asked is None:
        return {}
    facts = {"tokens_in": asked, "tokens_out": written or 0}
    details = usage.get("prompt_tokens_details")
    cached = number(details.get("cached_tokens")) if isinstance(details, dict) else None
    if cached:
        facts["tokens_cached"] = min(cached, asked)             # part of tokens_in: the server read them from its cache
    return facts


class Call:
    """One LLM call being reported: made when the call starts, closed exactly once, wherever it ends."""

    def __init__(self, timeline: Timeline, name: str, model: str):
        self.timeline, self.name, self.model = timeline, name, model
        self.start, self.closed = timeline.now(), False

    @property
    def full(self) -> bool:
        return self.timeline.full

    def close(self, status: str = "ok", usage=None, finish: str = "", asked=None, reply=None, **numbers) -> None:
        """`status`: ok | unavailable | unreadable | closed (its reader stopped before the end)."""
        if self.closed:
            return
        self.closed = True
        facts = {"model": self.model, "status": status, **usage_facts(usage),
                 **{k: v for k, v in numbers.items() if isinstance(v, int) and not isinstance(v, bool)}}
        if finish:
            facts["finish"] = finish if finish in FINISHES else "other"
        self.timeline.add("llm", self.name, self.start, facts=facts,
                          text={"input": asked, "output": reply} if self.timeline.full else None)


def llm_call(name: str, model: str) -> Call | None:
    """Start reporting one LLM call to the running question's timeline; None when there is none."""
    timeline = _CURRENT.get()
    return Call(timeline, name, model) if timeline is not None else None
