"""One line per question: which path it took, how long each step took, what was found.

A trace answers "what did the system do for that question?" after the answer is gone from the screen. It is
written as one JSON object per line into traces/<date>.jsonl, by whatever answered: the API, the command line,
the demo.

CVs are personal data, and so is what an HR user asks about a candidate. So a line is built by ONE function,
record(), from a fixed list of fields, and by default none of them is text that a person wrote:

    ids and numbers   trace id, time, doc ids, section names, ranks, scores, times, counts
    fixed words       the route, how the query was produced, the names of the agent's steps, refusal reasons
    lengths           how long the question and the answer were, not what they said

The agent's full step lines are NOT among them: "rewrite: search again with …" repeats the question in other words.
Two fields come from the files, not from a fixed list, so they are checked: a doc id is written only when it looks
like an id (a file with no header is named after its file, which can be a person's name), and a section name only
when it is one of the usual headings. Anything else is written as a short hash, or as "(other)".

With CV_RAG_TRACE_CONTENT=full a line also holds the question, the searched query, the answer, the full step lines
and the doc ids and section names as they are. That is a choice for a machine whose traces only the HR user reads.
The passages are not copied into a line; an answer can of course quote them.

No LangChain or LangSmith callback is used anywhere: those record whole prompts.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone

from ..pipeline import Result

log = logging.getLogger("cv_rag.trace")
TRACE_DIR = pathlib.Path(__file__).resolve().parents[2] / "traces"
REMEMBERED = 5000                   # how many recent traces can still be given feedback
MARKS = 5                           # how often one answer can be marked: feedback is a note, not a place to store data
SECTIONS = {"", "Title", "Profile", "Summary", "Skills", "Experience", "Education", "Languages", "Projects",
            "Certifications", "Must have", "Nice to have", "Responsibilities", "Requirements", "Location", "About"}


def safe_id(doc_id: str) -> str:
    """The doc id when it looks like one (\"cand-009-2023\": small letters, digits and dashes, with a digit in it), else
    a short hash of it. A document with no id in its header is named after its file, and a file can be named after a
    person: \"lina-haddad\" is hashed. (\"lina-haddad-2023\" is not: name the files by id.)"""
    looks_like_one = re.fullmatch(r"[a-z0-9-]{1,64}", doc_id) and re.search(r"\d", doc_id)
    return doc_id if looks_like_one else "doc:" + hashlib.sha256(doc_id.encode()).hexdigest()[:10]


def new_trace_id() -> str:
    return uuid.uuid4().hex         # 32 hex characters: also what Langfuse accepts as a trace id


def filter_fields(result: Result) -> dict:
    """The filters of a result as separate fields. Read from Filters.describe(), whose words are fixed."""
    text = result.filters or ""
    city, years = re.search(r"city=([^,]+)", text), re.search(r"years>=(\d+)", text)
    left_out = re.search(r"not the previous results \(([^)]*)\)", text)       # "anyone else?": how many, never which
    return {"current_only": "current only" in text, "city": city.group(1) if city else None,
            "min_years": int(years.group(1)) if years else None, "scope_size": len(result.scope),
            "excluded": len(left_out.group(1).split(", ")) if left_out else 0}


def record(result: Result | None, *, trace_id: str, source: str, path: str, key: str | None = None, cache: str = "off",
           fingerprint: str | None = None, content: str = "ids", status: str = "ok", now: datetime | None = None,
           index_version: int | None = None, timeline=None, session: str | None = None) -> dict:
    """The one place where a trace line is made. `result` is None when the question failed before there was one.
    `timeline`: the question's timeline (cv_rag/timeline.py), when one was kept: the line takes from it the token
    counts of the LLM calls, two numbers. `session` is not part of a line: Langfuse groups a conversation by it."""
    line = {"trace_id": trace_id, "time": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
            "source": source, "path": path, "key": key[:12] if key else None, "status": status, "cache": cache,
            "fingerprint": fingerprint, "index_version": index_version,
            "tokens": timeline.tokens() if timeline is not None else {}}
    if result is None:
        return line
    line.update(
        route=result.route, how=result.how, relevance=result.relevance, refused=result.refused,
        refusal_reason=result.refusal_reason, filters=filter_fields(result),
        steps=[step.split(":", 1)[0] for step in result.steps],          # the names only: the rest can repeat the question
        attempts=result.attempts, llm_calls=result.llm_calls, fallbacks=list(result.fallbacks),
        timings=dict(result.timings), question_chars=len(result.question), answer_chars=len(result.answer or ""),
        hits=[{"doc_id": h["doc_id"] if content == "full" else safe_id(h["doc_id"]),
               "section": h.get("section", "") if content == "full" or h.get("section", "") in SECTIONS else "(other)",
               "rank": h.get("rank"), "score": h.get("score")} for h in result.hits])
    if cache == "hit":                              # the answer is the stored one; what THIS request cost is nothing
        line.update(attempts=0, llm_calls=0)
    if content == "full":
        line.update(question=result.question, query=result.query, answer=result.answer, steps_full=list(result.steps))
    return line


class NullTracer:
    """Tracing is off: nothing is written, and nothing is remembered."""
    on = False

    def timeline(self):
        return None                         # nobody would read it: the question runs with no timeline at all

    def trace(self, result, **about) -> None:
        return None

    def owner(self, trace_id: str) -> str | None:
        return None

    def may_mark(self, trace_id: str) -> bool:
        return False

    def feedback(self, trace_id: str, key: str | None, score: int, comment: str = "") -> bool:
        return False

    def score(self, trace_id: str, name: str, value, kind: str = "NUMERIC") -> bool:
        return False

    def flush(self, timeout: float = 5.0) -> bool:
        return True

    def state(self) -> str:
        return "off"


class Remembering:
    """Which key asked the question of which trace, and how often an answer was marked: what a tracer must remember
    so that only the key that asked can mark an answer, a few times at most."""

    def __init__(self):
        self.lock = threading.Lock()
        self.recent: OrderedDict[str, str | None] = OrderedDict()      # trace id → the key that asked: who may give feedback
        self.marks: dict[str, int] = {}                                 # trace id → how often it was marked

    def remember(self, trace_id: str, key: str | None) -> None:
        with self.lock:
            self.recent[trace_id] = key
            while len(self.recent) > REMEMBERED:
                self.recent.popitem(last=False)

    def owner(self, trace_id: str) -> str | None:
        """The key that asked the question of this trace, "" when it was asked without one, None when it is not known."""
        with self.lock:
            return (self.recent[trace_id] or "") if trace_id in self.recent else None

    def may_mark(self, trace_id: str) -> bool:
        with self.lock:
            return self.marks.get(trace_id, 0) < MARKS

    def count_mark(self, trace_id: str) -> None:
        with self.lock:
            self.marks[trace_id] = self.marks.get(trace_id, 0) + 1
            for old in [t for t in self.marks if t not in self.recent]:      # as bounded as the traces it belongs to
                del self.marks[old]


class JsonlTracer(Remembering):
    """traces/<date>.jsonl, one object per line, a file per day (UTC). Only the owner of the folder can read it."""
    on = True

    def __init__(self, folder=TRACE_DIR, content: str = "ids", clock=lambda: datetime.now(timezone.utc)):
        super().__init__()
        self.folder, self.content, self.clock = pathlib.Path(folder).expanduser(), content, clock
        self.failed = 0

    def timeline(self):
        from ..timeline import Timeline
        return Timeline(full=False)         # for the token counts of the line; a line never holds a prompt

    def _append(self, name: str, line: dict) -> bool:
        """Add one line. The folder and the file are made owner-only every time: a folder that was already there,
        made by hand, would otherwise keep whatever permissions it had."""
        try:
            with self.lock:
                self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                os.chmod(self.folder, 0o700)
                handle = os.open(self.folder / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                os.fchmod(handle, 0o600)
                with os.fdopen(handle, "a", encoding="utf-8") as file:
                    file.write(json.dumps(line, ensure_ascii=False) + "\n")
            return True
        except OSError as e:                # a full disk or a read-only folder must never fail the question itself
            self.failed += 1
            if self.failed == 1:
                log.warning("traces cannot be written to %s (%s); questions are still answered", self.folder, type(e).__name__)
            return False

    def trace(self, result: Result | None, **about) -> None:
        now = self.clock()
        line = record(result, content=self.content, now=now, **about)
        self.remember(line["trace_id"], about.get("key"))
        self._append(f"{now:%Y-%m-%d}.jsonl", line)

    def feedback(self, trace_id: str, key: str | None, score: int, comment: str = "") -> bool:
        """Whether the mark was written."""
        self.count_mark(trace_id)
        return self._append("feedback.jsonl", {"trace_id": trace_id, "time": self.clock().isoformat(timespec="seconds"),
                                               "key": key[:12] if key else None, "score": score, "comment": comment})

    def score(self, trace_id: str, name: str, value, kind: str = "NUMERIC") -> bool:
        """A score that a program gives (an evaluation's pass or fail): one line in scores.jsonl."""
        return self._append("scores.jsonl", {"trace_id": trace_id, "time": self.clock().isoformat(timespec="seconds"),
                                             "name": name, "value": value})

    def flush(self, timeout: float = 5.0) -> bool:
        return True

    def state(self) -> str:
        return "ok"


class Tracers:
    """Several tracers as one (the JSONL file and Langfuse): each gets every trace and every mark. Who may mark an
    answer is asked of the first; they all saw the same traces."""
    on = True

    def __init__(self, tracers):
        self.tracers = list(tracers)

    def timeline(self):
        from ..timeline import Timeline
        return Timeline(full=any(t.timeline().full for t in self.tracers))

    def trace(self, result, **about) -> None:
        for tracer in self.tracers:
            tracer.trace(result, **about)

    def owner(self, trace_id: str) -> str | None:
        return self.tracers[0].owner(trace_id)

    def may_mark(self, trace_id: str) -> bool:
        return self.tracers[0].may_mark(trace_id)

    def feedback(self, trace_id: str, key: str | None, score: int, comment: str = "") -> bool:
        """Whether the mark was written somewhere: every tracer is asked, also after one has."""
        return any([tracer.feedback(trace_id, key, score, comment) for tracer in self.tracers])

    def score(self, trace_id: str, name: str, value, kind: str = "NUMERIC") -> bool:
        return any([tracer.score(trace_id, name, value, kind) for tracer in self.tracers])

    def flush(self, timeout: float = 5.0) -> bool:
        return all([tracer.flush(timeout) for tracer in self.tracers])

    def state(self) -> str:
        """What /api/v1/health says about tracing: degraded while one of them cannot be reached."""
        return "degraded" if any(tracer.state() == "degraded" for tracer in self.tracers) else "ok"


def traced(tracer, run, *, session: str | None = None, **about) -> Result:
    """One question, run under the tracer's timeline and traced whatever becomes of it: for the programs that ask a
    question themselves (the command line, the demo on its own, the evaluation). `run()` returns the Result. A model
    that cannot be reached leaves its line too, and the error goes on to the caller. The API has its own (answering.py)."""
    from ..models import LLMUnavailable
    from ..timeline import watching
    watch = tracer.timeline()
    try:
        with watching(watch):                       # set and reset inside this one call (timeline.py, rule 1)
            result = run()
    except LLMUnavailable:
        tracer.trace(None, status="llm_unavailable", timeline=watch, session=session, **about)
        raise
    tracer.trace(result, timeline=watch, session=session, **about)
    return result


def make_tracer(settings, opener=None) -> NullTracer | JsonlTracer | Tracers:
    """CV_RAG_TRACE: off, jsonl, langfuse, or both with a comma. Any other word is off.
    `opener` stands in for the network of the Langfuse tracer, in tests."""
    wanted = {word.strip() for word in settings.trace.lower().split(",")}
    tracers = []
    if "jsonl" in wanted:
        tracers.append(JsonlTracer(settings.trace_dir or TRACE_DIR, "full" if settings.trace_content.lower() == "full" else "ids"))
    if "langfuse" in wanted:
        from .langfuse import tracer_from
        tracers.append(tracer_from(settings, opener))
    return NullTracer() if not tracers else tracers[0] if len(tracers) == 1 else Tracers(tracers)


def read_traces(folder=TRACE_DIR, last: int = 20) -> list[dict]:
    """The last `last` trace lines, oldest first. Lines that cannot be read are skipped."""
    lines: list[dict] = []
    files = sorted(p for p in pathlib.Path(folder).glob("*.jsonl") if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.stem))
    for path in reversed(files):
        day = []
        for text in path.read_bytes().decode("utf-8", "replace").splitlines():     # a line cut in the middle of a letter is one bad line
            try:
                line = json.loads(text)
            except ValueError:
                continue
            if isinstance(line, dict) and "trace_id" in line and "time" in line:
                day.append(line)
        lines = day + lines
        if len(lines) >= last:
            break
    return lines[-last:]
