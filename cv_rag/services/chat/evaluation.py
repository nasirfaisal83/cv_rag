"""How the chat agent is measured (python -m cv_rag eval --chat).

  conversations   eval/conversations.json: each conversation is asked turn by turn with the agent's OWN earlier turns
                  as its memory (question, the answer it gave, the passages behind it), as the demo and the bot do.
  regression      the two question files of the rule agent (not the job-post file: the chat never uses saved
                  posts), through the chat agent. A follow-up's earlier questions
                  are asked through the chat agent first, so it starts from its own memory, not the pipeline's. The
                  `route` and `sections` checks are the rule agent's: they are skipped when the chat answered (route
                  "chat"); a question where the chat is meant to differ is changed by the file's `overrides`.
A turn is scored by evaluate.score (expected people among the cited passages, outdated CVs, refusals, words, order),
plus the chat's own checks: `absent` (people that must not be cited), `marker` (the first line), `no_pattern`, and
`llm_calls` (the exact number of calls).

With tracing on, every turn that is scored leaves a trace (source "eval"; a conversation is one session), and its
pass or fail is a score on that trace: a turn that failed can be opened to see what the agent saw and did.
"""
from __future__ import annotations

import re

from ...evaluate import score
from .checks import GENERAL, MIXED

MARKERS = {"general": (GENERAL,), "mixed": (MIXED,), "general_or_mixed": (GENERAL, MIXED), "none": ()}


def remembered(question: str, r) -> dict:
    """The turn the next question gets: what the demo and the bot keep."""
    return {"question": question, "answer": r.answer or "", "cited": [h["id"] for h in r.hits if h.get("id")]}


def score_turn(item: dict, r, regression: bool = False) -> dict:
    item = {"type": "turn", "id": "", **item}
    if regression and r.route == "chat":
        item.pop("route", None)
        item.pop("sections", None)
    if item.get("refuse") or item.get("expected"):
        row = score(item, r)
    else:                                            # nothing to find: only what the answer says, and what it must not cite
        ids = {h["doc_id"] for h in r.hits}
        ok = None if not item.get("answer_contains") else bool(r.answer) and all(
            w.lower() in r.answer.lower() for w in item["answer_contains"])
        stale = bool(ids & set(item.get("stale", [])))
        row = {"id": item["id"], "type": item["type"], "question": item["question"], "route": r.route, "refused": r.refused,
               "relevance": None, "ms": r.timings.get("total_ms", 0), "hit": None, "recall": None, "rr": None,
               "stale": stale, "answer_ok": ok, "pass": ok is not False and not stale and not r.refused,
               "note": ("answer ✓" if ok else "answer ✗" if ok is False else "no people expected")
               + (" · refused ✗" if r.refused else "") + (" · stale version ✗" if stale else "")}
    cited = {h["doc_id"] for h in r.hits}
    absent = sorted(cited & set(item.get("absent", [])))
    if absent:
        row["pass"], row["note"] = False, row["note"] + f" · cited {', '.join(absent)} ✗"
    if "marker" in item and not item.get("refuse"):
        first = (r.answer or "").splitlines()[0] if r.answer else ""
        wanted = MARKERS[item["marker"]]
        has = any(first == m for m in (GENERAL, MIXED))
        if (wanted and first not in wanted) or (not wanted and has):
            row["pass"], row["note"] = False, row["note"] + f" · marker {item['marker']} ✗"
    if item.get("no_pattern") and r.answer and re.search(item["no_pattern"], r.answer):
        row["pass"], row["note"] = False, row["note"] + " · forbidden pattern ✗"
    if "llm_calls" in item and r.llm_calls != item["llm_calls"]:
        row["pass"], row["note"] = False, row["note"] + f" · {r.llm_calls} LLM calls, expected {item['llm_calls']} ✗"
    if r.fallbacks:
        row["note"] += " · fallbacks: " + ", ".join(r.fallbacks)
    return row


def asked(agent, question: str, turns: list, llm, tracer=None, session: str | None = None):
    """(the answer, the id of its trace or None). With a tracer that is on, the turn runs under a timeline and is traced."""
    if tracer is None or not tracer.on:
        return agent.ask(question, turns, llm=llm), None
    from ..tracing import new_trace_id, traced
    trace_id = new_trace_id()
    r = traced(tracer, lambda: agent.ask(question, turns, llm=llm), session=session, trace_id=trace_id, source="eval",
               path="chat", fingerprint=agent.pipeline.fingerprint, index_version=agent.pipeline.version)
    return r, trace_id


def session_of(run: str, name: str) -> str:
    """The session of one conversation of one run: "eval-<run>-c01". Fixed words and ids only."""
    return re.sub(r"[^a-z0-9_-]", "-", f"eval-{run}-{name}".lower())[:64]


def run_conversations(agent, conversations: list[dict], llm, only=None, on_turn=None, rows=None, tracer=None,
                      run: str = "") -> list[dict]:
    """`rows`: a list to add each scored turn to as it comes, so a run stopped by the call cap keeps what it measured.
    `tracer`, `run`: trace every turn, and score it; `run` names this run in the sessions."""
    rows = [] if rows is None else rows
    for conv in conversations:
        if only and conv["id"] not in only:
            continue
        turns = []
        for n, item in enumerate(conv["turns"], 1):
            r, trace_id = asked(agent, item["question"], turns, llm, tracer, session_of(run, conv["id"]))
            row = score_turn({**item, "id": f"{conv['id']}.{n}"}, r)
            row.update(llm_calls=r.llm_calls, fallbacks=list(r.fallbacks), steps=[s.split(":")[0] for s in r.steps])
            if trace_id:
                tracer.score(trace_id, "passed", 1 if row["pass"] else 0, "BOOLEAN")
            rows.append(row)
            if on_turn:
                on_turn(row, r)
            turns.append(remembered(item["question"], r))
    return rows


def run_questions(agent, questions: list[dict], overrides: dict, llm, only=None, on_turn=None, rows=None, tracer=None,
                  run: str = "") -> list[dict]:
    rows = [] if rows is None else rows
    for item in questions:
        if only and item["id"] not in only:
            continue
        turns, calls, session = [], 0, session_of(run, item["id"])
        for earlier in item.get("history", []):      # the conversation so far, through the chat agent itself
            before, _ = asked(agent, earlier, turns, llm, tracer, session)
            calls += before.llm_calls
            turns.append(remembered(earlier, before))
        r, trace_id = asked(agent, item["question"], turns, llm, tracer, session)
        merged = {k: v for k, v in {**item, **overrides.get(item["id"], {})}.items() if v is not None}
        row = score_turn(merged, r, regression=True)
        row.update(llm_calls=calls + r.llm_calls, fallbacks=list(r.fallbacks), steps=[s.split(":")[0] for s in r.steps])
        if trace_id:
            tracer.score(trace_id, "passed", 1 if row["pass"] else 0, "BOOLEAN")
        rows.append(row)
        if on_turn:
            on_turn(row, r)
    return rows
