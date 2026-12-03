"""'Looks better' is not a measurement. A fixed question set, scored the same way every time.

Per question (K = 3 unless the file says otherwise):
  answerable  hit    = an expected doc is in the top K
              recall = expected docs found / expected docs (list questions have several)
              rr     = 1 / rank of the first expected doc (MRR averages this)
              stale  = an outdated version slipped in
  refuse      pass   = the pipeline refused
  optional    ordered (the expected docs are the first ones, in that order), route, sections, reason, answer_contains

compare() runs the same set through every preset of the ladder, so the table shows what each
feature buys, and what it costs (ms).
"""
from __future__ import annotations

import json
import pathlib

from .pipeline import LADDER, REFUSAL, Config, Pipeline, Result

QUESTIONS = pathlib.Path(__file__).resolve().parents[1] / "eval" / "questions.json"


def load_questions(path=QUESTIONS) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def score(item: dict, r: Result) -> dict:
    ids = [h["doc_id"] for h in r.hits]
    row = {"id": item["id"], "type": item["type"], "question": item["question"], "route": r.route, "refused": r.refused,
           "relevance": r.relevance, "ms": r.timings.get("total_ms", 0), "hit": None, "recall": None, "rr": None,
           "stale": None, "answer_ok": None, "pass": False, "note": ""}
    if item.get("refuse"):
        by_llm = bool(r.answer) and REFUSAL.lower() in r.answer.lower() and not r.refused
        wrong_reason = bool(item.get("reason")) and r.refusal_reason != item["reason"]     # only when the question states one
        row["pass"] = (r.refused or by_llm) and not wrong_reason
        row["note"] = "refused ✓" if r.refused else ("refused by the LLM ✓" if by_llm else
                                                      f"answered from {', '.join(dict.fromkeys(ids)) or 'nothing'} ✗")
        if wrong_reason:
            row["note"] += f" · reason was {r.refusal_reason}, expected {item['reason']} ✗"
        return row
    expected = item["expected"]
    found = [e for e in expected if e in ids]
    ranks = [h["rank"] for h in r.hits if h["doc_id"] in expected]
    row.update(hit=bool(ranks), recall=len(found) / len(expected), rr=1 / min(ranks) if ranks else 0.0,
               stale=bool(set(ids) & set(item.get("stale", []))))
    if r.answer and item.get("answer_contains"):
        row["answer_ok"] = all(w.lower() in r.answer.lower() for w in item["answer_contains"])
    row["pass"] = row["recall"] == 1 and not row["stale"] and row["answer_ok"] is not False
    row["note"] = f"{len(found)}/{len(expected)} found" + (f" at #{min(ranks)}" if ranks else "") \
        + (" · stale version in hits ✗" if row["stale"] else "") + (" · refused ✗" if r.refused else "") \
        + ("" if row["answer_ok"] is None else (" · answer ✓" if row["answer_ok"] else " · answer ✗"))
    # Optional checks, used by the agent's and the job-matching question sets. Each applies only when the question states it.
    if item.get("ordered"):             # a ranking: the first people in the hits, in this order
        order = list(dict.fromkeys(h["doc_id"] for h in r.hits))[:len(expected)]
        if order != expected:
            row["pass"], row["note"] = False, row["note"] + f" · order {', '.join(order) or 'none'} ✗"
    allowed = item.get("route")
    if allowed and r.route not in ([allowed] if isinstance(allowed, str) else allowed):
        row["pass"], row["note"] = False, row["note"] + f" · route {r.route} ✗"
    if item.get("sections"):            # the whole CV came back: every listed section of every expected doc is among the hits
        got = {(h["doc_id"], h["section"]) for h in r.hits}
        missing = [f"{doc} › {s}" for doc in expected for s in item["sections"] if (doc, s) not in got]
        if missing:
            row["pass"], row["note"] = False, row["note"] + f" · {len(missing)} section(s) missing ✗"
    return row


def summarize(rows: list[dict]) -> dict:
    ans = [x for x in rows if x["hit"] is not None]
    ref = [x for x in rows if x["type"] == "refuse"]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    return {"hit@k": mean([x["hit"] for x in ans]), "recall@k": mean([x["recall"] for x in ans]),
            "mrr": mean([x["rr"] for x in ans]), "refusals": f"{sum(x['pass'] for x in ref)}/{len(ref)}",
            "stale": sum(bool(x["stale"]) for x in ans),
            "passed": f"{sum(x['pass'] for x in rows)}/{len(rows)}", "avg_ms": round(sum(x["ms"] for x in rows) / max(len(rows), 1))}


def evaluate(pipeline: Pipeline, questions: dict | None = None, generate: bool = False, only: set | None = None,
             ask=None, name: str | None = None) -> dict:
    """Score a question set. `ask(question, *, history, previous, generate) -> Result` is what answers each question:
    the pipeline itself by default, or anything built on it (an agent, an HTTP client), reported under `name`.
    Whatever answers, the earlier questions of a follow-up are replayed through the plain pipeline without answers,
    so every variant starts each follow-up from exactly the same conversation memory."""
    questions = questions or load_questions()
    pipeline.warm_up()
    if ask is None:
        def ask(question, *, history, previous, generate):
            return pipeline.ask(question, history, generate=generate, previous=previous)
    rows = []
    for item in questions["questions"]:
        if only and item["id"] not in only:
            continue
        previous = []
        for earlier in item.get("history", []):                      # replay the conversation: the earlier answers' CVs
            previous = [h["doc_id"] for h in pipeline.ask(earlier, [], generate=False).hits]
        r = ask(item["question"], history=item.get("history", []), previous=previous, generate=generate)
        rows.append(score(item, r))
    return {"config": name or pipeline.cfg.name, "rows": rows, "metrics": summarize(rows)}


def compare(configs: list[Config] = LADDER, questions: dict | None = None, generate: bool = False, **pipeline_kw) -> list[dict]:
    """Run the ablation ladder; models are loaded once and shared between the pipelines."""
    questions = questions or load_questions()
    out, shared = [], {}
    for cfg in configs:
        p = Pipeline(cfg, **pipeline_kw, **shared)
        shared = {"embedder": p.embedder, "reranker": p._reranker, "llm": p._llm}
        out.append(evaluate(p, questions, generate))
        shared = {"embedder": p.embedder, "reranker": p._reranker, "llm": p._llm}
    return out


COLUMNS = ["hit@k", "recall@k", "mrr", "refusals", "stale", "passed", "avg_ms"]
QUALITY = [c for c in COLUMNS if c != "avg_ms"]      # what a baseline pins: times differ from run to run, quality must not


def baseline_of(results: list[dict]) -> dict:
    """The quality columns of a ladder run, by preset name: what `compare --save` writes."""
    return {r["config"]: {c: r["metrics"][c] for c in QUALITY} for r in results}


def check_baseline(results: list[dict], path) -> list[str]:
    """Every difference between a ladder run and a saved baseline. An empty list means quality is unchanged."""
    want, got = json.loads(pathlib.Path(path).read_text())["rows"], baseline_of(results)
    diffs = [f"{cfg}: preset is in only one of the two" for cfg in sorted(set(want) ^ set(got))]
    for cfg in want:
        diffs += [f"{cfg}: {c} is {got[cfg][c]}, the baseline says {want[cfg][c]}"
                  for c in QUALITY if cfg in got and got[cfg][c] != want[cfg][c]]
    return diffs


def as_markdown(results: list[dict]) -> str:
    lines = ["| config | " + " | ".join(COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    for r in results:
        lines.append(f"| {r['config']} | " + " | ".join(str(r["metrics"][c]) for c in COLUMNS) + " |")
    return "\n".join(lines)
