"""Are the passages good enough to answer from? Mostly a question the pipeline has already answered.

  refused by the gate     not relevant. The calibrated cross-encoder score said so; the LLM is not asked to overrule it.
  graph route             relevant. The list comes from structure, not from similarity.
  inside a memory scope   the gate is off there by design (the people are known), so this is the one place where
                          the LLM judges: it returns the numbers of the passages that help. None = not relevant.
  everything else         relevant. The gate has just let it through.

Not relevant, an LLM, and an attempt left → rewrite and search once more. Otherwise → refuse.
One case ends earlier: the guardrail's LLM thought the question is out of scope, and now the search found nothing
relevant either. Two independent signs agree, so it is out of scope, with no retry.
Without an LLM every hit is kept, which is exactly what the plain pipeline does.
"""
from __future__ import annotations

from ....pipeline import build_prompt
from ..models import Keep
from ..prompts import GRADE_SYSTEM
from ..state import fallback, prepared_of, step


def grade_documents(state, runtime) -> dict:
    ctx, retrieval = runtime.context, state["retrieval"]
    can_retry = ctx.llm is not None and state.get("attempts", 0) < ctx.max_retrieval_attempts \
        and retrieval.refusal_reason != "policy"
    if retrieval.refused and state["plan"].scope_doubt and retrieval.refusal_reason != "policy":
        return {"verdict": "out_of_scope", "steps": step(state, "grade: nothing relevant either → out of scope")}
    if retrieval.refused:
        verdict = "retry" if can_retry else "refuse"
        return {"verdict": verdict, "steps": step(state, f"grade: not relevant ({retrieval.refusal_reason}) → {verdict}")}
    prepared = prepared_of(state, ctx)
    if retrieval.route == "graph" or not prepared.scope or ctx.llm is None or not retrieval.hits:
        return {"verdict": "relevant", "steps": step(state, "grade: relevant")}
    kept, reason = ctx.llm.structured(GRADE_SYSTEM, build_prompt(prepared.query, retrieval.hits), Keep, 60)
    if kept is None:                                    # the LLM could not judge: keep everything, as the pipeline would
        return {"verdict": "relevant", "fallbacks": fallback(state, "grade", reason),
                "steps": step(state, f"grade: the LLM's reply was not usable ({reason}), every passage is kept")}
    positions = sorted({n - 1 for n in kept.keep if 1 <= n <= len(retrieval.hits)})     # numbers outside the hits are ignored
    if positions:
        return {"verdict": "relevant", "keep": positions,
                "steps": step(state, f"grade: the LLM kept passage(s) {', '.join(str(n + 1) for n in positions)} of {len(retrieval.hits)}")}
    verdict = "retry" if can_retry else "refuse"
    return {"verdict": verdict, "steps": step(state, f"grade: the LLM found no passage that helps → {verdict}")}


def after_grade(state) -> str:
    return state["verdict"]
