"""The two ways the agent declines.

  out_of_scope  the question is not about the candidates or the job posts. A fixed sentence that does not repeat the
                user's text (so nothing typed by a user is echoed back as if the assistant had said it).
  refuse        the question is in scope, and the CVs do not answer it. The pipeline's own refusal: the exact same
                sentence the plain pipeline gives, so every caller can recognise it.
"""
from __future__ import annotations

from dataclasses import replace

from ....pipeline import Result
from ..state import prepared_of, step

OUT_OF_SCOPE = ("I can only answer questions about the candidates, their CVs and the job posts. "
                "For example: who knows Kubernetes, what did a candidate build, or show me a candidate's CV.")


def out_of_scope(state, runtime) -> dict:
    p = prepared_of(state, runtime.context)
    result = Result(p.question, p.query, p.how, "none", p.filters.describe() if p.filters else "off", [], True, None, "",
                    OUT_OF_SCOPE, dict(p.timings), list(p.scope), "out_of_scope")
    return {"result": result, "steps": step(state, "out_of_scope: not about the candidates or the job posts")}


def refuse(state, runtime) -> dict:
    ctx, retrieval = runtime.context, state["retrieval"]
    if not retrieval.refused:                   # the gate let it through, but nothing in it helps (judged inside a memory scope)
        retrieval = replace(retrieval, refused=True, refusal_reason="not_relevant")
    result = ctx.pipeline.answer(prepared_of(state, ctx), retrieval, ctx.generate)
    return {"result": result, "steps": step(state, f"refuse: {result.refusal_reason}")}
