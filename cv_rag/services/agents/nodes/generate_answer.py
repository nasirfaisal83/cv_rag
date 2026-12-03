"""Write the answer, through the pipeline's own answer(): the same grounded prompt, the same list answers, the same
sanitizer. Only the kept passages are used, and [n] in the answer is the n-th of them.

One difference from the plain pipeline: when the LLM cannot be reached at this point, the pipeline raises an error.
The agent returns the cited passages instead, as with no LLM at all, and says so in `fallbacks`.
"""
from __future__ import annotations

from ....models import LLMUnavailable, NoLLM
from ..state import fallback, prepared_of, step


def generate_answer(state, runtime) -> dict:
    ctx, retrieval, keep = runtime.context, state["retrieval"], state.get("keep")
    try:
        result = ctx.pipeline.answer(prepared_of(state, ctx), retrieval, ctx.generate, ctx.llm or NoLLM(), keep)
        return {"result": result, "steps": step(state, f"generate_answer: from {len(result.hits)} passage(s)")}
    except LLMUnavailable:
        result = ctx.pipeline.answer(prepared_of(state, ctx), retrieval, ctx.generate, NoLLM(), keep)
        return {"result": result, "fallbacks": fallback(state, "answer", "llm_unavailable"),
                "steps": step(state, "generate_answer: the LLM is not available, the passages are shown instead")}
