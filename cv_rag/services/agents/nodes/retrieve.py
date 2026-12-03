"""Search, through the pipeline's own search(). Nothing is re-implemented here.

The course fabricates a tool call at this point and lets the framework run it. No LLM chooses this step, so a
direct call is simpler, and it keeps the hits as data (ids, ranks, scores), which is why citations work.

A retry differs from the first search in one thing only: the words candidates are fetched with. The filters and
the memory scope live in `prepared` and cannot change, the route is repeated, and reranking and the refusal gate
still judge against the question that was asked.
"""
from __future__ import annotations

from ..state import prepared_of, step


def retrieve(state, runtime) -> dict:
    ctx, plan = runtime.context, state["plan"]
    previous = state.get("retrieval")
    if previous is None:                                # the first search: as the guardrail planned it
        entities, route = (list(plan.entities) if plan.entities else None), plan.force
    else:                                               # a retry: the same route as before, with other words
        entities, route = (previous.entities or None), ("graph" if previous.route == "graph" else "search")
    retrieval = ctx.pipeline.search(prepared_of(state, ctx), query=state.get("query"), entities=entities, route=route)
    if retrieval.refusal_reason == "policy":            # the fairness rule: search() did not search at all
        return {"retrieval": retrieval, "keep": None, "steps": step(state, "retrieve: not searched")}
    attempts = state.get("attempts", 0) + 1
    words = f" with “{retrieval.query}”" if state.get("query") else ""
    found = f"{len(retrieval.hits)} hits" + (", refused by the gate" if retrieval.refused else "")
    return {"retrieval": retrieval, "attempts": attempts, "keep": None,
            "steps": step(state, f"retrieve #{attempts}: {retrieval.route}{words}, {found}")}
