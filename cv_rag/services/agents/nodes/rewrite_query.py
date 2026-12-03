"""One more try with other words, when the first search found nothing good enough.

The LLM gets the question, the query that was searched and the queries already tried. No CV text. Its proposal is
accepted only if it is a real query for the same question: four words or more, no pointing word ("he", "them"),
not tried before, and either a topic word of the original in it or a skill or city from the graph.

What a rewrite can and cannot do: it changes the words candidates are FETCHED with. Reranking and the refusal gate
still judge against the question that was asked. So a rewrite can bring the right passage into the pool when the
first wording missed it, and it cannot turn an unanswerable question into an answerable one.
"""
from __future__ import annotations

from ....graph import entities_in
from ....index import tokenize
from ....query import REFERRING, topic_words
from ..models import Rewrite
from ..prompts import REWRITE_SYSTEM
from ..state import fallback, prepared_of, step


def acceptable(new: str, original: str, tried: list, graph) -> str | None:
    """None when the rewrite may be used, else why not."""
    if len(new.split()) < 4:
        return "shorter than four words"
    if REFERRING.search(new):
        return "it still points back at something"
    if new.strip().lower() in {t.strip().lower() for t in tried}:
        return "already tried"
    if not (set(topic_words(original)) & set(tokenize(new)) or entities_in(graph, new)):
        return "it is about something else"
    return None


def rewrite_query(state, runtime) -> dict:
    ctx = runtime.context
    original = prepared_of(state, ctx).query
    tried = [original, *state.get("tried", [])]
    proposal, reason = ctx.llm.structured(
        REWRITE_SYSTEM, f"Question: {ctx.question}\nSearched as: {original}\nAlready tried: {'; '.join(tried)}", Rewrite, 60)
    if proposal is None:
        return {"verdict": "refuse", "fallbacks": fallback(state, "rewrite", reason),
                "steps": step(state, f"rewrite: the LLM's reply was not usable ({reason}) → refuse")}
    new = " ".join(proposal.query.split())
    problem = acceptable(new, original, tried, ctx.pipeline.graph)
    if problem:
        return {"verdict": "refuse", "steps": step(state, f"rewrite: “{new}” rejected ({problem}) → refuse")}
    return {"verdict": "retry", "query": new, "tried": [*state.get("tried", []), new],
            "steps": step(state, f"rewrite: search again with “{new}”")}


def after_rewrite(state) -> str:
    return state["verdict"]
