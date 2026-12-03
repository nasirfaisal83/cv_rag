"""What the nodes hand to each other. A node returns only the keys it changes."""
from __future__ import annotations

from typing import TypedDict

from ...pipeline import Result, Retrieval


class AgentState(TypedDict, total=False):
    prepared: object                # pipeline.Prepared, when the guardrail replaced the one of the context: its LLM saw a
    #                                 follow-up that the rules missed, and the rules accepted the full question it wrote
    plan: object                    # nodes.guardrail.Plan: the route and what it needs
    query: str | None               # other words to fetch with on a retry (None = the stand-alone query)
    tried: list                     # queries already searched with
    attempts: int                   # searches run so far
    retrieval: Retrieval            # the latest search
    keep: list | None               # positions of the hits to answer from (None = all)
    verdict: str                    # after grading: "relevant" | "retry" | "refuse" | "out_of_scope"; after a rewrite: "retry" | "refuse"
    result: Result                  # set by the last node
    steps: list                     # the path taken, for the result and the demo
    fallbacks: list                 # where the LLM failed and a rule took over
    spans: list                     # (step name, milliseconds) for every step that ran, in order: filled by the timer around each node


def prepared_of(state: AgentState, ctx):
    """The prepared question every node works with: the guardrail's, when it accepted a follow-up, else the one
    prepare() decided before the graph ran. Nodes read it here, never from ctx.prepared directly."""
    return state.get("prepared") or ctx.prepared


def step(state: AgentState, text: str) -> list:
    return [*state.get("steps", []), text]


def fallback(state: AgentState, where: str, reason: str) -> list:
    return [*state.get("fallbacks", []), f"{where}: {reason}"]
