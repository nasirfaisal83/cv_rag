"""The three JSON shapes the agent accepts from the LLM. Anything else is rejected and counted as a fallback."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Guard(BaseModel):
    """The guardrail's proposal. The rules in nodes/guardrail.py decide what to do with it."""
    scope: int = Field(ge=0, le=100)                # how sure the LLM is that the question is about the candidates or job posts
    # A set of people · the whole CV of named candidates · one fact to search for. May be left out (null): measured,
    # gpt-4o-mini gives an out-of-scope question no kind, and the rules then decide as for a fact. Requiring it turned
    # "What is the capital of France?" into a counted failure that lost its "out of scope".
    kind: Literal["list", "cv", "fact"] | None = None
    skill: str | None = None                        # only for "list": one skill, spelled as in the graph
    word: str | None = None                         # the word of the question that means that skill ("k8s")
    follow_up: bool | None = None                   # the question continues the earlier one ("is there anyone else?"); null = no
    standalone: str | None = None                   # then: the question written in full. Rules check it (guardrail.
    #                                                 continued) before anything is searched with it. No length limit here:
    #                                                 one that is too long is turned away alone, not the whole reply


class Keep(BaseModel):
    """Grading inside a memory scope: the numbers of the passages that help answer the question."""
    keep: list[int] = Field(default_factory=list)


class Rewrite(BaseModel):
    """Other words to fetch candidates with, after a search that found nothing good enough."""
    query: str
