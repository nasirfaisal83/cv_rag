"""What one request carries through the graph. Its LLM is a models.CountingLLM, so the result can say how many calls were made.

The compiled graph is built once and holds nothing: no pipeline, no database, no question. Everything a node
needs arrives in the AgentContext of that one request, so the same graph serves every request and every index.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...models import CountingLLM
from ...pipeline import Pipeline, Prepared
from ..database import Database


@dataclass(frozen=True)
class AgentContext:
    pipeline: Pipeline
    database: Database
    prepared: Prepared              # decided once, before the graph runs: stand-alone query, filters, memory scope
    question: str
    history: tuple
    generate: bool
    llm: CountingLLM | None         # None = rules only (no LLM configured, or no answer was asked for)
    max_retrieval_attempts: int = 2     # the first search plus at most one retry
    guardrail_threshold: int = 60       # a scope score below this means "not about the candidates"
    previous: tuple = ()                # the doc ids behind the last answer: to prepare a follow-up the guardrail accepts
