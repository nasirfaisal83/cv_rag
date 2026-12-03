"""The agent: a small graph of steps on top of the pipeline.

    guardrail ─┬─ fetch_cv ──────────────────────────────┐   (a whole CV from the database)
               └─ retrieve → grade_documents ─┬──────────┴→ generate_answer
                     ▲                        ├→ rewrite_query ─┐   (one retry at most; then refuse)
                     └────────────────────────┤◄───────────────┘
                                              └→ out_of_scope      (the LLM AND the search say: not about the CVs)

The rule that makes it safe: THE LLM PROPOSES, RULES DECIDE. The LLM never returns anything but text or a small
JSON object that is validated. A skill it names must exist in the graph. A candidate must be found in the
database by name or id. A retry may fetch with other words, but it is judged against the question that was
asked, under the same filters. And when the LLM is missing or fails, a rule takes its place and the result says
so (`fallbacks`). With no LLM at all, the agent is the plain pipeline plus the CV fetch.
"""
from .agentic_rag import AgenticRAG  # noqa: F401

__all__ = ["AgenticRAG"]
