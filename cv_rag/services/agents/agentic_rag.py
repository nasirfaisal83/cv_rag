"""AgenticRAG: the graph, compiled once, and ask(), which has the same shape as Pipeline.ask().

LangGraph runs the steps; the pipeline does the work. Every node calls prepare / search / answer or the database,
so there is one implementation of each rule, and the agent can be compared with the pipeline question by question.
"""
from __future__ import annotations

import os
import time
from dataclasses import replace
from functools import lru_cache, wraps

from ... import timeline
from ...pipeline import Pipeline, Result
from ...policy import check_question
from ...query import is_follow_up
from ..database import Database
from .context import AgentContext, CountingLLM
from .nodes.fetch_cv import after_fetch, fetch_cv
from .nodes.generate_answer import generate_answer
from .nodes.grade_documents import after_grade, grade_documents
from .nodes.guardrail import after_guardrail, guardrail
from .nodes.match_job import match_job
from .nodes.out_of_scope import out_of_scope, refuse
from .nodes.retrieve import retrieve
from .nodes.rewrite_query import after_rewrite, rewrite_query
from .state import AgentState

TRACING_SWITCHES = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")


def tracing_is_on() -> str | None:
    """The name of the variable that would make LangGraph upload this graph's state (questions, CV passages), if any."""
    return next((name for name in TRACING_SWITCHES if os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")), None)


def timed(name: str, node):
    """The same node, with a stopwatch around it: every step that runs adds (name, milliseconds) to the state, and
    is one step on the timeline of the running question, if there is one (timeline.py).
    The nodes themselves know nothing about it, so a trace can say how long each step took."""
    @wraps(node)
    def run(state, runtime):
        started = time.perf_counter()
        with timeline.span("step", name):
            out = node(state, runtime)
        return {**out, "spans": [*state.get("spans", []), (name, round((time.perf_counter() - started) * 1000))]}
    return run


@lru_cache(maxsize=1)
def compiled_graph():
    """The graph, built once per process. It holds no pipeline and no data: those arrive with each request."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(AgentState, context_schema=AgentContext)
    for name, node in (("guardrail", guardrail), ("fetch_cv", fetch_cv), ("match_job", match_job), ("retrieve", retrieve),
                       ("grade_documents", grade_documents), ("rewrite_query", rewrite_query),
                       ("generate_answer", generate_answer), ("out_of_scope", out_of_scope), ("refuse", refuse)):
        graph.add_node(name, timed(name, node))
    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", after_guardrail, {"cv": "fetch_cv", "match": "match_job", "search": "retrieve"})
    graph.add_conditional_edges("fetch_cv", after_fetch, {"done": END, "read": "generate_answer"})
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges("grade_documents", after_grade,
                                {"relevant": "generate_answer", "retry": "rewrite_query", "refuse": "refuse",
                                 "out_of_scope": "out_of_scope"})
    graph.add_conditional_edges("rewrite_query", after_rewrite, {"retry": "retrieve", "refuse": "refuse"})
    for last in ("match_job", "generate_answer", "out_of_scope", "refuse"):
        graph.add_edge(last, END)
    return graph.compile()


class AgenticRAG:
    def __init__(self, pipeline: Pipeline, database: Database, max_retrieval_attempts: int = 2, guardrail_threshold: int = 60):
        switch = tracing_is_on()
        if switch:
            raise RuntimeError(f"{switch} is on: LangGraph would upload every question and every retrieved CV passage. "
                               f"Unset it before starting the agent.")
        self.pipeline, self.database = pipeline, database
        self.max_retrieval_attempts, self.guardrail_threshold = max_retrieval_attempts, guardrail_threshold
        self.graph = compiled_graph()

    def ask(self, question: str, history: list[str] | tuple = (), generate: bool = True,
            previous: list[str] | tuple = ()) -> Result:
        """The same arguments and the same Result as Pipeline.ask(), plus steps, attempts, llm_calls and fallbacks."""
        started, p = time.perf_counter(), self.pipeline
        llm = p.llm if generate else None                   # the LLM routes only when an answer is asked for
        llm = None if llm is None or getattr(llm, "name", "") == "none" else CountingLLM(llm)
        wants_rewrite = bool(llm and p.cfg.rewrite and history and is_follow_up(question)
                             and not p._scope(question, previous) and not check_question(question))
        prepared = p.prepare(question, history, previous, llm if wants_rewrite else None)
        fallbacks = ["rewrite: llm_unavailable"] if "LLM unavailable" in prepared.how else []
        context = AgentContext(p, self.database, prepared, question, tuple(history), generate, llm,
                               self.max_retrieval_attempts, self.guardrail_threshold, tuple(previous))
        state = self.graph.invoke({"steps": [], "fallbacks": fallbacks, "attempts": 0, "tried": [], "spans": []}, context=context)
        result = state["result"]
        timings = {k: v for k, v in result.timings.items() if k != "total_ms"}
        for name, spent in state.get("spans", []):          # one entry per step; a step that ran twice is added up
            timings[f"step_{name}_ms"] = timings.get(f"step_{name}_ms", 0) + spent
        timings["total_ms"] = round((time.perf_counter() - started) * 1000)        # the whole agent, LLM calls included
        return replace(result, timings=timings, steps=state["steps"], attempts=state.get("attempts", 0),
                       llm_calls=llm.calls if llm else 0, fallbacks=[*state["fallbacks"], *result.fallbacks])

    def diagram(self) -> str:
        """The graph as a Mermaid diagram."""
        return self.graph.get_graph().draw_mermaid()
