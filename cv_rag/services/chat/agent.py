"""ChatAgent: an agent that holds a conversation about the candidates, and about anything else.

The rule agent (services/agents) decides the route by rule and lets the LLM propose. Here the LLM IS the agent: it
plans, chooses its tools (OpenAI function calling), makes reasonable assumptions and says them, asks when it is
stuck, and writes the answer. Only harm is guarded against, never its judgment:
  guard    the fairness rule, before any LLM call (a pasted ad keeps its other lines, memory.kept_question)
  think    one LLM call per round, at most MAX_ROUNDS; it must call a tool, and the last round must answer
  act      the tool runs (tools.py: outdated CVs and protected attributes stay out); show_cv ends the turn
  finish   the answer is checked (checks.py): a person it names without a citation of their own gets ONE more round,
           then a warning line; links no CV holds are disarmed
LangGraph runs the loop, as it runs the rule agent. Every failure of the LLM is counted in `fallbacks`; a model that
cannot be reached raises LLMUnavailable, as the pipeline's answer step does.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TypedDict

from ...models import Capped, CountingLLM
from ...pipeline import Pipeline, Result
from ...policy import POLICY_REFUSAL, protected_attribute, sanitize_answer
from ...query import continues_away
from ..agents.agentic_rag import timed, tracing_is_on
from ..database import Database
from . import checks, memory
from .prompts import RETRY, SYSTEM
from .tools import KINDS, TOOL_NAMES, TOOLS, Toolbox, arguments

MAX_ROUNDS = 8                      # LLM rounds of one turn, the last forced to answer: room to rank, read and compare
MAX_CALLS = MAX_ROUNDS + 1          # and one more for an answer whose citations were refused: what the API reserves
UNFINISHED = "I could not finish this one in the steps I have. Please ask it another way, or in smaller parts."
FINAL = {"type": "function", "function": {"name": "final_answer"}}


@dataclass
class ChatContext:
    pipeline: Pipeline
    database: Database
    llm: CountingLLM
    toolbox: Toolbox
    people: checks.People
    max_rounds: int = MAX_ROUNDS


class ChatState(TypedDict, total=False):
    messages: list
    rounds: int
    pending: list                   # the tool calls of the last reply, not answered yet
    final: dict                     # {"id", "text", "kind"} once final_answer was called
    retried: bool
    result: Result
    fallbacks: list
    spans: list


def think(state, runtime) -> dict:
    ctx = runtime.context
    rounds = state.get("rounds", 0) + 1
    must_answer = rounds >= ctx.max_rounds or state.get("retried", False)
    reply = ctx.llm.chat_tools(state["messages"], TOOLS, FINAL if must_answer else "required", 1200)
    falls = list(state.get("fallbacks", []))
    if reply.finish == "length":
        falls.append("chat: cut_off")
    message = {"role": "assistant", "content": reply.content}
    if reply.calls:
        message["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in reply.calls]
        return {"messages": [*state["messages"], message], "rounds": rounds, "pending": list(reply.calls), "fallbacks": falls}
    falls.append("chat: no_tool_call")              # it answered in plain text: taken as the answer, and counted
    return {"messages": [*state["messages"], message], "rounds": rounds, "pending": [], "fallbacks": falls,
            "final": {"id": None, "text": reply.content or "", "kind": "cvs"}}


def act(state, runtime) -> dict:
    ctx, box = runtime.context, runtime.context.toolbox
    messages, falls, final = list(state["messages"]), list(state.get("fallbacks", [])), state.get("final")
    for n, call in enumerate(state.get("pending", [])):
        args = arguments(call.arguments)
        if n > 0:                                    # one call a round, whatever the server allowed: the budget counts on it
            falls.append("chat: parallel_calls")
            out = "Not run: one tool call at a time. Call it again if it is still needed."
        elif call.name not in TOOL_NAMES:
            falls.append("chat: unknown_tool")
            out = f"There is no tool of that name. The tools: {', '.join(TOOL_NAMES)}."
        elif args is None:
            falls.append("chat: bad_arguments")
            out = "The arguments are not a JSON object. Call the tool again."
        elif call.name == "final_answer":
            kind = args.get("kind") if args.get("kind") in KINDS else "cvs"
            final = {"id": call.id, "text": str(args.get("text") or ""), "kind": kind}
            continue                                 # answered in finish: accepted, or sent back once
        elif final is not None or box.shown is not None:
            out = "Not run: the turn is already answered."
        else:
            out = box.run(call.name, args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
    if box.shown is not None:                        # show_cv: the document is the answer
        text, hits = box.shown
        hits = [dict(h, rank=i) for i, h in enumerate(hits, 1)]
        result = Result("", "", "chat", "cv", "current only", hits, answer=sanitize_answer(text, hits))
        return {"messages": messages, "pending": [], "fallbacks": falls, "result": result}
    if final is None and state.get("rounds", 0) > ctx.max_rounds:     # even the forced answer did not come: stop, counted
        falls.append("chat: no_answer")
        final = {"id": None, "text": UNFINISHED, "kind": "chat"}
    return {"messages": messages, "pending": [], "fallbacks": falls, **({"final": final} if final else {})}


def after_act(state) -> str:
    if "result" in state:
        return "done"
    return "finish" if state.get("final") else "think"


def finish(state, runtime) -> dict:
    ctx, box, final = runtime.context, runtime.context.toolbox, state["final"]
    falls = list(state.get("fallbacks", []))
    bad = checks.uncited_people(final["text"], box.hits, ctx.people)     # every kind: a fact about a person needs
    warn = False                                                          # that person's own passage
    if bad:
        if not state.get("retried") and final["id"] and state.get("rounds", 0) < ctx.max_rounds + 1:   # within the cap
            answer = {"role": "tool", "tool_call_id": final["id"],
                      "content": RETRY.format(units="\n".join(f"- {u}" for u in bad))}
            return {"messages": [*state["messages"], answer], "retried": True, "final": None}
        falls.append("chat: uncited_candidate")
        warn = True
    answer, kept, refused, reason, more = checks.finish(final["text"], final["kind"], box.hits, ctx.people, box.match,
                                                        box.notes, warn)
    result = Result("", "", "chat", "chat", "current only", kept, refused, answer=answer, refusal_reason=reason)
    return {"result": result, "fallbacks": falls + more}


def after_finish(state) -> str:
    return "done" if "result" in state else "think"


@lru_cache(maxsize=1)
def compiled_graph():
    """The loop, built once per process. It holds no pipeline and no data: those arrive with each question."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(ChatState, context_schema=ChatContext)
    for name, node in (("think", think), ("act", act), ("finish", finish)):
        graph.add_node(name, timed(name, node))
    graph.add_edge(START, "think")
    graph.add_edge("think", "act")
    graph.add_conditional_edges("act", after_act, {"done": END, "finish": "finish", "think": "think"})
    graph.add_conditional_edges("finish", after_finish, {"done": END, "think": "think"})
    return graph.compile()


@dataclass
class ChatAgent:
    pipeline: Pipeline
    database: Database
    max_rounds: int = MAX_ROUNDS
    graph: object = field(default=None, repr=False)

    def __post_init__(self):
        switch = tracing_is_on()
        if switch:
            raise RuntimeError(f"{switch} is on: LangGraph would upload every question and every retrieved CV passage. "
                               f"Unset it before starting the chat.")
        self.graph = compiled_graph()

    def system(self) -> str:
        skills = ", ".join(sorted(n[1] for n in self.pipeline.graph.nodes if n[0] == "skill"))
        return SYSTEM.format(cities=", ".join(self.pipeline.cities), skills=skills)

    def away(self, question: str, earlier: list) -> list[str]:
        """"Is there anyone else?": every CV of the people of the last answer, and, while each earlier question also asked
        for someone else, of the answers before it (a third "anyone else?" goes on after ranks 6 to 10, not after 1 to 5).
        The pipeline's own rule decides what continues (query.continues_away). [] = nobody is left out."""
        owner = {c["doc_id"]: c["meta"].get("candidate_id") for c in self.pipeline.chunks}
        people, current = set(), question
        for asked, cited in reversed(earlier):
            if not continues_away(current, asked):
                break
            people |= {owner.get(str(c).split("#")[0]) for c in cited} - {None}
            current = asked
        return [doc for doc, who in owner.items() if who in people]

    def ask(self, question: str, turns=(), llm=None) -> Result:
        """One turn of the conversation. `turns`: the earlier ones, [{question, answer, cited}], oldest first.
        `llm`: an LLM in place of the pipeline's own (the API hands in one that counts its calls)."""
        started = time.perf_counter()
        earlier_question = next((q for q in (str(t.get("question") or "") for t in reversed(list(turns or [])))
                                 if q and memory.kept_question(q)[0]), None)
        kept, dropped = memory.kept_question(question, earlier_question)
        if kept is None:                             # the fairness rule: no LLM call, nothing searched
            return Result(question, question, "not searched (policy)", "none", "off", [], True, None, "", POLICY_REFUSAL,
                          {"total_ms": round((time.perf_counter() - started) * 1000)}, refusal_reason="policy")
        counting = CountingLLM(Capped(llm or self.pipeline.llm, self.max_rounds + 1))   # this turn's calls, never more than reserved
        messages, carried, said, earlier = memory.build(self.system(), turns, kept, self.pipeline, self.database)
        box = Toolbox(self.pipeline, self.database, carried, self.away(kept, earlier))
        if dropped:                                  # said, never quoted: the line must not reach the LLM next turn either
            kinds = sorted({protected_attribute(line) for line in dropped} - {None})
            box.note(f"Left out of your message: {len(dropped)} line(s) naming a protected attribute ({', '.join(kinds)}). "
                     f"Candidates are never chosen by one.")
        context = ChatContext(self.pipeline, self.database, counting, box, checks.People(self.pipeline), self.max_rounds)
        state = self.graph.invoke({"messages": messages, "rounds": 0, "fallbacks": [], "spans": []}, context=context,
                                  config={"recursion_limit": 4 * self.max_rounds + 8})
        result = state["result"]
        timings = dict(box.timings)
        for name, spent in state.get("spans", []):
            timings[f"step_{name}_ms"] = timings.get(f"step_{name}_ms", 0) + spent
        timings["total_ms"] = round((time.perf_counter() - started) * 1000)
        return replace(result, question=question, query=question, timings=timings, steps=list(box.steps),
                       attempts=len(box.steps), llm_calls=counting.calls,
                       fallbacks=[*box.fallbacks, *state.get("fallbacks", [])])
