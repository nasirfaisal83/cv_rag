"""POST /api/v1/chat: one turn of a conversation with the chat agent (services/chat).

The caller keeps the conversation and sends it back each time: the earlier turns, each with the answer shown and the
ids of the passages behind it. Text that comes back is context for the LLM, never evidence: the passages of the last
answer are rebuilt from the index by their ids.

Never cached: an answer depends on the whole conversation, and the LLM chooses its tools. Not streamed: the answer is
checked as a whole before it is shown (services/chat/checks.py). Only with an OpenAI-compatible LLM: with any other,
503 and a fixed sentence.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from ...models import CountingLLM
from ...timeline import watching
from ..answering import code_of, trace
from ..dependencies import CHAT_CALLS, Holder, get_holder
from ..errors import ChatOff
from ..schemas import Answer, ChatRequest

router = APIRouter(tags=["ask"])


@router.post("/chat", response_model=Answer,
             summary="One turn of a conversation: the LLM uses checked tools; general answers are marked as such.")
def chat(body: ChatRequest, request: Request, response: Response, holder: Holder = Depends(get_holder)):
    watch = None
    try:
        if not holder.chats():
            raise ChatOff()
        ticket = holder.reserve(CHAT_CALLS, True)
        counting = None                             # nothing is spent while the request only waits for a slot
        watch = holder.tracer.timeline()            # None when tracing is off
        try:
            with holder.slot(), watching(watch):
                agent = holder.chat
                counting = CountingLLM(holder.pipeline.llm)     # counts every call, the ones of a turn that failed too
                result = agent.ask(body.question, [t.model_dump() for t in body.turns], llm=counting)
        finally:
            holder.settle(ticket, CHAT_CALLS, counting.calls if counting is not None else 0)
    except Exception as e:
        trace(holder, request, None, "chat", "off", status=code_of(e), watch=watch, session=body.conversation)
        raise
    response.headers["X-Cache"] = "off"
    trace(holder, request, result, "chat", "off", watch=watch, session=body.conversation)
    return result.as_dict()
