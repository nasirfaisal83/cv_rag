"""POST /api/v1/ask-agentic: the agent. The same request and the same answer as /ask, plus the steps it took.

Not streamed: the agent may search twice and judge what it found before it writes, so there is nothing to show
until it has decided. With a failing LLM the agent does not fail: it falls back to the rules and says so in
`fallbacks`, so this endpoint has no 503 for the LLM.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from ..answering import answered
from ..dependencies import AGENT_CALLS, Holder, get_holder
from ..schemas import Answer, AskRequest

router = APIRouter(tags=["ask"])


@router.post("/ask-agentic", response_model=Answer,
             summary="The answer through the agent: it may route, retry once, or fetch whole CVs.")
def ask_agentic(body: AskRequest, request: Request, response: Response, holder: Holder = Depends(get_holder)):
    def run():
        ticket = holder.reserve(AGENT_CALLS, body.generate)
        used = 0                                    # nothing is spent while the request only waits for a slot
        try:
            with holder.slot():
                used = AGENT_CALLS                  # from here the agent may call: if it breaks, nobody knows how often
                result = holder.agent.ask(body.question, body.history, generate=body.generate, previous=body.previous)
                used = result.llm_calls
            return result
        finally:
            holder.settle(ticket, AGENT_CALLS, used)
    return answered(holder, request, response, path="agent", kind="agent", body=body, generate=body.generate, run=run)
