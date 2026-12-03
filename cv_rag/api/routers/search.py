"""POST /api/v1/search: retrieval only. No LLM is called, so it costs nothing and works when the LLM is down."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response

from ..answering import answered
from ..dependencies import Holder, get_holder
from ..schemas import Answer, SearchRequest

router = APIRouter(tags=["ask"])


@router.post("/search", response_model=Answer, summary="The passages for a question, with no answer written.")
def search(body: SearchRequest, request: Request, response: Response, holder: Holder = Depends(get_holder)):
    def run():
        with holder.slot():
            return holder.pipeline.ask(body.question, body.history, generate=False, previous=body.previous)
    return answered(holder, request, response, path="search", kind="pipeline", body=body, generate=False, run=run)
