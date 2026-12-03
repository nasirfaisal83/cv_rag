"""POST /api/v1/feedback: was that answer good? One line in traces/feedback.jsonl.

It exists only while tracing is on: feedback names a trace by its id, which every answer carries in its
X-Request-ID header. Only the key that asked the question may mark it, so one caller cannot rate another's
questions. The comment is the one free text the traces hold by default, and it is the caller's own.
"""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import Field, StringConstraints

from ..dependencies import Holder, get_holder
from ..errors import KEY_ID, NotFound, NotRecorded, TooManyRequests
from ..schemas import Strict

router = APIRouter(tags=["feedback"])


class Feedback(Strict):
    trace_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")] = Field(description="The X-Request-ID of the answer.")
    score: Literal[-1, 0, 1] = Field(description="-1 wrong, 0 not sure, 1 right.")
    comment: str = Field("", max_length=500)


@router.post("/feedback", summary="Mark an answer as right or wrong.")
def feedback(body: Feedback, request: Request, holder: Holder = Depends(get_holder)) -> dict:
    who = request.scope.get(KEY_ID)
    if holder.tracer.owner(body.trace_id) != who:       # unknown, or asked with another key: the same answer for both
        raise NotFound("There is no such answer for this key.")
    if not holder.tracer.may_mark(body.trace_id):        # a mark or two per answer; not a place to store text
        raise TooManyRequests("This answer has been marked often enough.")
    if not holder.tracer.feedback(body.trace_id, who, body.score, body.comment):
        raise NotRecorded()                             # never "recorded" for something that was not written
    return {"status": "recorded"}
