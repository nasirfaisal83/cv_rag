"""POST /api/v1/ask and /api/v1/stream: the pipeline's answer, whole, or while it is being written.

The stream is in two parts on purpose.
  start()   runs BEFORE the first byte is sent: the budget, prepare, search. Whatever fails here is an ordinary
            HTTP error (429, 503, …), which a client can read. It holds nothing when it returns: the LLM call the
            answer will make is paid for here, so a stream that is never read cannot leak a reservation.
  stream()  sends the events. Once it has started, the status is 200 and can no longer change, so a failure
            becomes an `error` event with a fixed sentence. It takes a slot only to PRODUCE the next piece and has
            let go of it before that piece is sent: a client that reads slowly, or has left, holds nothing.

Events: `meta` (what was searched and found), then `text` (the WHOLE answer so far, already sanitized: replace what
you show, do not append), then `done` (the full result, the same object as /ask returns).

/search, /ask and /stream give the same result for the same request, so they share one cache entry. A stream that
finds its answer in the cache sends `meta`, one `text` and `done`.
"""
from __future__ import annotations

import logging
from typing import NamedTuple

from fastapi import APIRouter, Depends, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent

from ...models import CountingLLM, LLMUnavailable
from ...pipeline import Prepared, Result, Retrieval
from ...timeline import Timeline, watching
from ..answering import answered, cached, code_of, keep, state_of, trace
from ..dependencies import PIPELINE_CALLS, Holder, get_holder
from ..errors import ApiError, LLMDown
from ..schemas import Answer, AskRequest

log = logging.getLogger("cv_rag.api")
router = APIRouter(tags=["ask"])
META = ("question", "query", "how", "route", "filters", "hits", "refused", "relevance", "scope", "refusal_reason")


@router.post("/ask", response_model=Answer, summary="The answer to a question, with the passages it was written from.")
def ask(body: AskRequest, request: Request, response: Response, holder: Holder = Depends(get_holder)):
    def run():
        with holder.spend(PIPELINE_CALLS, body.generate) as llm, holder.slot():
            return holder.pipeline.ask(body.question, body.history, generate=body.generate, previous=body.previous, llm=llm)
    return answered(holder, request, response, path="ask", kind="pipeline", body=body, generate=body.generate, run=run)


class Started(NamedTuple):
    prepared: Prepared | None
    retrieval: Retrieval | None
    llm: CountingLLM | None
    generate: bool
    ticket: object | None           # the budget ticket of this request (None: no LLM is involved)
    paid: int                       # 1 when the answer's LLM call was paid for in advance
    key: str | None                 # the cache key (None: the cache is off)
    hit: Result | None              # the answer, when it was in the cache: then nothing above was run
    watch: Timeline | None = None   # the question's timeline, carried from start() to stream(): the two run in
                                    # different contexts, so a context variable would not get there (timeline.py)


def start(body: AskRequest, request: Request, response: Response, holder: Holder = Depends(get_holder)) -> Started:
    key, hit = cached(holder, "pipeline", body, body.generate)
    response.headers["X-Cache"] = state_of(key, hit)
    if hit is not None:
        return Started(None, None, None, body.generate, None, 0, key, hit)
    p = holder.pipeline
    try:
        ticket = holder.reserve(PIPELINE_CALLS, body.generate)
    except Exception as e:
        trace(holder, request, None, "stream", state_of(key, None), status=code_of(e))
        raise
    llm, paid = None, 0
    watch = holder.tracer.timeline()                # None when tracing is off
    try:
        if ticket is not None:
            llm = CountingLLM(p.llm)
        with holder.slot(), watching(watch):
            prepared = p.prepare(body.question, body.history, body.previous,
                                 p.rewriter(body.question, body.history, body.previous, body.generate, llm))
            retrieval = p.search(prepared)
        paid = int(bool(llm and p.will_ask_llm(retrieval, body.generate)))
        return Started(prepared, retrieval, llm, body.generate, ticket, paid, key, None, watch)
    except Exception as e:
        trace(holder, request, None, "stream", state_of(key, None), status=code_of(e), watch=watch)
        raise
    finally:                                        # the rewrite, if one was made, and the answer call that is about to be
        holder.settle(ticket, PIPELINE_CALLS, (llm.calls if llm else 0) + paid)


def _error(e: type[ApiError] | ApiError) -> ServerSentEvent:
    return ServerSentEvent(event="error", data={"code": e.code, "message": e.message})


@router.post("/stream", response_class=EventSourceResponse,
             summary="The same answer as /ask, sent while it is being written (server-sent events).")
def stream(request: Request, started: Started = Depends(start), holder: Holder = Depends(get_holder)):
    prepared, retrieval, llm, generate, ticket, paid, key, hit, watch = started
    if hit is not None:                             # given before, and nothing has changed since: no search, no LLM
        whole = hit.as_dict()
        trace(holder, request, hit, "stream", "hit")                    # first: a client that leaves must not take the line with it
        yield ServerSentEvent(event="meta", data={name: whole[name] for name in META})
        if hit.answer is not None:
            yield ServerSentEvent(event="text", data={"answer": hit.answer})
        yield ServerSentEvent(event="done", data=whole)
        return
    p, state = holder.pipeline, state_of(key, None)
    asked = llm.calls if llm else 0                                     # LLM calls made so far (a follow-up rewrite)
    pieces, traced = None, False                    # exactly one line for this stream, whatever becomes of it: also when
    try:                                            # the client is gone before the first event (so `meta` is in here too)
        found = p.answer(prepared, retrieval, generate=False).as_dict()     # no LLM: what was found, in the Result's own words
        yield ServerSentEvent(event="meta", data={key: found[key] for key in META})
        pieces = p.answer_events(prepared, retrieval, generate, llm, stream=True)
        while True:
            with holder.slot(), watching(watch):    # held while the next piece is produced, and released before it is sent;
                piece = next(pieces, None)          # the timeline is active for exactly that long, never across a yield
            if piece is None:
                break
            kind, value = piece
            if kind == "done":                      # the answer is whole: keep it and note it, before the last event is sent
                keep(holder, key, value)
                trace(holder, request, value, "stream", state, watch=watch)
                traced = True
                yield ServerSentEvent(event="done", data=value.as_dict())
                return                              # nothing comes after "done": no slot is asked for again
            yield ServerSentEvent(event=kind, data={"answer": value})
    except LLMUnavailable as e:
        trace(holder, request, None, "stream", state, status=code_of(e), watch=watch)
        traced = True
        yield _error(LLMDown)
    except ApiError as e:                           # no slot came free in time
        if paid and llm.calls == asked:             # the answer call was paid for and never made: give it back
            holder.settle(ticket, paid, 0)
        if pieces is not None:
            pieces.close()                          # first: the LLM's call, if one is open, ends and is on the timeline
        trace(holder, request, None, "stream", state, status=code_of(e), watch=watch)
        traced = True
        yield _error(e)
    except Exception as e:  # noqa: BLE001  (the status was already sent: say it in the stream, with no detail)
        log.error("a stream failed: %s", type(e).__name__)
        if pieces is not None:
            pieces.close()
        trace(holder, request, None, "stream", state, status=code_of(e), watch=watch)
        traced = True
        yield _error(ApiError)
    finally:
        if pieces is not None:
            pieces.close()                          # ends the LLM's own stream, if one is open
        if not traced:                              # the client left before the answer was whole: that is worth a line too
            trace(holder, request, None, "stream", state, status="client_left", watch=watch)
