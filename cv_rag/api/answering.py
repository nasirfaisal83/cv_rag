"""The one way an answer leaves the API: through the cache, and into the trace.

Every answer endpoint (search, ask, stream, the agent) uses these few functions, so the rules are the same for all:

    cached()    an answer that was given before, if everything that could change it is still the same
    keep()      store a fresh answer, unless it is the answer of a bad moment (services/cache.cacheable)
    trace()     one line for this question, whatever happened to it (and its timeline, for Langfuse)
    answered()  the three together, for the endpoints that return a whole answer

A hit runs nothing: no slot is taken, no LLM budget is reserved, nothing is searched. The cache is an extra: when it
fails, the question is answered the long way, and the failure is logged, not shown.
"""
from __future__ import annotations

import logging
import time

from fastapi import Request, Response

from ..models import LLMUnavailable
from ..pipeline import Result
from ..services.cache import cacheable
from ..timeline import Timeline, watching
from .dependencies import Holder
from .errors import KEY_ID, ApiError, LLMDown, request_id

log = logging.getLogger("cv_rag.api")


def cached(holder: Holder, kind: str, body, generate: bool) -> tuple[str | None, Result | None]:
    """(the key, the stored answer or None). The key is None when the cache is off."""
    if not holder.cache.on:
        return None, None
    started, key = time.perf_counter(), None
    try:
        key = holder.key_for(kind, body, generate)
        found = holder.cache.get(key)
    except Exception as e:  # noqa: BLE001  (a cache that is down, or a key that cannot be made, is a miss, never an error)
        log.warning("the cache could not be read (%s): answering without it", type(e).__name__)
        return key, None
    if found is None:
        return key, None
    spent = round((time.perf_counter() - started) * 1000)
    try:
        return key, Result(**{**found, "timings": {"cache_ms": spent, "total_ms": spent}})  # the time of THIS request
    except TypeError:                               # not one of our answers (another program's key, an older shape): a miss
        log.warning("a cached value is not an answer: answering without it")
        return key, None


def keep(holder: Holder, key: str | None, result: Result) -> None:
    if key is None or not cacheable(result):
        return
    try:
        holder.cache.set(key, result.as_dict())
    except Exception as e:  # noqa: BLE001
        log.warning("the cache could not be written (%s)", type(e).__name__)


def state_of(key: str | None, hit: Result | None) -> str:
    return "off" if key is None else "hit" if hit is not None else "miss"


def code_of(error: Exception) -> str:
    """The fixed word a trace uses for what went wrong. Never the text of the exception."""
    if isinstance(error, ApiError):
        return error.code
    from ..services.opensearch.client import OpenSearchRefused, OpenSearchUnavailable
    if isinstance(error, OpenSearchRefused):
        return "search_refused"
    if isinstance(error, OpenSearchUnavailable):
        return "search_unavailable"
    return LLMDown.code if isinstance(error, LLMUnavailable) else ApiError.code


def trace(holder: Holder, request: Request, result: Result | None, path: str, cache: str, status: str = "ok",
          watch: Timeline | None = None, session: str | None = None) -> None:
    """`watch`: the timeline the question ran under (holder.tracer.timeline()), handed over here and sealed by the
    tracer: never read from the context, because a stream ends in another one. `session`: the conversation's id."""
    holder.tracer.trace(result, trace_id=request_id(request.scope), source="api", path=path,
                        key=request.scope.get(KEY_ID), cache=cache, fingerprint=holder.pipeline.fingerprint, status=status,
                        index_version=holder.pipeline.version, timeline=watch, session=session)


def answered(holder: Holder, request: Request, response: Response, *, path: str, kind: str, body, generate: bool,
             run) -> dict:
    """One whole answer. `run()` does the real work and returns a Result; it is not called on a hit."""
    key, result = cached(holder, kind, body, generate)
    state = state_of(key, result)
    watch = None
    if result is None:
        watch = holder.tracer.timeline()            # None when tracing is off: then nothing is timed
        try:
            with watching(watch):                   # set and reset inside this one call (timeline.py, rule 1)
                result = run()
        except Exception as e:
            trace(holder, request, None, path, state, status=code_of(e), watch=watch)
            raise
        keep(holder, key, result)
    response.headers["X-Cache"] = state
    trace(holder, request, result, path, state, watch=watch)
    return result.as_dict()
