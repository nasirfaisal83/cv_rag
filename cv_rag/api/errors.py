"""Every failure leaves the API as the same small JSON object:

    {"error": {"code": "unauthorized", "message": "A valid X-API-Key header is required.", "request_id": "…"}}

The message is always one of the fixed sentences below. The text of an exception never reaches a client: it can
hold a path, a piece of a CV, or the address of the LLM server. What happened is found on the server by the
request id, which is also sent back in the X-Request-ID header.
"""
from __future__ import annotations

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..models import LLMUnavailable

log = logging.getLogger("cv_rag.api")
REQUEST_ID = "cv_rag.request_id"            # where limits.Envelope puts the id in the request's scope
KEY_ID = "cv_rag.key"                       # and the hash of the key it accepted, for paths that need one
# The only words of a request that an error may repeat: where a problem is. A field name the caller made up is not
# repeated: it is the caller's text, and it can be as long and as strange as the caller likes.
PLACES = {"body", "query", "path", "header", "question", "history", "previous", "generate", "version",
          "candidate_id", "job_id", "trace_id", "score", "comment", "turns", "answer", "cited"}


class ApiError(Exception):
    """A failure with its own status, code and fixed sentence."""
    status, code, message = 500, "internal_error", "Something went wrong on the server."

    def __init__(self, message: str | None = None):
        self.message = message or self.message
        super().__init__(self.message)


class Unauthorized(ApiError):
    status, code, message = 401, "unauthorized", "A valid X-API-Key header is required."


class NotFound(ApiError):
    status, code, message = 404, "not_found", "There is no such document."


class LengthRequired(ApiError):
    status, code, message = 411, "length_required", "The request must say how long its body is (Content-Length)."


class TooLarge(ApiError):
    status, code, message = 413, "too_large", "The request body is larger than 32 KB."


class TooManyRequests(ApiError):
    status, code, message = 429, "rate_limited", "Too many requests with this key. Try again in a minute."


class BudgetSpent(ApiError):
    status, code, message = 429, "llm_budget_spent", ("The API's LLM calls for today are used up. "
                                                      "Search still works: POST /api/v1/search.")


class Busy(ApiError):
    status, code, message = 503, "busy", "The server is busy with other questions. Try again in a moment."


class IndexGone(ApiError):
    status, code, message = 503, "index_unavailable", "The index is missing or is being replaced. Try again in a moment."


class NotRecorded(ApiError):
    status, code, message = 503, "not_recorded", "The feedback could not be written. Try again later."


class LLMDown(ApiError):
    status, code, message = 503, "llm_unavailable", ("The LLM cannot be reached. Search still works: "
                                                     "POST /api/v1/search.")


class ChatOff(ApiError):
    status, code, message = 503, "chat_unavailable", ("The chat needs an OpenAI-compatible LLM (CV_RAG_LLM=openai). "
                                                      "The agent still works: POST /api/v1/ask-agentic.")


def request_id(scope) -> str:
    return scope.get(REQUEST_ID, "")


def problem(scope, status: int, code: str, message: str, **more) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "request_id": request_id(scope), **more}},
                        status_code=status)


def install(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, e: ApiError):
        return problem(request.scope, e.status, e.code, e.message)

    from ..services.opensearch.client import OpenSearchRefused, OpenSearchUnavailable

    @app.exception_handler(OpenSearchUnavailable)
    async def _search_down(request: Request, e: OpenSearchUnavailable):
        if isinstance(e, OpenSearchRefused):        # not an outage: a search we built and OpenSearch refused is our error
            log.error("request %s: OpenSearch refused the search", request_id(request.scope))
            return problem(request.scope, ApiError.status, ApiError.code, ApiError.message)
        log.warning("request %s: OpenSearch is unavailable", request_id(request.scope))
        return problem(request.scope, 503, "search_unavailable", "The search engine cannot be reached. Try again in a moment.")

    @app.exception_handler(LLMUnavailable)
    async def _llm_down(request: Request, e: LLMUnavailable):
        log.warning("request %s: the LLM is unavailable", request_id(request.scope))
        return problem(request.scope, LLMDown.status, LLMDown.code, LLMDown.message)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, e: RequestValidationError):
        # Where and why, never the value that was sent: an echo of the input is of no use to an honest caller.
        fields = [{"where": ".".join(str(part) if isinstance(part, int) or part in PLACES else "(unknown field)"
                                     for part in err.get("loc", ())), "problem": err.get("type", "invalid")}
                  for err in e.errors()]
        return problem(request.scope, 422, "invalid_request", "The request is not valid.", fields=fields)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, e: StarletteHTTPException):
        if e.status_code == TooLarge.status:        # raised by limits.Envelope while a body was being read
            return problem(request.scope, TooLarge.status, TooLarge.code, TooLarge.message)
        try:
            phrase = HTTPStatus(e.status_code).phrase
        except ValueError:
            phrase = "Error"
        return problem(request.scope, e.status_code, f"http_{e.status_code}", phrase + ".")

    @app.exception_handler(Exception)        # a last net: limits.Envelope answers an unexpected error before this is reached
    async def _unexpected(request: Request, e: Exception):
        log.error("request %s failed: %s", request_id(request.scope), type(e).__name__)
        return problem(request.scope, ApiError.status, ApiError.code, ApiError.message)
