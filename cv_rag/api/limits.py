"""Three limits, so that one caller cannot spend what belongs to everybody.

    RateLimit   requests per key in any 60 seconds
    LLMBudget   LLM calls per day, for the whole API: a hosted LLM costs money per call
    Envelope    around every request: a request id, "do not store", the key, and a body of at most 32 KB

All three live in memory: one process serves the API (only one program may open the index), and a restart
starting the counts again is acceptable for limits whose job is to stop a runaway client, not to bill one.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import date

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException

from .errors import KEY_ID, REQUEST_ID, ApiError, LengthRequired, TooLarge, TooManyRequests, Unauthorized, problem

log = logging.getLogger("cv_rag.api")
MAX_BODY = 32 * 1024


class RateLimit:
    """At most `per_minute` requests for one key in any 60 seconds."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self.seen: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, who: str) -> bool:
        now = self.clock()
        with self.lock:
            times = self.seen[who]
            while times and now - times[0] >= 60:
                times.popleft()
            if len(times) >= self.per_minute:
                return False
            times.append(now)
            return True


class LLMBudget:
    """LLM calls per day. A request RESERVES the most calls its path can make before it starts, so the budget can
    never run out halfway through an answer; when it ends, settle() replaces the reservation by what was used.
    reserve() hands back a ticket: the day the calls were reserved on. A request that starts before midnight and
    ends after it must not take its reservation back from a day that never held it."""

    def __init__(self, per_day: int, today=date.today):
        self.per_day, self.today = per_day, today
        self.day, self.spent = today(), 0
        self.lock = threading.Lock()

    def _new_day(self) -> None:
        if self.today() != self.day:
            self.day, self.spent = self.today(), 0

    def reserve(self, calls: int):
        """The ticket for `calls` reserved calls, or None when today's budget cannot cover them."""
        with self.lock:
            self._new_day()
            if self.spent + calls > self.per_day:
                return None
            self.spent += calls
            return self.day

    def settle(self, ticket, reserved: int, used: int) -> None:
        with self.lock:
            self._new_day()
            if ticket == self.day:
                self.spent = max(0, self.spent + used - reserved)
            else:                                   # reserved yesterday: that count is gone; what was called counts today
                self.spent += used


GONE = ("BrokenResourceError", "ClosedResourceError", "ClientDisconnect", "EndOfStream", "BrokenPipeError",
        "ConnectionResetError")                     # what a server sees when the client has left in the middle of an answer


class Envelope:
    """Plain ASGI, around the whole app, so it also covers errors and streamed answers. In this order:
      - a request id: in the scope for the error handlers, and in the X-Request-ID header of every response;
      - Cache-Control: no-store on every response: an answer may hold CV text, and no proxy or browser should keep it;
      - the key, for every path under /api/: checked HERE, before one byte of the body is read or parsed, so a caller
        without a key learns nothing, not even whether its JSON was well formed. Then that key's rate limit;
      - the size of the body, decided from its declared length BEFORE it is read. A body with no declared length, or
        with a Transfer-Encoding (where the declared length does not bind), is refused. What is read is counted all
        the same, so a parser that disagrees about the length cannot let more through;
      - an error nobody expected becomes the fixed 500 answer HERE, so that it carries the same two headers. Its
        traceback goes to the server's log under the request id, and nowhere else."""

    def __init__(self, app, max_body: int = MAX_BODY, protected: str = "/api/"):
        self.app, self.max_body, self.protected = app, max_body, protected

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        scope[REQUEST_ID] = rid = uuid.uuid4().hex
        started = False

        async def send_marked(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = rid
                headers["Cache-Control"] = "no-store"
            await send(message)

        async def refuse(error):
            return await problem(scope, error.status, error.code, error.message)(scope, receive, send_marked)

        headers = Headers(scope=scope)
        root = scope.get("root_path", "")
        path = scope["path"][len(root):] if root and scope["path"].startswith(root) else scope["path"]
        if path.startswith(self.protected):
            holder = scope["app"].state.holder
            who = holder.who(headers.get("x-api-key"))
            if who is None:
                return await refuse(Unauthorized)
            if not holder.rate.allow(who):
                return await refuse(TooManyRequests)
            scope[KEY_ID] = who                     # dependencies.require_key insists on this: no route is open by accident
        if scope["method"] in ("POST", "PUT", "PATCH"):
            declared = headers.get("content-length")
            if declared is None or not declared.isdigit() or "transfer-encoding" in headers:
                return await refuse(LengthRequired)
            if int(declared) > self.max_body:
                return await refuse(TooLarge)
        received = 0

        async def receive_counted():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body:
                    raise HTTPException(status_code=TooLarge.status)
            return message

        try:
            await self.app(scope, receive_counted, send_marked)
        except Exception as e:  # noqa: BLE001
            if started:                             # the status is already on its way: nothing better can be sent
                if type(e).__name__ in GONE:
                    return log.info("request %s: the client left before the answer was finished", rid)
                log.exception("request %s failed after its answer had started", rid)
                raise
            log.exception("request %s failed", rid)
            await refuse(ApiError)
