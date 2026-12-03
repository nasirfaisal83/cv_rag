"""What one request needs before it may touch the pipeline.

    Holder          the pipeline, the agent and the database of this server, with its limits. A request takes a COPY
                    of it once (get_holder) and works with that from start to end. So when `ingest` has published a
                    new version of the index, the holder can move to it between two requests (refresh), and a
                    request that is running never sees half of the old index and half of the new.
    Holder.who      which stored key a request's key is, or None
    require_key     says, for the routes, that limits.Envelope has accepted a key for this request
    Holder.slot     at most two pipeline calls at a time (the models are CPU-bound)
    Holder.reserve  a share of today's LLM budget, settled to what was used
    Holder.key_for  the cache key of one request: everything that can change its answer

The key itself is never stored: only its SHA-256 is in the settings. A request's key is hashed and compared with
EVERY stored hash in constant time, so the time an answer takes says nothing about a key.

A slot is never held while something is SENT to a client. A client can read slowly, or leave without a word, and
the server only notices much later. Whoever holds a slot holds it for a piece of work that ends by itself.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import hmac
import pathlib
import threading
from contextlib import contextmanager

from fastapi import Request, Security
from fastapi.security import APIKeyHeader

import time

from ..index import IndexInUse, current_dir, current_version, prune, stale
from ..models import CountingLLM
from ..pipeline import DATA_DIR, Pipeline
from ..services.cache import cache_key, make_cache
from ..services.database import open_database
from ..services.tracing import make_tracer
from ..settings import Settings, get_settings
from .errors import KEY_ID, BudgetSpent, Busy, IndexGone, Unauthorized
from .limits import LLMBudget, RateLimit

AT_ONCE = 2             # pipeline calls that run at the same time
QUEUE = 8               # requests that may WAIT for one of those slots; a ninth is turned away at once
WAIT_SECONDS = 30       # how long a waiting request waits
PIPELINE_CALLS = 2      # the most LLM calls one pipeline question makes: a follow-up rewrite, and the answer
AGENT_CALLS = 6         # the agent: a follow-up rewrite, the route, a grade per search (two searches), a retry rewrite, the answer
CHAT_CALLS = 9          # the chat: 8 rounds and one more for an answer whose citations were refused. The agent itself
#                         never makes more (services/chat/agent.MAX_CALLS, enforced by models.Capped; a test keeps them equal)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False,
                              description="A key made with: python -m cv_rag apikey")


class Holder:
    def __init__(self, pipeline, database, agent=None, settings: Settings | None = None, data_dir=DATA_DIR,
                 cache=None, tracer=None, chat=None):
        self.pipeline, self.database, self._agent, self._chat = pipeline, database, agent, chat
        self.settings = settings or get_settings()
        self.cache = cache if cache is not None else make_cache(self.settings)
        self.tracer = tracer if tracer is not None else make_tracer(self.settings)
        self.db_fingerprint = database.fingerprint()        # the database cannot change while this server holds the index
        self.data_dir = pathlib.Path(data_dir)
        self.hashes = self.settings.key_hashes()            # a malformed entry stops the start, here
        self.rate = RateLimit(self.settings.api_rate_per_minute)
        self.budget = LLMBudget(self.settings.api_llm_calls_per_day)
        self.slots = threading.BoundedSemaphore(AT_ONCE)
        # Waiting happens in a worker thread, and the server has about 40 of them for everything, the open /health
        # included. An unlimited queue of waiters would use them all and stall every other request.
        self.waiting = threading.BoundedSemaphore(QUEUE)
        self.wait_seconds = WAIT_SECONDS
        self._building = threading.Lock()
        self._shared = self                                 # a request's copy points back at the one holder of the server
        self._next_prune = 0.0                              # a clean-up that found something held: when to try again
        self._failed_for, self._next_look = None, 0.0       # a version whose database was out of reach, and when to try again

    @property
    def agent(self):
        """The agent over this pipeline. Built on first use when none was handed in: LangGraph takes seconds to import.
        It is kept on the server's holder, so every request on the same version shares it."""
        shared = self._shared
        with shared._building:
            if self._agent is None:
                if shared.pipeline is not self.pipeline or shared._agent is None:
                    from ..services.agents import AgenticRAG
                    built = AgenticRAG(self.pipeline, self.database)
                    if shared.pipeline is self.pipeline:
                        shared._agent = built
                    self._agent = built
                else:
                    self._agent = shared._agent
            return self._agent

    @property
    def chat(self):
        """The chat agent over this pipeline, built on first use and shared like the agent. Dropped by refresh(), so
        an old version of the index is not held by it."""
        shared = self._shared
        with shared._building:
            if self._chat is None:
                if shared.pipeline is not self.pipeline or shared._chat is None:
                    from ..services.chat import ChatAgent
                    built = ChatAgent(self.pipeline, self.database)
                    if shared.pipeline is self.pipeline:
                        shared._chat = built
                    self._chat = built
                else:
                    self._chat = shared._chat
            return self._chat

    def chats(self) -> bool:
        """Whether this server's LLM can hold the chat: only an OpenAI-compatible one calls tools."""
        return self.llm_name().startswith("openai:")

    def refresh(self) -> None:
        """Move to the version of the index that CURRENT names, when it is no longer the one in use. The models are
        kept, so it takes about a second. Requests that are running keep their copy, and so keep the old version
        until they end; then nobody holds it, and it is deleted (index.prune): by this server at once when it can,
        else by whoever looks next."""
        root = self.pipeline.index_dir
        number = current_version(root)
        if number == self.pipeline.version:
            if stale(root) and time.monotonic() >= self._next_prune:     # an old version is still on the disk: held by a
                self._next_prune = time.monotonic() + 10                  # request that was running, or by another program.
                prune(root)                                               # Try again in a while, not on every request.
            return
        if number is not None and number == self._failed_for and time.monotonic() < self._next_look:
            return                                          # its database was out of reach a moment ago: not on every request
        with self._building:
            if current_version(root) == self.pipeline.version:      # another request did it while this one waited
                return
            old = self.pipeline
            try:
                home = current_dir(root)
            except FileNotFoundError as e:                  # CURRENT names nothing usable: say so, do not answer from elsewhere
                raise IndexGone() from e
            try:                                            # the database first: it is the part that can be out of reach
                database = open_database(home, must_exist=True)
                fresh = Pipeline(old.cfg, index_dir=root, embedder=old.embedder, reranker=old._reranker, llm=old._llm)
                if fresh.home != home:                      # yet another version was published meanwhile: next time
                    database.close()
                    return
            except Exception as e:  # noqa: BLE001
                # Another program opened the new version first (IndexInUse: cheap, looked at again next request), or its
                # database cannot be reached (looked at again in 5 s). This server still holds a complete version: keep
                # answering from it.
                if not isinstance(e, IndexInUse):
                    self._failed_for, self._next_look = number, time.monotonic() + 5
                import logging
                logging.getLogger("cv_rag.api").warning("staying on index version %s: version %s cannot be opened (%s)",
                                                        old.version, number, type(e).__name__)
                return
            had_agent = self._agent is not None
            self.pipeline, self.database, self._agent, self.db_fingerprint = fresh, database, None, database.fingerprint()
            self._chat = None                               # built again on its next use, over the new version
            if had_agent:
                from ..services.agents import AgenticRAG
                self._agent = AgenticRAG(fresh, database)
            del old
        gc.collect()                                        # let go of the old version now if nothing else holds it …
        prune(root)                                         # … so that the text of a removed CV is gone from the disk

    def who(self, key: str | None) -> str | None:
        """The hash of this key when it is one of the stored ones, else None."""
        if not key:
            return None
        digest = hashlib.sha256(key.encode()).hexdigest()
        known = False
        for stored in self.hashes:                          # no early exit: every comparison is made, each in constant time
            known |= hmac.compare_digest(digest, stored)
        return digest if known else None

    def llm_name(self) -> str:
        """The name of the LLM, WITHOUT building it: a server that only searches never loads one."""
        if self.pipeline._llm is not None:
            return self.pipeline._llm.name
        s = self.settings
        return {"openai": f"openai:{s.openai_model}", "none": "none"}.get(s.llm.lower(), f"hf:{s.hf_model}")

    def calls_llm(self, generate: bool) -> bool:
        return bool(generate and self.llm_name() != "none")

    def llm_address(self) -> str:
        """Where the LLM is asked, also WITHOUT building it: two servers can offer a model of the same name."""
        if self.pipeline._llm is not None:
            return getattr(self.pipeline._llm, "base", "")
        return self.settings.openai_base_url.rstrip("/") if self.settings.llm.lower() == "openai" else ""

    def key_for(self, kind: str, body, generate: bool) -> str:
        """The cache key of this request. `kind` is \"pipeline\" or \"agent\"."""
        settings = (self.agent.max_retrieval_attempts, self.agent.guardrail_threshold) if kind == "agent" else ()
        return cache_key(kind=kind, cfg=self.pipeline.cfg, question=body.question, history=body.history,
                         previous=body.previous, generate=generate, llm_name=self.llm_name(), llm_address=self.llm_address(),
                         fingerprint=self.pipeline.fingerprint, db_fingerprint=self.db_fingerprint, agent_settings=settings)

    @contextmanager
    def slot(self):
        """One of the two slots, for the length of the block. Free now: taken at once. Busy: this request joins a
        short queue and waits; when the queue is full, or the wait is over, it gets 503."""
        if not self.slots.acquire(blocking=False):
            if not self.waiting.acquire(blocking=False):
                raise Busy()
            try:
                got = self.slots.acquire(timeout=self.wait_seconds)
            finally:
                self.waiting.release()
            if not got:
                raise Busy()
        try:
            yield
        finally:
            self.slots.release()

    def reserve(self, most: int, generate: bool):
        """A ticket for `most` LLM calls from today's budget, or None when this request will call no LLM.
        429 when the budget cannot cover them: decided before anything starts."""
        if not self.calls_llm(generate):
            return None
        ticket = self.budget.reserve(most)
        if ticket is None:
            raise BudgetSpent()
        return ticket

    def settle(self, ticket, reserved: int, used: int) -> None:
        """Replace a reservation by what was really used. With no ticket there was nothing reserved."""
        if ticket is not None:
            self.budget.settle(ticket, reserved, used)

    @contextmanager
    def spend(self, most: int, generate: bool):
        """The LLM for one pipeline request, counted, or None when no LLM will be called. What was not used goes back
        at the end, also when the request failed. The LLM is built here, at the first request that asks for an answer."""
        ticket = self.reserve(most, generate)
        llm = None
        try:
            if ticket is not None:
                llm = CountingLLM(self.pipeline.llm)
            yield llm
        finally:
            self.settle(ticket, most, llm.calls if llm else 0)


def get_holder(request: Request) -> Holder:
    """What this request works with, from start to end: the server's holder as it is now, on the newest index."""
    holder = request.app.state.holder
    holder.refresh()
    mine = copy.copy(holder)                                # the same limits, cache and tracer; its own pipeline and database
    mine._shared = holder
    return mine


def require_key(request: Request, key: str | None = Security(api_key_header)) -> str:
    """The key was checked by limits.Envelope before the body was read. This is the routes' side of it: a route under
    /api/v1 answers only when that check has happened, so a path the envelope did not recognise is closed, not open.
    (`key` is declared so that the /docs page knows about the X-API-Key header.)"""
    who = request.scope.get(KEY_ID)
    if not who:
        raise Unauthorized()
    return who
