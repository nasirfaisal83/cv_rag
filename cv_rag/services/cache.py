"""An answer that was already given, given again without search or LLM call.

The whole danger of a cache is serving an answer that is no longer the right one. So the rule is strict:
two requests share an answer only if EVERYTHING that can change an answer is equal. cache_key() hashes all of it:

    what was asked     the question, the earlier questions, the doc ids behind the last answer, generate or not
    how it is answered pipeline or agent, every field of Config, the agent's two settings
    who writes it      the LLM's name and its address, and every prompt
    from what          the fingerprint of the index and the fingerprint of the database
    by which code      a hash of this package's source files: a change in any rule empties the cache

Not in the key: who asked. Every key of the API sees every CV, so an answer is the same for all of them.

Never stored: an error, an answer for which a rule had to stand in for the LLM (a fallback), or one written while
the LLM could not be reached. Those are the answers of a bad moment, and must not outlive it.

The cache sits in front of Pipeline.ask and AgenticRAG.ask (the API uses it), never inside them: the ablation
ladder and the evaluations always measure the real thing.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import pathlib
import threading
import time
from collections import OrderedDict
from dataclasses import asdict
from functools import lru_cache

from .. import pipeline, query
from ..pipeline import Config, Result

PACKAGE = pathlib.Path(__file__).resolve().parents[1]
log = logging.getLogger("cv_rag.cache")


@lru_cache(maxsize=1)
def code_version() -> str:
    """A hash of every source file of the package, taken once per process."""
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name.startswith(".") or not path.is_file():      # an editor's lock file beside a source file is not source
            continue
        digest.update(str(path.relative_to(PACKAGE)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def prompts_version(kind: str) -> str:
    """A hash of the prompts an answer of this kind can be written with."""
    prompts = [pipeline.SYSTEM_PROMPT, query.REWRITE_SYSTEM]
    if kind == "agent":                         # imported here: the agent's package brings LangGraph with it
        from . import matching
        from .agents import prompts as agent_prompts
        prompts += [agent_prompts.GUARD_SYSTEM, agent_prompts.GRADE_SYSTEM, agent_prompts.REWRITE_SYSTEM,
                    matching.READ_SYSTEM, matching.WRITE_SYSTEM]
    return hashlib.sha256("\0".join(prompts).encode()).hexdigest()[:16]


def cache_key(*, kind: str, cfg: Config, question: str, history, previous, generate: bool, llm_name: str,
              llm_address: str, fingerprint: str, db_fingerprint: str, agent_settings: tuple = ()) -> str:
    """The label an answer is stored under. `kind`: "pipeline" (/search, /ask and /stream give the same result) or "agent"."""
    parts = {"kind": kind, "config": asdict(cfg), "question": question, "history": list(history),
             "previous": list(previous), "generate": bool(generate), "llm": [llm_name, llm_address],
             "prompts": prompts_version(kind), "index": fingerprint, "database": db_fingerprint,
             "agent": list(agent_settings), "code": code_version()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cacheable(result: Result) -> bool:
    """Whether this answer may be given again: not when anything stood in for the LLM. That is a counted fallback
    (the agent's, or the passages shown because the LLM wrote nothing), or a follow-up rewritten by the rules because
    the LLM was unreachable or its rewrite was rejected."""
    return not result.fallbacks and "rules (LLM" not in result.how


class AnswerCache:
    """What every cache offers. A cache that is off is this class itself: it finds nothing and keeps nothing."""
    on = False

    def get(self, key: str) -> dict | None:
        return None

    def set(self, key: str, value: dict) -> None:
        return None

    def state(self) -> str:
        """For the health endpoint: "off", "ok" or "degraded"."""
        return "ok" if self.on else "off"


class MemoryCache(AnswerCache):
    """In this process, for `ttl` seconds, at most `size` answers: the one used longest ago goes first.
    Answers are copied on the way in and on the way out, so nobody can change what is stored."""
    on = True

    def __init__(self, size: int = 256, ttl: float = 3600, clock=time.monotonic):
        self.size, self.ttl, self.clock = max(1, size), ttl, clock
        self.kept: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: str) -> dict | None:
        with self.lock:
            found = self.kept.get(key)
            if found and found[0] > self.clock():
                self.kept.move_to_end(key)
                self.hits += 1
                return copy.deepcopy(found[1])
            self.kept.pop(key, None)                    # too old, or never there
            self.misses += 1
            return None

    def set(self, key: str, value: dict) -> None:
        with self.lock:
            self.kept[key] = (self.clock() + self.ttl, copy.deepcopy(value))
            self.kept.move_to_end(key)
            while len(self.kept) > self.size:
                self.kept.popitem(last=False)


class RedisCache(AnswerCache):
    """In Redis: the cache outlives a restart of the API, and every API that uses the same Redis shares it.

    Redis is an extra, never a dependency. The client waits at most `timeout` seconds and never retries (the library's
    defaults retry with back-off, which would add seconds to every request while Redis is down). After a failure Redis
    is skipped for `pause` seconds: every request in that time is a miss at once, and the question is answered the long
    way. A Redis that answers, but slower than `timeout`, counts as a failure too: otherwise every request would pay
    for it, with no pause ever starting. An answer is kept as JSON for `ttl` seconds. It holds CV text, so the Redis of compose.yml needs a password,
    keeps nothing on disk and listens on this machine only."""
    on = True
    PREFIX = "cv_rag:answer:"

    def __init__(self, url: str, password: str | None = None, ttl: float = 3600, timeout: float = 0.25,
                 pause: float = 30, client=None, clock=time.monotonic):
        if client is None:
            import redis
            from redis.backoff import NoBackoff
            from redis.retry import Retry
            client = redis.Redis.from_url(url, password=password, socket_timeout=timeout, socket_connect_timeout=timeout,
                                          retry=Retry(NoBackoff(), 0), retry_on_timeout=False, health_check_interval=0,
                                          lib_name=None, lib_version=None)       # no extra calls when a connection opens
        self.client, self.ttl, self.pause, self.clock, self.timeout = client, ttl, pause, clock, timeout
        self.hits = self.misses = self.failures = 0
        self.down_until = 0.0
        self.lock = threading.Lock()

    def _usable(self) -> bool:
        return self.clock() >= self.down_until

    def _failed(self, error: Exception) -> None:
        with self.lock:
            self.failures += 1
            first = self.down_until == 0.0 or self.clock() >= self.down_until + self.pause
            self.down_until = self.clock() + self.pause
        if first:                                   # once per outage, not once per request
            log.warning("Redis cannot be used (%s): answering without the cache for %s s", type(error).__name__, self.pause)

    def _slow(self, started: float) -> None:
        if time.perf_counter() - started > self.timeout:
            raise TimeoutError("Redis answered, but too slowly")

    def get(self, key: str) -> dict | None:
        if self._usable():
            try:
                started = time.perf_counter()
                raw = self.client.get(self.PREFIX + key)
                self._slow(started)
                if raw is not None:
                    found = json.loads(raw)
                    with self.lock:
                        self.hits += 1
                    return found
            except Exception as e:  # noqa: BLE001  (redis.RedisError, OSError, a reply that is not JSON: all a miss)
                self._failed(e)
        with self.lock:
            self.misses += 1
        return None

    def set(self, key: str, value: dict) -> None:
        if not self._usable():
            return
        try:
            started = time.perf_counter()
            self.client.set(self.PREFIX + key, json.dumps(value, ensure_ascii=False), ex=max(1, int(self.ttl)))
            self._slow(started)
        except Exception as e:  # noqa: BLE001
            self._failed(e)

    def state(self) -> str:
        """"ok" when Redis answers, "degraded" when it does not (the API then answers without the cache)."""
        if not self._usable():
            return "degraded"
        try:
            self.client.ping()
            return "ok"
        except Exception as e:  # noqa: BLE001
            self._failed(e)
            return "degraded"


def make_cache(settings) -> AnswerCache:
    kind = settings.cache.lower()
    if kind == "memory":
        return MemoryCache(settings.cache_size, settings.cache_ttl)
    if kind == "redis":
        return RedisCache(settings.redis_url, settings.secret("redis_password_file"), settings.cache_ttl)
    return AnswerCache()
