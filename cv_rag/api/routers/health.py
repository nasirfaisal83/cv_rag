"""Two health checks. The open one says only that the server is up: it is what a load balancer or a container asks,
and it tells a stranger nothing. The detailed one needs a key."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from ..dependencies import Holder, get_holder

open_router = APIRouter(tags=["health"])
router = APIRouter(tags=["health"])


@open_router.get("/health", summary="Is the server up? No key needed, and no detail given.")
def alive() -> dict:
    return {"status": "ok"}


def database_state(holder: Holder) -> str:
    try:
        holder.database.count()
        return "ok"
    except Exception:  # noqa: BLE001  (PostgreSQL down: "degraded", never the error's text)
        return "degraded"


def search_state(holder: Holder) -> str:
    """"ok" for the local engine (it is in this process); for OpenSearch, whether it answers."""
    if holder.pipeline.cfg.backend != "opensearch":
        return "ok"
    try:
        from ...services.opensearch.client import client
        client().count(index=holder.pipeline.retriever.store.name)
        return "ok"
    except Exception:  # noqa: BLE001  (down: "degraded", never the error's text)
        return "degraded"


@router.get("/health", summary="What this server answers from, and the state of each backend.")
def health(holder: Holder = Depends(get_holder)) -> dict:
    p = holder.pipeline
    database = database_state(holder)
    backends = {"cache": holder.cache.state(), "database": database, "trace": holder.tracer.state(),
                "database_kind": holder.database.engine.dialect.name, "search": search_state(holder), "search_kind": p.cfg.backend}
    return {"status": "ok" if "degraded" not in backends.values() else "degraded", "backends": backends,
            "config": p.cfg.name, "version": p.version, "chunks": len(p.chunks), "graph_nodes": p.graph.number_of_nodes(),
            "documents": holder.database.count() if database == "ok" else None, "llm": holder.llm_name(), "fingerprint": p.fingerprint,
            "llm_calls_today": holder.budget.spent, "llm_calls_per_day": holder.budget.per_day,
            "cache": {"MemoryCache": "memory", "RedisCache": "redis"}.get(type(holder.cache).__name__, "off" if not holder.cache.on else "other"),
            "cache_hits": getattr(holder.cache, "hits", 0),
            "cache_misses": getattr(holder.cache, "misses", 0), "trace": "on" if holder.tracer.on else "off"}
