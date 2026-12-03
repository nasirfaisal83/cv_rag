"""create_app(): the one place where the API is put together.

Everything heavy is built once, here, and handed to every request through the Holder: the pipeline (which takes the
index lock, so this process is THE program that has the index open), the database, and the agent. A test hands in
fakes; `python -m cv_rag api` hands in the real ones, so that a busy index or a missing database is reported in
one clear line before the server starts.

One worker only. A second process could not open the index anyway, and the limits in limits.py count in memory.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from ..pipeline import DATA_DIR, Pipeline
from ..services.database import open_database
from ..settings import Settings, get_settings
from . import errors
from .dependencies import Holder, require_key
from .limits import Envelope
from .routers import agentic_ask, ask, chat, cvs, feedback, health, search

DESCRIPTION = """Questions about candidate CVs, answered only from the CVs, with the passages behind every answer.

Every endpoint under `/api/v1` needs the header `X-API-Key`. Make a key with `python -m cv_rag apikey`.
A request may hold a question, the earlier questions, and the doc ids behind the last answer. Nothing else:
there are no feature flags, so the version filter, the fairness rule and the refusal gate are always on."""


def create_app(pipeline: Pipeline | None = None, agent=None, database=None, settings: Settings | None = None,
               data_dir=DATA_DIR, cache=None, tracer=None) -> FastAPI:
    settings = settings or get_settings()
    built = []                                      # what this function opened itself, to close when the server stops
    if pipeline is None:
        pipeline = Pipeline()
        pipeline.warm_up()                          # the first request should not pay for loading the models
    if database is None:
        database = open_database(pipeline.home, must_exist=True)        # the database of the version the pipeline reads
        built.append(database)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        for thing in built:
            thing.close()

    app = FastAPI(title="CV RAG API", version="1", description=DESCRIPTION, lifespan=lifespan)
    app.state.holder = holder = Holder(pipeline, database, agent, settings, data_dir, cache, tracer)
    app.add_middleware(Envelope)
    errors.install(app)
    app.include_router(health.open_router)
    routers = [health.router, search.router, ask.router, agentic_ask.router, chat.router, cvs.router]
    if holder.tracer.on:                            # feedback is about a trace: without traces there is nothing to mark
        routers.append(feedback.router)
    for router in routers:
        app.include_router(router, prefix="/api/v1", dependencies=[Depends(require_key)])
    return app
