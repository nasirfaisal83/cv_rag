"""Offline test fixtures: fake models, a temp index, and a guard that fails any test that touches the network.

Three things are decided here, before cv_rag is imported:
  - the developer's .env is not read (it may select a paid hosted LLM and hold its key),
  - every CV_RAG_*, OPENAI_*, LANGSMITH_* and LANGCHAIN_* variable is cleared,
  - outbound connections and name lookups raise, and the attempt is recorded, so the test fails
    even when the code under test catches the error.
"""
import os
import pathlib
import socket
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for _key in [k for k in os.environ if k.startswith(("CV_RAG_", "OPENAI_", "LANGSMITH_", "LANGCHAIN_"))]:
    del os.environ[_key]
os.environ.update(CV_RAG_NO_DOTENV="1", CV_RAG_LLM="none", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  GRADIO_ANALYTICS_ENABLED="False", ANONYMIZED_TELEMETRY="False")

from fakes import FakeEmbedder, FakeReranker  # noqa: E402  (after the environment is clean: it imports cv_rag)

from cv_rag.models import NoLLM  # noqa: E402

# ---------------------------------------------------------------- the network guard
NETWORK_ATTEMPTS: list[str] = []
_real_connect, _real_connect_ex = socket.socket.connect, socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo
THIS_MACHINE = {"127.0.0.1", "::1", "localhost"}
LOCAL = {"allowed": False}          # set for a test marked `integration` only: it may reach the containers on this machine


def _refuse(what: str):
    NETWORK_ATTEMPTS.append(what)
    raise OSError(f"network access is blocked in tests: {what}")


def _local(address) -> bool:
    return LOCAL["allowed"] and isinstance(address, tuple) and address[0] in THIS_MACHINE


def _guarded_connect(sock, address):
    return _real_connect(sock, address) if sock.family == socket.AF_UNIX or _local(address) else _refuse(f"connect {address!r}")


def _guarded_connect_ex(sock, address):
    return _real_connect_ex(sock, address) if sock.family == socket.AF_UNIX or _local(address) else _refuse(f"connect {address!r}")


def _guarded_getaddrinfo(host, *args, **kwargs):
    if LOCAL["allowed"] and str(host) in THIS_MACHINE:
        return _real_getaddrinfo(host, *args, **kwargs)
    return _refuse(f"name lookup {host!r}")


socket.socket.connect, socket.socket.connect_ex = _guarded_connect, _guarded_connect_ex
socket.getaddrinfo = _guarded_getaddrinfo
socket.gethostbyname = lambda host, *a, **k: _refuse(f"name lookup {host!r}")

# psycopg (PostgreSQL) connects from C code that the socket patches above never see: it is guarded where it is called.
try:
    import psycopg

    _real_pg_connect = psycopg.Connection.connect.__func__

    def _guarded_pg_connect(cls, conninfo="", **kwargs):
        params = psycopg.conninfo.conninfo_to_dict(conninfo, **kwargs)
        hosts = [h for h in str(params.get("host") or params.get("hostaddr") or "").split(",") if h]
        if LOCAL["allowed"] and hosts and all(h in THIS_MACHINE for h in hosts):
            return _real_pg_connect(cls, conninfo, **kwargs)
        return _refuse(f"postgresql connect {hosts or 'local socket'}")

    psycopg.Connection.connect = classmethod(_guarded_pg_connect)
    psycopg.connect = psycopg.Connection.connect     # the module's own alias, made at import: what SQLAlchemy calls
except ImportError:
    pass


@pytest.fixture(autouse=True)
def no_network(request):
    """Every test runs under the guard. A test that expects an attempt removes it from the list itself.
    A test marked `integration` may connect to this machine (127.0.0.1, ::1, localhost), and nowhere else."""
    before = len(NETWORK_ATTEMPTS)
    LOCAL["allowed"] = request.node.get_closest_marker("integration") is not None
    yield NETWORK_ATTEMPTS
    LOCAL["allowed"] = False
    attempts = NETWORK_ATTEMPTS[before:]
    assert not attempts, f"this test tried to reach the network: {attempts}"


# ---------------------------------------------------------------- the index and the pipeline
def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="rewrite tests/golden/ask.json from the current code")


@pytest.fixture(scope="session")
def data_dir():
    return ROOT / "data"


@pytest.fixture(scope="session")
def indexed(tmp_path_factory, data_dir):
    """A full index of data/ built with the fake embedder, once per test session."""
    from cv_rag.pipeline import Pipeline
    index_dir = tmp_path_factory.mktemp("index")
    Pipeline.index(data_dir, index_dir, embedder=FakeEmbedder())
    return index_dir


@pytest.fixture
def pipeline(indexed):
    """pipeline(**flags) → a Pipeline over the temp index with fake models. No LLM unless one is passed in."""
    from cv_rag.pipeline import Config, Pipeline

    def make(llm=None, **flags):
        return Pipeline(Config(**flags), index_dir=indexed, embedder=FakeEmbedder(), reranker=FakeReranker(),
                        llm=llm if llm is not None else NoLLM())
    return make


@pytest.fixture
def api(pipeline, indexed, data_dir):
    """api(llm=None, **settings) → (client, holder): the HTTP API over the temp index, with one known key (apitools.KEY).
    `cache=` and `tracer=` hand in a cache or a tracer; every other keyword is a setting."""
    from apitools import HASH
    from fastapi.testclient import TestClient

    from cv_rag.api.main import create_app
    from cv_rag.services.database import open_database
    from cv_rag.settings import Settings
    opened = []

    def make(llm=None, raise_errors=True, cache=None, tracer=None, **settings):
        database = open_database(indexed, must_exist=True)
        opened.append(database)
        app = create_app(pipeline=pipeline(llm=llm), database=database, data_dir=data_dir, cache=cache, tracer=tracer,
                         settings=Settings(api_key_hashes=HASH, **settings))
        return TestClient(app, raise_server_exceptions=raise_errors), app.state.holder
    yield make
    for database in opened:
        database.close()
