"""Against the real containers of compose.yml: Redis and PostgreSQL on this machine.

    make secrets && make up-cache up-db && make integration

Every test here is marked `integration`: it is left out of the plain `pytest`, and it is the only kind of test that
may connect, and only to this machine (conftest.py). A test whose service is not running is skipped, not failed.
"""
import gc
import re
import shutil
import socket
import time

import pytest
from apitools import AUTH, FACT
from fakes import FakeEmbedder, FakeReranker

from cv_rag.models import NoLLM
from cv_rag.pipeline import ROOT, Config, Pipeline
from cv_rag.services.cache import RedisCache
from cv_rag.services.database import Database, open_database, outside_url
from cv_rag.services.ingestion import ingest
from cv_rag.settings import get_settings

pytestmark = pytest.mark.integration
SECRETS = ROOT / "secrets"
PG_URL = "postgresql+psycopg://cv_rag@127.0.0.1:5433/cv_rag"


def listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


redis_up = pytest.mark.skipif(not (SECRETS / "redis_password").exists(), reason="no secrets: make secrets")
postgres_up = pytest.mark.skipif(not (SECRETS / "postgres_password").exists(), reason="no secrets: make secrets")


@pytest.fixture
def redis_password():
    if not listening(6379):
        pytest.skip("Redis is not running: make up-cache")
    return (SECRETS / "redis_password").read_text().strip()


@pytest.fixture
def postgres(monkeypatch):
    if not listening(5433):
        pytest.skip("PostgreSQL is not running: make up-db")
    monkeypatch.setenv("CV_RAG_DATABASE_URL", PG_URL)
    monkeypatch.setenv("CV_RAG_DATABASE_PASSWORD_FILE", str(SECRETS / "postgres_password"))
    get_settings.cache_clear()
    made = []
    yield made                                       # the index folders a test made: their rows are deleted afterwards
    gc.collect()
    from sqlalchemy.engine import make_url

    from cv_rag.index import index_id
    url = make_url(PG_URL).set(password=(SECRETS / "postgres_password").read_text().strip())     # whatever the test did to the settings
    for folder in made:
        database = Database(url, (index_id(folder), 0))
        database.drop_versions(set())
        database.close()
    get_settings.cache_clear()


# ---------------------------------------------------------------- Redis
@redis_up
def test_redis_needs_its_password(redis_password):
    import redis
    for password in (None, "wrong"):
        with pytest.raises(redis.AuthenticationError):
            redis.Redis(host="127.0.0.1", port=6379, password=password, socket_timeout=1).get("anything")
    client = redis.Redis(host="127.0.0.1", port=6379, password=redis_password, socket_timeout=1)
    assert client.ping() is True
    with pytest.raises(redis.ResponseError):        # the commands that could empty it or change it from outside are gone
        client.config_get("*")


@redis_up
def test_the_redis_cache_keeps_an_answer_for_an_hour(redis_password):
    cache = RedisCache("redis://127.0.0.1:6379/0", redis_password, ttl=3600)
    key = f"integration-test-{time.time_ns()}"
    cache.set(key, {"answer": "from Redis", "hits": [{"doc_id": "cand-004"}]})
    assert cache.get(key) == {"answer": "from Redis", "hits": [{"doc_id": "cand-004"}]} and cache.state() == "ok"
    assert 3590 < cache.client.ttl(RedisCache.PREFIX + key) <= 3600
    cache.client.delete(RedisCache.PREFIX + key)


def test_a_redis_that_is_not_there_costs_a_quarter_second_once():
    cache = RedisCache("redis://127.0.0.1:6390/0", "nobody")        # a port where nothing listens
    started = time.perf_counter()
    assert cache.get("k") is None
    first = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(100):
        assert cache.get("k") is None
    assert first < 0.5 and time.perf_counter() - started < 0.05 and cache.state() == "degraded"


@redis_up
def test_the_api_with_redis_answers_again_from_it_after_a_restart(api, redis_password):
    def server():
        return api(cache=RedisCache("redis://127.0.0.1:6379/0", redis_password))
    question = {"question": f"Who knows Kubernetes? ({time.time_ns()})"}      # a question no earlier run has stored
    client, _ = server()
    assert client.post("/api/v1/ask", json=question, headers=AUTH).headers["x-cache"] == "miss"
    again, holder = server()                         # a new server: its memory is empty, Redis is not
    reply = again.post("/api/v1/ask", json=question, headers=AUTH)
    assert reply.headers["x-cache"] == "hit" and holder.cache.hits == 1
    assert again.get("/api/v1/health", headers=AUTH).json()["backends"]["cache"] == "ok"


# ---------------------------------------------------------------- PostgreSQL
@postgres_up
def test_postgresql_holds_what_sqlite_holds(postgres, tmp_path, data_dir, monkeypatch):
    in_postgres = tmp_path / "pg-index"
    postgres.append(in_postgres)
    ingest(data_dir, in_postgres, FakeEmbedder())
    pg = open_database(in_postgres, must_exist=True)
    assert pg.engine.dialect.name == "postgresql"
    monkeypatch.delenv("CV_RAG_DATABASE_URL")
    get_settings.cache_clear()
    in_sqlite = tmp_path / "sqlite-index"
    ingest(data_dir, in_sqlite, FakeEmbedder())
    lite = open_database(in_sqlite, must_exist=True)
    assert lite.engine.dialect.name == "sqlite" and pg.count() == lite.count() == 25
    for doc_id in [d.doc_id for c in lite.list_candidates() for d in lite.list_versions(c.candidate_id)] + ["job-ml-01", "job-be-02", "job-da-03"]:
        a, b = pg.get_document(doc_id).as_dict(), lite.get_document(doc_id).as_dict()
        assert {k: v for k, v in a.items() if k != "stored_at"} == {k: v for k, v in b.items() if k != "stored_at"}, doc_id
    assert pg.fingerprint() == lite.fingerprint()
    assert [m.candidate_ids for m in pg.find_candidates("Show me Lina Haddad's CV")] == [("CAND-004",)]
    pg.close()
    lite.close()


@postgres_up
def test_a_removed_cv_leaves_postgresql_too(postgres, tmp_path, data_dir):
    data, index = tmp_path / "data", tmp_path / "index"
    shutil.copytree(data_dir, data)
    postgres.append(index)
    ingest(data, index, FakeEmbedder())
    held = Pipeline(Config(), index_dir=index, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=NoLLM())
    (data / "candidates" / "cand-020.md").unlink()
    ingest(data, index, FakeEmbedder())
    mine = open_database(held.home, must_exist=True)
    assert mine.get_cv("CAND-020") is not None       # the version a reader holds keeps its rows
    assert open_database(index, must_exist=True).get_cv("CAND-020") is None
    assert mine.stored_versions() == [1, 2]
    mine.close()
    del held, mine
    gc.collect()
    ingest(data, index, FakeEmbedder())              # the clean-up: version 1 and its rows go
    left = open_database(index, must_exist=True)
    assert left.stored_versions() == [2] and left.count() == 24
    from sqlalchemy import text
    with left.engine.connect() as connection:
        found = connection.execute(text("SELECT count(*) FROM documents WHERE name = 'Lior Peretz' AND index_id = :i"),
                                   {"i": left.scope[0]}).scalar()
    assert found == 0
    left.close()


@postgres_up
def test_the_api_reads_its_cvs_from_postgresql(postgres, tmp_path, data_dir):
    from fastapi.testclient import TestClient

    from apitools import HASH
    from cv_rag.api.main import create_app
    from cv_rag.settings import Settings
    index = tmp_path / "index"
    postgres.append(index)
    ingest(data_dir, index, FakeEmbedder())
    p = Pipeline(Config(), index_dir=index, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=NoLLM())
    client = TestClient(create_app(pipeline=p, database=open_database(p.home, must_exist=True), data_dir=data_dir,
                                   settings=Settings(api_key_hashes=HASH)))
    health = client.get("/api/v1/health", headers=AUTH).json()
    assert health["backends"]["database_kind"] == "postgresql" and health["documents"] == 25
    assert client.get("/api/v1/cvs/CAND-004", headers=AUTH).json()["name"] == "Lina Haddad"
    assert client.post("/api/v1/ask-agentic", json={"question": "Show me Lina Haddad's CV"}, headers=AUTH).json()["route"] == "cv"
    assert client.post("/api/v1/search", json=FACT, headers=AUTH).status_code == 200


# ---------------------------------------------------------------- OpenSearch
OS_URL = "https://127.0.0.1:9200"
search_up = pytest.mark.skipif(not (SECRETS / "opensearch" / "cv_rag_password").exists(), reason="no secrets: make secrets")


@pytest.fixture
def opensearch(monkeypatch, tmp_path, data_dir):
    """A temp index of data/ built with OpenSearch filled too; its OpenSearch indexes are deleted afterwards."""
    if not listening(9200):
        pytest.skip("OpenSearch is not running: make up-search")
    monkeypatch.setenv("CV_RAG_OPENSEARCH_URL", OS_URL)
    monkeypatch.setenv("CV_RAG_OPENSEARCH_PASSWORD_FILE", str(SECRETS / "opensearch" / "cv_rag_password"))
    monkeypatch.setenv("CV_RAG_OPENSEARCH_CA_FILE", str(SECRETS / "opensearch" / "root-ca.pem"))
    get_settings.cache_clear()
    from cv_rag.services.opensearch import client as module
    module._CLIENTS.clear()
    data, index = tmp_path / "data", tmp_path / "index"
    shutil.copytree(data_dir, data)
    ingest(data, index, FakeEmbedder())
    yield data, index
    gc.collect()
    from cv_rag.index import index_id
    module.forget(index_id(index))
    module._CLIENTS.clear()
    get_settings.cache_clear()


def on(index, backend, chunking="sections"):
    return Pipeline(Config(backend=backend, chunking=chunking), index_dir=index, embedder=FakeEmbedder(),
                    reranker=FakeReranker(), llm=NoLLM())


@search_up
def test_opensearch_cuts_every_chunk_into_the_same_words_as_tokenize(opensearch):
    from cv_rag.index import index_id, tokenize
    from cv_rag.services.opensearch.client import client
    from cv_rag.services.opensearch.index_config import index_name
    _, index = opensearch
    for chunking in ("sections", "naive"):
        p = on(index, "local", chunking)
        name = index_name(index_id(index), p.version, chunking)
        for chunk in p.chunks:
            words = [t["token"] for t in client().indices.analyze(index=name, body={"analyzer": "cv_text", "text": chunk["context"]})["tokens"]]
            assert words == tokenize(chunk["context"]), chunk["id"]


@search_up
def test_both_engines_hold_the_same_passages_and_find_the_same_ones(opensearch):
    import numpy as np

    from cv_rag.evaluate import load_questions
    from cv_rag.filters import Filters
    from cv_rag.index import current_dir, index_id
    from cv_rag.services.opensearch.client import client
    from cv_rag.services.opensearch.index_config import index_name
    _, index = opensearch
    local, remote = on(index, "local"), on(index, "opensearch")
    name = index_name(index_id(index), local.version, "sections")
    stored = client().mget(index=name, body={"ids": [c["id"] for c in local.chunks]})["docs"]
    assert all(d["found"] for d in stored) and len(stored) == len(local.chunks) == 119
    assert {d["_id"]: d["_source"]["meta"] for d in stored} == {c["id"]: c["meta"] for c in local.chunks}
    vectors = np.load(current_dir(index) / "sections" / "vectors.npz")["vectors"]
    ids = [c["id"] for c in local.chunks]
    for item in load_questions()["questions"]:
        q = item["question"]
        exact = [ids[i] for i in np.argsort(-(vectors @ FakeEmbedder().encode([q])[0]), kind="stable")[:20]]
        assert [h["id"] for h in remote.store.find(q, 20)] == exact, item["id"]          # the meaning search: exact
        for flt in (None, Filters()):
            # The keyword search: the same ranking, up to Lucene's rounding of a passage's length (one byte per length),
            # which can swap two passages whose scores here are within 2% (measured: 3.744 and 3.716, 31 and 58 words).
            ours = {h["id"]: h["score"] for h in local.retriever.bm25.find(q, 40, flt)}
            theirs = [h["id"] for h in remote.retriever.bm25.find(q, 5, flt)]
            fifth = sorted(ours.values(), reverse=True)[min(4, len(ours) - 1)] if ours else 0
            assert all(ours.get(i, 0) >= 0.98 * fifth for i in theirs), item["id"]           # nothing from further down
            assert all(ours[a] >= 0.98 * ours[b] for a, b in zip(theirs, theirs[1:])), item["id"]   # in order, but for near-ties


@search_up
def test_a_filtered_search_in_opensearch_never_returns_an_outdated_cv(opensearch):
    from cv_rag.filters import Filters
    _, index = opensearch
    remote = on(index, "opensearch")
    question = "Tamar Klein Node.js Express backend 2023"
    unfiltered = {h["doc_id"] for h in remote.store.find(question, 20)}
    assert "cand-009-2023" in unfiltered                                    # it is there to be found …
    for engine in (remote.store, remote.retriever.bm25):
        assert "cand-009-2023" not in {h["doc_id"] for h in engine.find(question, 20, Filters())}     # … and the filter keeps it out
    haifa = remote.store.find("engineer", 20, Filters(city="Haifa", min_years=5))
    assert haifa and all(h["meta"]["location"] == "Haifa" and h["meta"]["years"] >= 5 for h in haifa)


@search_up
def test_opensearch_lets_in_only_cv_rag_on_its_own_indexes(opensearch):
    from opensearchpy import OpenSearch

    from cv_rag.services.opensearch.client import client
    ca = str(SECRETS / "opensearch" / "root-ca.pem")
    for user, password in ((None, None), ("admin", "admin"), ("kibanaserver", "kibanaserver"), ("readall", "readall"), ("cv_rag", "wrong")):
        stranger = OpenSearch(hosts=[{"host": "127.0.0.1", "port": 9200, "scheme": "https"}], http_auth=(user, password) if user else None,
                              use_ssl=True, verify_certs=True, ca_certs=ca, ssl_show_warn=False, max_retries=0)
        with pytest.raises(Exception) as error:
            stranger.info()
        assert getattr(error.value, "status_code", None) == 401, user
    for index in (".opendistro_security", "not-cv-rag"):
        with pytest.raises(Exception) as error:
            client().search(index=index, body={"query": {"match_all": {}}})
        assert getattr(error.value, "status_code", None) == 403, index


@search_up
def test_a_removed_cv_leaves_opensearch_and_ingest_fills_it_when_it_lacks_a_version(opensearch):
    from cv_rag.index import index_id
    from cv_rag.services.opensearch import client as module
    data, index = opensearch
    identity = index_id(index)
    assert sorted(module.indexes(identity)) == [f"cv_rag-{identity}-v1-naive", f"cv_rag-{identity}-v1-sections"]
    (data / "candidates" / "cand-020.md").unlink()
    ingest(data, index, FakeEmbedder())
    gc.collect()
    ingest(data, index, FakeEmbedder())                          # nothing changed: the clean-up runs
    assert sorted(module.indexes(identity)) == [f"cv_rag-{identity}-v2-naive", f"cv_rag-{identity}-v2-sections"]
    found = module.client().search(index=f"cv_rag-{identity}-*", body={"query": {"match": {"context": "Lior Peretz"}}})
    assert found["hits"]["total"]["value"] == 0
    module.forget(identity)                                      # OpenSearch lost the indexes (a new volume): ingest builds again
    out = ingest(data, index, FakeEmbedder())
    assert out["built"] and out["embedded"] == 0 and sorted(module.indexes(identity)) == [f"cv_rag-{identity}-v3-naive", f"cv_rag-{identity}-v3-sections"]


@search_up
def test_opensearch_creates_no_cv_rag_index_by_itself_and_ingest_rebuilds_an_index_it_did_not_lay_out(opensearch):
    from cv_rag.index import index_id
    from cv_rag.services.opensearch import client as module
    data, index = opensearch
    identity = index_id(index)
    stray = f"cv_rag-{identity}-v9-sections"
    with pytest.raises(Exception) as error:          # a write to an index that is not there creates nothing
        module.client().index(index=stray, id="x", body={"context": "x"})
    assert getattr(error.value, "status_code", None) == 404 and not module.client().indices.exists(index=stray)
    name = f"cv_rag-{identity}-v1-sections"           # an index of the right name and size, but not our layout
    count = module.client().count(index=name)["count"]
    module.client().indices.put_mapping(index=name, body={"_meta": {"layout": "an older layout"}})
    assert module.holds(identity, 1, {"sections": count, "naive": module.client().count(index=f"cv_rag-{identity}-v1-naive")["count"]}) is False
    with pytest.raises(module.OpenSearchUnavailable, match="not the one cv_rag built"):
        on(index, "opensearch")
    out = ingest(data, index, FakeEmbedder())        # it notices, and builds a version with indexes of the right layout
    assert out["built"] and out["opensearch"] == "ok" and on(index, "opensearch").version == 2


@search_up
def test_opensearch_cuts_unusual_letters_as_tokenize_does(opensearch):
    from cv_rag.index import index_id, tokenize
    from cv_rag.services.opensearch.client import client
    _, index = opensearch
    name = f"cv_rag-{index_id(index)}-v1-sections"
    for text in ("Kubernetes", "AYDİN DEMİR", "Straße MÜLLER", "שלום Kubernetes עולם", "ﬁle ǅ Ⅳ", "CAND-004 power-BI c++"):
        words = [t["token"] for t in client().indices.analyze(index=name, body={"analyzer": "cv_text", "text": text})["tokens"]]
        assert words == tokenize(text), text


# ---------------------------------------------------------------- Langfuse (make secrets && make up-trace)
LANGFUSE = "http://127.0.0.1:3000"
STORES = {"ClickHouse": "cv_rag_lf_chdata", "MinIO": "cv_rag_lf_minio", "PostgreSQL": "cv_rag_lf_pgdata"}
langfuse_up = pytest.mark.skipif(not (SECRETS / "langfuse" / "secret_key").exists(), reason="no secrets: make secrets")


@pytest.fixture
def langfuse(tmp_path):
    """(a tracer of FULL content to the real Langfuse, its API, the folder of its id files). Whatever a test sent is
    deleted afterwards, by the ids that were written down."""
    if not listening(3000):
        pytest.skip("Langfuse is not running: make up-trace")
    from cv_rag.services.langfuse import LangfuseAPI, LangfuseTracer, forget_all
    from cv_rag.settings import Settings
    key = lambda name: (SECRETS / "langfuse" / name).read_text().strip()  # noqa: E731
    api = LangfuseAPI(LANGFUSE, key("public_key"), key("secret_key"), timeout=10)
    yield LangfuseTracer(api, "full", tmp_path, index_dir=tmp_path), api, tmp_path
    forget_all(Settings(trace_dir=str(tmp_path)), api)


def observations(api, trace_id: str, until, seconds: int = 90) -> list[dict]:
    """What Langfuse holds for a trace, asked again until `until(rows)` is true."""
    import urllib.parse
    query = urllib.parse.urlencode({"traceId": trace_id, "limit": 100, "fields": "core,basic,time,io,model,usage,trace_context"})
    rows = []
    for _ in range(seconds // 2):
        rows = api.call("GET", f"/api/public/v2/observations?{query}").get("data", [])
        if until(rows):
            break
        time.sleep(2)
    return rows


def files_holding(store: str, text: str) -> int:
    """How many files of one of Langfuse's volumes hold the text, byte for byte: what is on the disk, not what a query
    shows. Read with a container of the ClickHouse image (it is there whenever the stack runs, and has grep).
    Good for MinIO, which keeps an upload as it came. NOT for ClickHouse: its columns are compressed, so a sentence can
    be on its disk and not be found (measured); ClickHouse is asked itself, below."""
    import subprocess
    done = subprocess.run(["docker", "run", "--rm", "-v", f"{STORES[store]}:/data:ro", "--entrypoint", "sh",
                           "clickhouse/clickhouse-server:26.3.62.3", "-c", 'grep -rlaF -- "$1" /data | wc -l', "sh", text],
                          capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-300:]
    return int(done.stdout.strip() or 0)


def clickhouse(sql: str) -> int:
    """One number from Langfuse's ClickHouse, asked inside its container (it has no port on this machine)."""
    import subprocess
    done = subprocess.run(["docker", "compose", "--profile", "trace", "exec", "-T", "clickhouse", "sh", "-c",
                           'CLICKHOUSE_PASSWORD="$(cat /run/secrets/langfuse_clickhouse_password)" clickhouse-client -u clickhouse -q "$1"',
                           "sh", sql], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-300:]
    return int(done.stdout.strip() or 0)


def rows_on_disk(trace_id: str) -> dict:
    """What ClickHouse still has of a trace ON ITS DISK: its rows in the parts in use, the HIDDEN ones included (a
    deleted row is first only marked: apply_deleted_mask = 0 counts those too), and the parts that were replaced by a
    rewrite, still there, and not empty."""
    assert re.fullmatch(r"[0-9a-f]{32}", trace_id)
    tables = "('events_full', 'events_core', 'scores', 'traces', 'observations')"
    return {"events": clickhouse(f"SELECT count() FROM events_full WHERE trace_id = '{trace_id}' SETTINGS apply_deleted_mask = 0"),
            "scores": clickhouse(f"SELECT count() FROM scores WHERE trace_id = '{trace_id}' SETTINGS apply_deleted_mask = 0"),
            "replaced parts with rows": clickhouse(f"SELECT count() FROM system.parts WHERE database = currentDatabase() "
                                                   f"AND table IN {tables} AND NOT active AND rows > 0")}


@langfuse_up
def test_a_question_arrives_in_langfuse_as_a_nested_trace_with_tokens_dollars_a_session_and_a_score(langfuse, pipeline):
    import uuid

    from fakes import FakeLLM, OverHTTP

    from cv_rag.services.tracing import traced
    tracer, api, folder = langfuse
    p = pipeline(llm=OverHTTP(FakeLLM()))
    trace_id, session = uuid.uuid4().hex, uuid.uuid4().hex
    r = traced(tracer, lambda: p.ask(FACT["question"]), session=session, trace_id=trace_id, source="eval", path="ask",
               fingerprint=p.fingerprint, index_version=p.version)
    assert tracer.flush(20) and tracer.sender.failed == 0 and tracer.sender.sent == 1
    rows = observations(api, trace_id, lambda rows: len(rows) >= 5)
    by_name = {row["name"]: row for row in rows}
    assert set(by_name) == {"ask", "prepare", "search", "answer", "llm.chat"}
    root, call = by_name["ask"], by_name["llm.chat"]
    assert by_name["llm.chat"]["parentObservationId"] == by_name["answer"]["id"]          # nested as it ran
    assert by_name["answer"]["parentObservationId"] == root["id"] and not root.get("parentObservationId")
    assert all((row["traceId"], row["sessionId"], row["environment"], row["traceName"]) == (trace_id, session, "eval", "ask") for row in rows)
    # 101 tokens were read, 3 of them from the server's cache: sent as two buckets (98 + 3), which Langfuse adds up again
    assert (call["type"], call["model"], call["inputUsage"], call["outputUsage"]) == ("GENERATION", "gpt-4o-mini", 101, 7)
    assert call["usageDetails"]["input_cached_tokens"] == 3 and call["usageDetails"]["input"] == 98
    assert call["costDetails"]["total"] > 0                          # dollars, worked out by Langfuse from the model and the tokens
    assert FACT["question"] in str(root["input"]) and r.answer in str(root["output"])       # full content
    assert tracer.feedback(trace_id, None, 1, "a comment") is True
    scores = []
    for _ in range(30):
        scores = api.call("GET", f"/api/public/v3/scores?traceId={trace_id}").get("data", [])
        if scores:
            break
        time.sleep(2)
    assert [(s["name"], s["value"]) for s in scores] == [("user_feedback", 1)]


@langfuse_up
def test_a_deleted_trace_is_gone_from_langfuses_disks_not_only_from_its_page(langfuse, pipeline):
    """The privacy rule, against the real thing: a sentence that exists nowhere else is sent in a trace of full content
    (in the question, so also in the prompt), and in a mark's comment. Then the trace is deleted the way a prune does
    it. Gone means gone from the disks: ClickHouse is asked for the trace's rows, the hidden ones included, and for
    replaced files that still hold rows; the sentence is looked for in MinIO's and PostgreSQL's files. A few minutes."""
    import subprocess
    import uuid

    from fakes import FakeLLM, OverHTTP

    from cv_rag.services.langfuse import forget_all
    from cv_rag.services.tracing import traced
    from cv_rag.settings import Settings
    if shutil.which("docker") is None:
        pytest.skip("docker is not on the PATH")
    tracer, api, folder = langfuse
    planted = f"Zebulon Quince {uuid.uuid4().hex[:12]} plays the theremin in Ushuaia"
    p = pipeline(llm=OverHTTP(FakeLLM()))
    trace_id = uuid.uuid4().hex
    traced(tracer, lambda: p.ask(f"Who is this? {planted}"), trace_id=trace_id, source="eval", path="ask", index_version=p.version)
    assert tracer.feedback(trace_id, None, -1, planted) and tracer.flush(20)
    assert observations(api, trace_id, lambda rows: len(rows) >= 4), "the trace never arrived"
    for _ in range(30):                              # the mark arrives a moment after the trace
        if rows_on_disk(trace_id)["scores"]:
            break
        time.sleep(2)
    before = rows_on_disk(trace_id)
    assert before["events"] >= 4 and before["scores"] == 1 and files_holding("MinIO", planted) >= 1      # it IS on the disks now

    assert forget_all(Settings(trace_dir=str(folder)), api) == 1                                   # as `traces --forget`, and a prune
    assert observations(api, trace_id, lambda rows: not rows, 180) == []                           # hidden from Langfuse's page …
    swept = subprocess.run(["docker", "compose", "--profile", "trace", "exec", "-T", "-e", "RAW_KEEP=1s", "langfuse-minio",
                            "sh", "/sweep-files.sh", "once"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert swept.returncode == 0 and not swept.stderr.strip(), swept.stderr[-300:]     # the loop's own line, once, without its ten minutes
    left = {}
    for _ in range(60):                              # … and gone from the disks within a few minutes
        left = {**rows_on_disk(trace_id), "MinIO": files_holding("MinIO", planted), "PostgreSQL": files_holding("PostgreSQL", planted)}
        if not any(left.values()):
            break
        time.sleep(10)
    assert left == {"events": 0, "scores": 0, "replaced parts with rows": 0, "MinIO": 0, "PostgreSQL": 0}
