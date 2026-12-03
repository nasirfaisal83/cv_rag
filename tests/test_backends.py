"""Phase 7, offline: the Redis cache with a fake client, the versioned outside database (a SQLite file stands in for
PostgreSQL), the password files, the health of each backend, and the Docker files read as text.

What needs the real containers is in test_integration.py (pytest -m integration).
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys

import pytest
import yaml
from apitools import AUTH, FACT, HASH
from fakes import FakeEmbedder, FakeReranker
from fastapi.testclient import TestClient

from cv_rag.api.main import create_app
from cv_rag.models import NoLLM
from cv_rag.pipeline import ROOT, Config, Pipeline
from cv_rag.services.cache import RedisCache, make_cache
from cv_rag.services.database import Database, DatabaseMissing, open_database
from cv_rag.services.ingestion import ingest
from cv_rag.settings import SecretMissing, Settings, get_settings


class FakeRedis:
    """What RedisCache asks of a Redis client, in memory. `down = True` makes every call fail as a dead server does."""

    def __init__(self):
        self.kept, self.ttl, self.calls, self.down = {}, {}, 0, False

    def _call(self):
        self.calls += 1
        if self.down:
            raise ConnectionError("Redis is down")

    def get(self, key):
        self._call()
        return self.kept.get(key)

    def set(self, key, value, ex=None):
        self._call()
        self.kept[key], self.ttl[key] = value.encode(), ex

    def ping(self):
        self._call()
        return True


# ---------------------------------------------------------------- the Redis cache
def test_redis_keeps_answers_as_json_under_its_own_prefix_for_a_while():
    fake = FakeRedis()
    cache = RedisCache("redis://unused", client=fake, ttl=3600)
    assert cache.get("k") is None and (cache.hits, cache.misses) == (0, 1)
    cache.set("k", {"answer": "Lina Haddad knows Kubernetes [1].", "hits": [{"doc_id": "cand-004"}]})
    assert list(fake.kept) == ["cv_rag:answer:k"] and fake.ttl["cv_rag:answer:k"] == 3600
    assert json.loads(fake.kept["cv_rag:answer:k"])["hits"][0]["doc_id"] == "cand-004"
    assert cache.get("k")["answer"] == "Lina Haddad knows Kubernetes [1]." and cache.hits == 1
    fake.kept["cv_rag:answer:bad"] = b"not json"
    assert cache.get("bad") is None                  # a reply that is not an answer is a miss


def test_a_redis_that_is_down_is_a_miss_and_is_left_alone_for_a_while(caplog):
    now, fake = [100.0], FakeRedis()
    cache = RedisCache("redis://unused", client=fake, clock=lambda: now[0], pause=30)
    fake.down = True
    assert cache.get("k") is None and cache.state() == "degraded" and fake.calls == 1
    for _ in range(50):                              # 50 requests in the next 30 s: none of them waits for Redis
        assert cache.get("k") is None
        cache.set("k", {"answer": "x"})
    assert fake.calls == 1 and cache.misses == 51
    assert sum("Redis cannot be used" in r.message for r in caplog.records) == 1          # said once per outage
    now[0] += 31
    fake.down = False                                # back
    cache.set("k", {"answer": "x"})
    assert cache.get("k") == {"answer": "x"} and cache.state() == "ok"


def test_the_real_client_waits_a_quarter_second_and_never_retries(tmp_path):
    (tmp_path / "pw").write_text("s3cret-from-a-file\n")
    cache = make_cache(Settings(cache="redis", redis_url="redis://127.0.0.1:6379/0", redis_password_file=str(tmp_path / "pw")))
    assert isinstance(cache, RedisCache)             # made, and nothing connected (the network guard would say so)
    options = cache.client.connection_pool.connection_kwargs
    assert (options["socket_timeout"], options["socket_connect_timeout"], options["password"]) == (0.25, 0.25, "s3cret-from-a-file")
    assert cache.client.get_retry()._retries == 0 and options["retry_on_timeout"] is False
    assert "s3cret" not in repr(Settings(redis_password_file=str(tmp_path / "pw")))
    with pytest.raises(SecretMissing) as error:      # a file that is set but missing: the message names it, nothing else
        make_cache(Settings(cache="redis", redis_password_file=str(tmp_path / "nowhere")))
    assert "CV_RAG_REDIS_PASSWORD_FILE" in str(error.value) and "make secrets" in str(error.value)


def test_the_api_answers_the_same_with_redis_as_with_no_cache_and_redis_down_costs_nothing(api):
    fake = FakeRedis()
    client, holder = api(cache=RedisCache("redis://unused", client=fake))
    cold = client.post("/api/v1/ask", json=FACT, headers=AUTH)
    warm = client.post("/api/v1/ask", json=FACT, headers=AUTH)
    assert (cold.headers["x-cache"], warm.headers["x-cache"]) == ("miss", "hit")
    assert {k: v for k, v in cold.json().items() if k != "timings"} == {k: v for k, v in warm.json().items() if k != "timings"}
    fake.down = True
    down = client.post("/api/v1/ask", json=FACT, headers=AUTH)
    assert down.status_code == 200 and down.headers["x-cache"] == "miss"
    health = client.get("/api/v1/health", headers=AUTH).json()
    assert health["backends"]["cache"] == "degraded" and health["status"] == "degraded" and health["backends"]["database"] == "ok"


# ---------------------------------------------------------------- the versioned outside database
@pytest.fixture
def outside(tmp_path, monkeypatch):
    """An outside database (a SQLite file stands in for PostgreSQL), set the way CV_RAG_DATABASE_URL sets it."""
    url = f"sqlite:///{tmp_path / 'outside.db'}"
    monkeypatch.setenv("CV_RAG_DATABASE_URL", url)
    get_settings.cache_clear()
    yield tmp_path / "outside.db"
    get_settings.cache_clear()


def reader(index):
    return Pipeline(Config(), index_dir=index, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=NoLLM())


def test_one_outside_database_holds_versions_and_indexes_apart(outside, tmp_path, data_dir):
    data = tmp_path / "data"
    shutil.copytree(data_dir, data)
    first, second = tmp_path / "first", tmp_path / "second"
    ingest(data, first, FakeEmbedder())
    (data / "candidates" / "cand-020.md").unlink()
    ingest(data, second, FakeEmbedder())             # another index (the container's), in the same database
    one, two = open_database(first, must_exist=True), open_database(second, must_exist=True)
    assert (one.count(), two.count()) == (25, 24) and one.get_cv("CAND-020") and two.get_cv("CAND-020") is None
    assert one.engine.dialect.name == "sqlite" and str(outside) in str(one.url) and one.scope[0] != two.scope[0]
    held = reader(first)                             # a reader of version 1 of the first index …
    ingest(data, first, FakeEmbedder())              # … while version 2 is built without cand-020
    mine = open_database(held.home, must_exist=True)
    assert mine.count() == 25 and mine.get_cv("CAND-020") is not None                       # its own version, still whole
    assert open_database(first, must_exist=True).get_cv("CAND-020") is None                 # the new one
    assert sorted(mine.stored_versions()) == [1, 2]
    for database in (one, two, mine):
        database.close()
    del held, mine
    import gc
    gc.collect()
    ingest(data, first, FakeEmbedder())              # nothing changed: only the clean-up runs
    left = open_database(first, must_exist=True)
    assert left.stored_versions() == [2] and left.count() == 24
    left.close()
    assert b"Lior Peretz" not in outside.read_bytes()                       # nobody has her any more: gone from the file too
    raw = Database(f"sqlite:///{outside}")
    with raw.engine.connect() as connection:
        from sqlalchemy import text
        names = {row[0] for row in connection.execute(text("SELECT name FROM documents WHERE candidate_id = 'CAND-020'"))}
        indexes = {row[0] for row in connection.execute(text("SELECT DISTINCT index_id FROM documents"))}
    raw.close()
    assert names == set() and len(indexes) == 2      # her rows of the first index's version 1 are gone; both indexes are there


def test_a_database_made_by_an_earlier_cv_rag_says_so(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, kind TEXT, text TEXT)")
    with pytest.raises(DatabaseMissing) as error:
        Database(f"sqlite:///{path}")
    assert "python -m cv_rag index" in str(error.value)


def test_the_password_of_the_outside_database_comes_from_its_file(tmp_path, monkeypatch):
    from cv_rag.services.database import outside_url
    (tmp_path / "pg").write_text("pg-pass-from-file\n")
    monkeypatch.setenv("CV_RAG_DATABASE_URL", "postgresql+psycopg://cv_rag@127.0.0.1:5433/cv_rag")
    monkeypatch.setenv("CV_RAG_DATABASE_PASSWORD_FILE", str(tmp_path / "pg"))
    get_settings.cache_clear()
    try:
        url = outside_url()
        assert url.password == "pg-pass-from-file" and "pg-pass" not in repr(url) and "pg-pass" not in str(url)
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------- the Docker files, read as text
COMPOSE = yaml.safe_load((ROOT / "compose.yml").read_text())


def test_every_published_port_is_on_this_machine_only_and_no_password_is_written_in_compose():
    ports = [port for service in COMPOSE["services"].values() for port in service.get("ports", [])]
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)
    settings = "\n".join(line.split("#", 1)[0] for line in (ROOT / "compose.yml").read_text().lower().splitlines())   # not the comments
    assert "requirepass" not in settings and "openai_api_key" not in settings and "sk-" not in settings
    for service in COMPOSE["services"].values():     # a setting about a password only ever names a FILE
        for name in service.get("environment", {}):
            assert "PASSWORD" not in name or name.endswith("_FILE"), name
    assert {name: spec["file"] for name, spec in COMPOSE["secrets"].items()} == {
        "redis_conf": "./secrets/redis.conf", "redis_password": "./secrets/redis_password", "postgres_password": "./secrets/postgres_password",
        "opensearch_password": "./secrets/opensearch/cv_rag_password", "opensearch_ca": "./secrets/opensearch/root-ca.pem",
        "langfuse_public_key": "./secrets/langfuse/public_key", "langfuse_secret_key": "./secrets/langfuse/secret_key",
        "langfuse_env": "./secrets/langfuse/langfuse.env", "langfuse_postgres_password": "./secrets/langfuse/postgres_password",
        "langfuse_redis_conf": "./secrets/langfuse/redis.conf", "langfuse_clickhouse_password": "./secrets/langfuse/clickhouse_password",
        "langfuse_minio_password": "./secrets/langfuse/minio_password"}
    limits = {name: service["mem_limit"] for name, service in COMPOSE["services"].items()}
    assert limits == {"redis": "128m", "postgres": "256m", "opensearch": "1536m", "api": "2g",
                      "langfuse-postgres": "256m", "langfuse-redis": "128m", "clickhouse": "2g", "langfuse-minio": "512m",
                      "langfuse-worker": "1g", "langfuse-web": "1536m"}       # Langfuse: 5.4 GB in all, of Docker's 7.6 here
    search = COMPOSE["services"]["opensearch"]
    assert search["environment"]["DISABLE_INSTALL_DEMO_CONFIG"] == "true" and search["ports"] == ["127.0.0.1:9200:9200"]
    assert all(mount.endswith(":ro") for mount in search["volumes"] if mount.startswith("./"))


def test_langfuse_has_one_port_no_way_out_for_what_it_stores_and_no_secret_in_its_settings():
    trace = {name: service for name, service in COMPOSE["services"].items() if service.get("profiles") == ["trace"]}
    assert set(trace) == {"langfuse-postgres", "langfuse-redis", "clickhouse", "langfuse-minio", "langfuse-worker", "langfuse-web"}
    assert {name for name, service in trace.items() if service.get("ports")} == {"langfuse-web"}    # only the page; no database port
    assert trace["langfuse-web"]["ports"] == ["127.0.0.1:${CV_RAG_LANGFUSE_PORT:-3000}:3000"]
    assert COMPOSE["networks"] == {"trace": {"internal": True}}     # the network of what Langfuse stores has no way out …
    assert all(service["networks"] == ["trace"] for name, service in trace.items() if name != "langfuse-web")
    web, worker = trace["langfuse-web"], trace["langfuse-worker"]
    assert web["networks"] == ["trace", "default"]                  # … only the page's container needs the ordinary one, for its port,
    assert {host.split(":")[0] for host in web["extra_hosts"]} >= {"eu.posthog.com", "langfuse.com"}       # and what it would call
    assert all(host.endswith(":127.0.0.1") for host in web["extra_hosts"])                                  # is pointed at nothing
    for service in (web, worker):
        settings = service["environment"]
        assert settings["TELEMETRY_ENABLED"] == "false"
        assert not [name for name in settings if any(word in name for word in ("SECRET", "SALT", "ENCRYPTION", "DATABASE_URL",
                                                                              "REDIS_AUTH", "_KEY"))
                    and not name.endswith("ACCESS_KEY_ID")], "a secret belongs in secrets/langfuse/langfuse.env"
        assert service["secrets"] == ["langfuse_env"] and ". /run/secrets/langfuse_env" in " ".join(service["entrypoint"])
    assert worker["depends_on"]["langfuse-web"] == {"condition": "service_healthy"}      # the page's container makes the tables: a worker
    assert set(worker["depends_on"]) == set(web["depends_on"]) | {"langfuse-web"}        # that starts first stores no model prices (no cost)
    assert worker["environment"]["QUEUE_CONSUMER_V4_LEGACY_API_USAGE_QUEUE_IS_ENABLED"] == "false"    # it reads the query log, which is off
    assert web["environment"]["AUTH_DISABLE_SIGNUP"] == "true" and "@" in web["environment"]["LANGFUSE_INIT_USER_EMAIL"]
    assert web["environment"]["LANGFUSE_INIT_USER_EMAIL"].endswith(".local")        # a made-up address, never a person's
    for name, service in trace.items():                             # a version that is named: what runs is what was measured
        assert ":" in service["image"] and not service["image"].endswith(":latest"), name
        assert service["security_opt"] == ["no-new-privileges:true"] and service["restart"] == "unless-stopped"
    assert "sh /sweep-rows.sh" in " ".join(trace["clickhouse"]["entrypoint"])       # the two loops that make a delete real
    assert "sh /sweep-files.sh" in " ".join(trace["langfuse-minio"]["entrypoint"])
    mounts = trace["clickhouse"]["volumes"] + trace["langfuse-minio"]["volumes"]
    assert all(mount.endswith(":ro") for mount in mounts if mount.startswith("./")) and len([m for m in mounts if m.startswith("./")]) == 3
    assert trace["clickhouse"]["tmpfs"] == ["/var/log/clickhouse-server"]           # its log is kept in memory only
    small = (ROOT / "docker" / "clickhouse-small.xml").read_text()
    assert '<query_log remove="1"/>' in small and "<old_parts_lifetime>60</old_parts_lifetime>" in small
    rows, files = (ROOT / "docker" / "langfuse-sweep-rows.sh").read_text(), (ROOT / "docker" / "langfuse-sweep-files.sh").read_text()
    assert "APPLY DELETED MASK" in rows and "--older-than" in files and "events/otel/" in files
    assert "--password" not in rows and "alias set" not in files    # a password on no command line
    api = COMPOSE["services"]["api"]
    assert api["environment"]["CV_RAG_LANGFUSE_URL"] == "http://langfuse-web:3000"
    assert api["environment"]["CV_RAG_LANGFUSE_SECRET_KEY_FILE"] == "/run/secrets/langfuse_secret_key"
    makefile = (ROOT / "Makefile").read_text()
    assert makefile.count("--profile trace") == 4 and "trace-wipe" in makefile      # up-trace, trace-wipe, down, down-all


def test_nothing_private_can_reach_the_image():
    ignore = [line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines() if line.strip() and not line.startswith("#")]
    assert ignore[0] == "*"                          # everything is left out, then a few things are let in
    allowed = {line[1:].rstrip("/") for line in ignore if line.startswith("!")}
    assert allowed == {"cv_rag", "requirements-api.txt", "constraints.txt", "docker/entrypoint.sh"}
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "USER app" in dockerfile and "ARG" not in dockerfile and "KEY" not in dockerfile.upper().replace("API_PORT", "")
    packages = [line for line in (ROOT / "requirements-api.txt").read_text().splitlines() if line and not line.startswith("#")]
    assert "HF_HUB_OFFLINE=1" in dockerfile and not [line for line in packages if "gradio" in line or "accelerate" in line]


def test_make_secrets_writes_files_only_you_can_read_and_never_overwrites(tmp_path):
    script = (ROOT / "docker" / "make_secrets.py").read_text()
    copy = tmp_path / "docker" / "make_secrets.py"
    copy.parent.mkdir()
    copy.write_text(script)
    run = lambda: subprocess.run([sys.executable, str(copy)], capture_output=True, text=True, check=True)  # noqa: E731
    first = run()
    folder = tmp_path / "secrets"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700          # nobody else on this machine can reach the files …
    assert sorted(p.name for p in folder.iterdir()) == ["langfuse", "opensearch", "postgres_password", "redis.conf", "redis_password"]
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o644 for p in folder.iterdir() if p.is_file())   # … which the containers' users must read
    search = folder / "opensearch"
    assert sorted(p.name for p in search.iterdir()) == ["admin-key.pem", "admin.pem", "admin_password", "cv_rag_password",
                                                       "internal_users.yml", "node-key.pem", "node.pem", "root-ca.pem"]    # no CA key left
    users = (search / "internal_users.yml").read_text()
    assert users.count("hash:") == 2 and "kibanaserver" not in users and "readall" not in users      # no demo user
    import bcrypt
    cv_rag_hash = users.split("cv_rag:")[1].split('"')[1]
    assert bcrypt.checkpw((search / "cv_rag_password").read_text().strip().encode(), cv_rag_hash.encode())
    assert (search / "cv_rag_password").read_text().strip() not in first.stdout
    trace = folder / "langfuse"                      # Langfuse: a value per file, and the two files made from them
    assert sorted(p.name for p in trace.iterdir()) == ["clickhouse_password", "encryption_key", "langfuse.env", "minio_password",
                                                      "nextauth_secret", "postgres_password", "public_key", "redis.conf",
                                                      "redis_password", "salt", "secret_key", "ui_password"]
    value = lambda name: (trace / name).read_text().strip()  # noqa: E731
    assert re.fullmatch(r"[0-9a-f]{64}", value("encryption_key")) and re.fullmatch(r"pk-lf-[0-9a-f-]{36}", value("public_key"))
    assert re.fullmatch(r"sk-lf-[0-9a-f-]{36}", value("secret_key")) and re.fullmatch(r"[0-9a-f]{48}", value("postgres_password"))
    env = dict(line.split("=", 1) for line in value("langfuse.env").splitlines() if "=" in line and not line.startswith("#"))
    assert env["DATABASE_URL"] == f"postgresql://langfuse:{value('postgres_password')}@langfuse-postgres:5432/langfuse"
    assert env["LANGFUSE_INIT_PROJECT_SECRET_KEY"] == value("secret_key") and env["REDIS_AUTH"] == value("redis_password")
    assert env["LANGFUSE_INIT_USER_PASSWORD"] == value("ui_password") and len(env) == 11
    assert f"requirepass {value('redis_password')}" in value("redis.conf") and "noeviction" in value("redis.conf")
    for name in ("secret_key", "ui_password", "postgres_password", "encryption_key"):
        assert value(name) not in first.stdout       # what is made is named, never shown
    assert "secrets/langfuse/ui_password" in first.stdout and "hr@cv-rag.local" in first.stdout
    for word in ("FLUSHALL", "FLUSHDB", "CONFIG", "DEBUG", "REPLICAOF", "SAVE", "BGSAVE"):
        assert f'rename-command {word} ""' in (folder / "redis.conf").read_text()
    password = (folder / "redis_password").read_text().strip()
    assert len(password) >= 40 and f"requirepass {password}" in (folder / "redis.conf").read_text()
    assert password not in first.stdout and "made" in first.stdout
    again = run()
    assert (folder / "redis_password").read_text().strip() == password and "nothing changed" in again.stdout


# ---------------------------------------------------------------- what the review of this phase found, each with its test
def test_a_copied_index_folder_is_not_its_original(outside, tmp_path, data_dir):
    from cv_rag.index import index_id
    data = tmp_path / "data"
    shutil.copytree(data_dir, data)
    original = tmp_path / "A"
    ingest(data, original, FakeEmbedder())
    held = reader(original)                          # the original is being read
    copy = tmp_path / "B"
    shutil.copytree(original, copy, ignore=shutil.ignore_patterns(".lock", ".build.lock"))
    assert index_id(copy) == "" and index_id(original)                       # a copy is not that index …
    with pytest.raises(DatabaseMissing):             # … so it has no rows yet: it says "run ingest"
        open_database(copy, must_exist=True)
    (data / "candidates" / "cand-020.md").unlink()
    ingest(data, copy, FakeEmbedder())               # its own build: an id of its own
    assert index_id(copy) not in ("", index_id(original))
    mine = open_database(held.home, must_exist=True)
    assert mine.count() == 25 and mine.get_cv("CAND-020") is not None       # the original's rows are untouched
    assert open_database(copy, must_exist=True).get_cv("CAND-020") is None
    mine.close()


def test_a_copied_folder_with_sqlite_reads_its_own_files(tmp_path, data_dir):
    original = tmp_path / "A"
    ingest(data_dir, original, FakeEmbedder())
    copy = tmp_path / "B"
    shutil.copytree(original, copy, ignore=shutil.ignore_patterns(".lock", ".build.lock"))
    database = open_database(copy, must_exist=True)                          # the file of a version is its own scope
    assert database.count() == 25 and database.scope[0] == ""
    database.close()


def test_rows_of_an_index_that_no_longer_exists_can_be_found_and_forgotten(outside, tmp_path, data_dir, capsys, monkeypatch):
    from cv_rag import __main__ as cli
    gone, here = tmp_path / "gone", tmp_path / "here"
    ingest(data_dir, gone, FakeEmbedder())
    ingest(data_dir, here, FakeEmbedder())
    from cv_rag.index import index_id
    lost = index_id(gone)
    shutil.rmtree(gone)                              # its folder is deleted: nothing will ever clean its rows by itself
    monkeypatch.setattr("cv_rag.pipeline.INDEX_DIR", here)
    monkeypatch.setattr(cli.console, "width", 200)
    cli.main(["outside-db"])
    listing = capsys.readouterr().out
    assert lost in listing and "this index" in listing
    with pytest.raises(SystemExit):                  # its own rows only with --force
        cli.main(["outside-db", "--forget", index_id(here)])
    cli.main(["outside-db", "--forget", lost])
    assert "25 rows" in capsys.readouterr().out and lost.encode() not in outside.read_bytes()
    assert open_database(here, must_exist=True).count() == 25


def test_ingest_builds_when_the_database_in_use_lacks_the_current_version(tmp_path, data_dir, monkeypatch):
    index = tmp_path / "index"
    assert ingest(data_dir, index, FakeEmbedder())["built"]                 # with SQLite
    assert not ingest(data_dir, index, FakeEmbedder())["built"]
    monkeypatch.setenv("CV_RAG_DATABASE_URL", f"sqlite:///{tmp_path / 'outside.db'}")      # an outside database is switched on
    get_settings.cache_clear()
    try:
        out = ingest(data_dir, index, FakeEmbedder())
        assert out["built"] and out["embedded"] == 0                         # built, from the vectors it had
        assert open_database(index, must_exist=True).count() == 25
    finally:
        get_settings.cache_clear()


def test_a_database_error_never_carries_cv_text_and_a_nul_character_is_dropped(tmp_path, data_dir, capsys, monkeypatch):
    from sqlalchemy.exc import IntegrityError

    from cv_rag.documents import load_folder, read_file
    (tmp_path / "x.md").write_bytes(b"Lina\x00 Haddad")
    assert read_file(tmp_path / "x.md") == "Lina Haddad"
    docs = load_folder(data_dir)
    database = Database(f"sqlite:///{tmp_path / 'db.sqlite'}", ("id", 1))
    with pytest.raises(IntegrityError) as error:     # the same document twice: the INSERT fails
        database.replace_all(docs + docs[:1], data_dir)
    assert "Haddad" not in str(error.value) and "Ahmad" not in str(error.value) and "parameters hidden" in str(error.value)
    database.close()
    from cv_rag import __main__ as cli

    def failing(args):
        raise error.value
    monkeypatch.setattr(cli, "cmd_candidates", failing)
    with pytest.raises(SystemExit):
        cli.main(["candidates"])
    out = capsys.readouterr().out
    assert "The CV database failed: IntegrityError" in out and "Haddad" not in out and "INSERT" not in out


def test_the_api_stays_on_its_version_while_the_new_versions_database_is_out_of_reach(tmp_path, data_dir, monkeypatch):
    from sqlalchemy.exc import OperationalError

    from cv_rag.api import dependencies
    from apitools import FACT as QUESTION
    index = tmp_path / "index"
    data = tmp_path / "data"
    shutil.copytree(data_dir, data)
    ingest(data, index, FakeEmbedder())
    client = TestClient(create_app(pipeline=reader(index), database=open_database(index, must_exist=True), data_dir=data,
                                   settings=Settings(api_key_hashes=HASH)))
    (data / "candidates" / "cand-020.md").unlink()
    ingest(data, index, FakeEmbedder())
    real, calls = dependencies.open_database, []

    def unreachable(*args, **kwargs):
        calls.append(1)
        raise OperationalError("connect", {}, ConnectionRefusedError())
    monkeypatch.setattr(dependencies, "open_database", unreachable)
    for _ in range(5):                               # every request still answered, from the version it holds
        assert client.post("/api/v1/search", json=QUESTION, headers=AUTH).status_code == 200
    assert client.get("/api/v1/health", headers=AUTH).json()["version"] == 1 and len(calls) == 1     # tried once, not 6 times
    monkeypatch.setattr(dependencies, "open_database", real)
    holder = client.app.state.holder
    holder._next_look = 0                            # 5 s later
    assert client.get("/api/v1/health", headers=AUTH).json()["version"] == 2


def test_a_value_in_redis_that_is_not_our_answer_is_a_miss_and_a_slow_redis_is_paused(api):
    import time as clock
    fake = FakeRedis()
    client, holder = api(cache=RedisCache("redis://unused", client=fake))
    key = holder.key_for("pipeline", type("Body", (), {"question": FACT["question"], "history": [], "previous": []})(), True)
    for foreign in (b"[]", b'"x"', b'{"answer": "not a whole result"}'):
        fake.kept["cv_rag:answer:" + key] = foreign
        reply = client.post("/api/v1/ask", json=FACT, headers=AUTH)
        assert reply.status_code == 200 and reply.headers["x-cache"] == "miss", foreign

    class Slow(FakeRedis):
        def get(self, key):
            clock.sleep(0.06)
            return super().get(key)
    slow = Slow()
    cache = RedisCache("redis://unused", client=slow, timeout=0.05)
    assert cache.get("k") is None and cache.state() == "degraded"
    calls = slow.calls
    for _ in range(20):                              # paused: no request pays for the slow Redis any more
        assert cache.get("k") is None
    assert slow.calls == calls


def test_the_containers_own_settings_cannot_be_moved_by_env():
    environment = COMPOSE["services"]["api"]["environment"]
    assert {k: str(environment[k]) for k in ("CV_RAG_INDEX_DIR", "CV_RAG_DATA_DIR", "CV_RAG_API_HOST", "CV_RAG_API_PORT")} == {
        "CV_RAG_INDEX_DIR": "/index", "CV_RAG_DATA_DIR": "/data", "CV_RAG_API_HOST": "0.0.0.0", "CV_RAG_API_PORT": "8000"}


def test_a_test_cannot_reach_postgresql_unless_it_is_an_integration_test(no_network):
    import psycopg
    with pytest.raises(OSError):
        psycopg.connect(host="127.0.0.1", port=5433, user="x", dbname="x", connect_timeout=1)
    with pytest.raises(OSError):
        psycopg.connect("postgresql://x@10.1.2.3:5432/x", connect_timeout=1)
    assert [attempt for attempt in no_network if "postgresql" in attempt]
    no_network.clear()
