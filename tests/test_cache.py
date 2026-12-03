"""The cache: an answer given again, and only when nothing that could change it has changed.

Two halves. The key: every single thing that can change an answer must change the key. The API: a hit gives the
same answer and runs nothing; what must never be stored is not stored; a cache that fails is a miss.
"""
import dataclasses
import shutil

import pytest
from apitools import AUTH, FACT, HASH, LIST, PiecesLLM, stream_of, untimed
from fakes import FailingLLM, FakeEmbedder, FakeLLM, FakeReranker
from fastapi.testclient import TestClient

from cv_rag import pipeline as pipeline_module
from cv_rag.api.main import create_app
from cv_rag.models import NoLLM
from cv_rag.pipeline import Config, Pipeline, Result
from cv_rag.services import cache as cache_module
from cv_rag.services.cache import AnswerCache, MemoryCache, cache_key, cacheable, code_version, make_cache
from cv_rag.services.database import open_database
from cv_rag.settings import Settings

BASE = dict(kind="pipeline", cfg=Config(), question="Who knows Kafka?", history=["an earlier question"], previous=["cand-004"],
            generate=True, llm_name="openai:gpt-4o-mini", llm_address="https://api.openai.com/v1", fingerprint="aaaa",
            db_fingerprint="bbbb", agent_settings=())
SHOW = {"question": "Show me Lina Haddad's CV"}


# ---------------------------------------------------------------- the key
def test_the_key_changes_with_anything_that_can_change_an_answer(monkeypatch):
    key = cache_key(**BASE)
    assert key == cache_key(**BASE) and len(key) == 64
    changed = {"kind": "agent", "question": "Who knows Kafka", "history": [], "previous": ["cand-009"], "generate": False,
               "llm_name": "openai:gpt-4o", "llm_address": "http://localhost:11434/v1", "fingerprint": "cccc",
               "db_fingerprint": "dddd", "agent_settings": (3, 60)}
    keys = {name: cache_key(**{**BASE, name: value}) for name, value in changed.items()}
    assert key not in keys.values() and len(set(keys.values())) == len(keys)
    for field in dataclasses.fields(Config):         # EVERY field of Config: a new flag cannot be forgotten
        value = getattr(Config(), field.name)
        other = (not value) if isinstance(value, bool) else value + 1 if isinstance(value, (int, float)) else value + "x"
        assert cache_key(**{**BASE, "cfg": dataclasses.replace(Config(), **{field.name: other})}) != key, field.name
    assert cache_key(**{**BASE, "history": ["a", "b"]}) != cache_key(**{**BASE, "history": ["b", "a"]})      # the order of a conversation
    assert cache_key(**{**BASE, "question": "a", "history": ["b"]}) != cache_key(**{**BASE, "question": "b", "history": ["a"]})
    monkeypatch.setattr(pipeline_module, "SYSTEM_PROMPT", pipeline_module.SYSTEM_PROMPT + " Be kind.")
    assert cache_key(**BASE) != key                  # a prompt
    monkeypatch.undo()
    monkeypatch.setattr(cache_module, "code_version", lambda: "another version")
    assert cache_key(**BASE) != key                  # the code


def test_the_agents_prompts_are_in_the_agents_key_only(monkeypatch):
    from cv_rag.services.agents import prompts
    agent, plain = cache_key(**{**BASE, "kind": "agent"}), cache_key(**BASE)
    monkeypatch.setattr(prompts, "GRADE_SYSTEM", prompts.GRADE_SYSTEM + " Be strict.")
    assert cache_key(**{**BASE, "kind": "agent"}) != agent and cache_key(**BASE) == plain


def test_the_code_version_changes_when_any_source_file_does(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "sub" / "b.py").write_text("y = 1\n")
    monkeypatch.setattr(cache_module, "PACKAGE", tmp_path)
    try:
        seen = set()
        for change in (lambda: None, lambda: (tmp_path / "sub" / "b.py").write_text("y = 2\n"),
                       lambda: (tmp_path / "c.py").write_text(""), lambda: (tmp_path / "a.py").rename(tmp_path / "d.py")):
            change()
            code_version.cache_clear()
            seen.add(code_version())
        assert len(seen) == 4
    finally:
        code_version.cache_clear()                   # the next caller gets the real package again


# ---------------------------------------------------------------- the store
def test_the_memory_cache_forgets_by_age_and_by_size_and_hands_out_copies():
    now = [0.0]
    cache = MemoryCache(size=2, ttl=10, clock=lambda: now[0])
    stored = {"hits": [1]}
    cache.set("a", stored)
    stored["hits"].append(2)                         # changing what was handed in …
    got = cache.get("a")
    got["hits"].append(3)                            # … or what was handed out
    assert cache.get("a") == {"hits": [1]}           # … changes nothing that is kept
    cache.set("b", {"n": 2})
    cache.get("a")                                   # "a" was used last, so "b" is the one used longest ago
    cache.set("c", {"n": 3})
    assert cache.get("b") is None and cache.get("a") == {"hits": [1]} and cache.get("c") == {"n": 3}
    now[0] = 9.9
    assert cache.get("c") == {"n": 3}
    now[0] = 10.1                                    # older than its time: gone, and not counted as found
    assert cache.get("a") is None and cache.get("c") is None and len(cache.kept) == 0
    assert (cache.hits, cache.misses) == (6, 3)
    off = AnswerCache()
    off.set("a", {"n": 1})
    assert not off.on and off.get("a") is None


def test_which_cache_and_which_answers():
    assert not make_cache(Settings()).on             # off unless asked for
    made = make_cache(Settings(cache="memory", cache_size=5, cache_ttl=7))
    assert isinstance(made, MemoryCache) and (made.size, made.ttl) == (5, 7)
    answer = Result("q", "q", "unchanged", "hybrid", "current only")
    assert cacheable(answer)
    assert not cacheable(dataclasses.replace(answer, fallbacks=["guardrail: invalid_json"]))     # a rule stood in for the LLM
    assert not cacheable(dataclasses.replace(answer, how="rules (LLM unavailable)"))             # the LLM could not be reached


# ---------------------------------------------------------------- in the API
def test_the_cache_is_off_unless_asked_for(api):
    client, holder = api()
    replies = [client.post("/api/v1/ask", json=FACT, headers=AUTH) for _ in range(2)]
    assert [r.headers["x-cache"] for r in replies] == ["off", "off"] and not holder.cache.on


def test_a_repeated_question_comes_from_the_cache_and_only_the_time_changes(api):
    llm = FakeLLM()
    client, holder = api(llm=llm, cache=MemoryCache())
    follow_up = {"question": "And where did he study?", "history": ["Who made a website much faster to load?"]}
    for path, body in (("/api/v1/ask", FACT), ("/api/v1/ask", LIST), ("/api/v1/search", FACT), ("/api/v1/search", follow_up)):
        cold = client.post(path, json=body, headers=AUTH)
        calls = len(llm.calls)
        warm = client.post(path, json=body, headers=AUTH)
        assert (cold.headers["x-cache"], warm.headers["x-cache"]) == ("miss", "hit"), path
        assert untimed(cold.json()) == untimed(warm.json())
        assert len(llm.calls) == calls                               # nothing was asked of the LLM again
        assert set(warm.json()["timings"]) == {"cache_ms", "total_ms"}          # the time of THIS request, not the stored one
        assert cold.headers["x-request-id"] != warm.headers["x-request-id"]     # a new trace id every time
    assert (holder.cache.hits, holder.cache.misses) == (4, 4)
    for _ in range(2):                               # the fake LLM's rewrite is rejected and the rules stand in: answered, never kept
        reply = client.post("/api/v1/ask", json=follow_up, headers=AUTH)
        assert reply.headers["x-cache"] == "miss" and "rejected" in reply.json()["how"]
    other = client.post("/api/v1/ask", json={**FACT, "previous": ["cand-004"]}, headers=AUTH)   # one thing differs: a miss
    assert other.headers["x-cache"] == "miss"


def test_the_agents_answers_are_cached_too_and_apart_from_the_pipelines(api):
    client, _ = api(cache=MemoryCache())             # no LLM: the agent works by its rules, with no fallback
    for body in (SHOW, FACT, LIST):
        cold = client.post("/api/v1/ask-agentic", json=body, headers=AUTH)
        warm = client.post("/api/v1/ask-agentic", json=body, headers=AUTH)
        assert (cold.headers["x-cache"], warm.headers["x-cache"]) == ("miss", "hit"), body
        assert untimed(cold.json()) == untimed(warm.json()) and warm.json()["steps"] == cold.json()["steps"]
    assert client.post("/api/v1/ask", json=FACT, headers=AUTH).headers["x-cache"] == "miss"      # the pipeline's own entry


def test_a_hit_needs_no_slot_and_no_share_of_the_budget(api):
    llm = FakeLLM()
    client, holder = api(llm=llm, cache=MemoryCache(), api_llm_calls_per_day=2)
    assert client.post("/api/v1/ask", json=FACT, headers=AUTH).status_code == 200
    assert holder.budget.spent == 1                  # 1 of 2 is left: not enough to reserve the 2 a new question needs
    holder.wait_seconds = 0.05
    holder.slots.acquire()
    holder.slots.acquire()                           # and the server is busy
    try:
        again = client.post("/api/v1/ask", json=FACT, headers=AUTH)
        assert again.status_code == 200 and again.headers["x-cache"] == "hit"
        got = stream_of(client, FACT)                # the stream of the same question: the same entry
        assert [name for name, _ in got] == ["meta", "text", "done"] and untimed(got[-1][1]) == untimed(again.json())
        new = client.post("/api/v1/ask", json=LIST, headers=AUTH)       # a question that is not in the cache meets both limits
        assert new.status_code == 429
    finally:
        holder.slots.release()
        holder.slots.release()
    assert (holder.budget.spent, len(llm.calls)) == (1, 1)


def test_a_stream_fills_the_cache_and_is_served_from_it(api):
    llm = PiecesLLM("Tamar Klein ", "works in ", "Go [1].")
    client, _ = api(llm=llm, cache=MemoryCache())
    first = client.post("/api/v1/stream", json=FACT, headers=AUTH)
    assert first.headers["x-cache"] == "miss" and llm.calls == 1
    whole = client.post("/api/v1/ask", json=FACT, headers=AUTH)          # what the stream wrote is now there for /ask
    assert whole.headers["x-cache"] == "hit" and whole.json()["answer"] == "Tamar Klein works in Go [1]." and llm.calls == 1
    second = client.post("/api/v1/stream", json=FACT, headers=AUTH)
    assert second.headers["x-cache"] == "hit" and llm.calls == 1
    quiet = client.post("/api/v1/stream", json={**FACT, "generate": False}, headers=AUTH)        # another request: its own entry
    assert quiet.headers["x-cache"] == "miss"
    assert [name for name, _ in stream_of(client, {**FACT, "generate": False})] == ["meta", "done"]


def test_the_answer_of_a_bad_moment_is_never_stored(api):
    cache = MemoryCache()
    client, holder = api(llm=FailingLLM(), cache=cache)
    for _ in range(2):                               # the LLM is down: an error, twice, and nothing kept
        assert client.post("/api/v1/ask", json=FACT, headers=AUTH).status_code == 503
        got = stream_of(client, FACT)
        assert [name for name, _ in got] == ["meta", "error"]
    for _ in range(2):                               # the agent falls back to its rules and says so: answered, not kept
        reply = client.post("/api/v1/ask-agentic", json=FACT, headers=AUTH)
        assert reply.status_code == 200 and reply.json()["fallbacks"] and reply.headers["x-cache"] == "miss"
    assert len(cache.kept) == 0
    assert client.post("/api/v1/search", json=FACT, headers=AUTH).headers["x-cache"] == "miss"   # what needs no LLM is kept
    assert client.post("/api/v1/search", json=FACT, headers=AUTH).headers["x-cache"] == "hit"


def test_when_the_llm_writes_nothing_the_passages_are_shown_and_not_kept(api, pipeline, indexed):
    """What the review found: the stand-in for an empty LLM answer was stored and served for an hour."""
    from cv_rag.services.agents import AgenticRAG
    for pieces in ((), ("",), ("  ",)):
        cache = MemoryCache()
        client, holder = api(llm=PiecesLLM(*pieces), cache=cache)
        for path in ("/api/v1/ask", "/api/v1/ask-agentic"):
            for _ in range(2):
                reply = client.post(path, json=FACT, headers=AUTH)
                assert reply.headers["x-cache"] == "miss" and reply.json()["answer"].startswith("[1] Tamar Klein"), path
                assert "answer: empty_reply" in reply.json()["fallbacks"]          # said, not silent
        assert stream_of(client, FACT)[-1][1]["fallbacks"] == ["answer: empty_reply"]
        assert len(cache.kept) == 0
    assert pipeline().ask(FACT["question"]).fallbacks == []                         # with NO LLM the passages are the answer


def test_a_key_that_cannot_be_made_is_a_miss_too(api, monkeypatch):
    client, holder = api(cache=MemoryCache())

    def broken(*args, **kwargs):
        raise FileNotFoundError("a source file disappeared")
    monkeypatch.setattr(holder, "key_for", broken)
    for path in ("/api/v1/ask", "/api/v1/search", "/api/v1/ask-agentic"):
        assert client.post(path, json=FACT, headers=AUTH).status_code == 200, path
    assert stream_of(client, FACT)[-1][0] == "done"


def test_an_editors_lock_file_is_not_source(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x = 1\n")
    monkeypatch.setattr(cache_module, "PACKAGE", tmp_path)
    try:
        code_version.cache_clear()
        before = code_version()
        (tmp_path / ".#a.py").symlink_to(tmp_path / "nobody@nowhere.1234")       # what Emacs leaves beside a file being edited
        code_version.cache_clear()
        assert code_version() == before
    finally:
        code_version.cache_clear()


def test_a_cache_that_fails_is_a_miss_not_an_error(api):
    class Broken(AnswerCache):
        on = True

        def get(self, key):
            raise ConnectionError("the cache server is down")

        def set(self, key, value):
            raise ConnectionError("the cache server is down")
    client, _ = api(llm=FakeLLM(), cache=Broken())
    for path in ("/api/v1/ask", "/api/v1/search", "/api/v1/ask-agentic"):
        reply = client.post(path, json=FACT, headers=AUTH)
        assert reply.status_code == 200 and reply.headers["x-cache"] == "miss", path
    assert stream_of(client, FACT)[-1][0] == "done"


def test_every_key_shares_the_cache(pipeline, indexed):
    import hashlib
    database = open_database(indexed, must_exist=True)
    other = hashlib.sha256(b"a second key").hexdigest()
    client = TestClient(create_app(pipeline=pipeline(), database=database, cache=MemoryCache(),
                                   settings=Settings(api_key_hashes=f"{HASH},{other}")))
    assert client.post("/api/v1/search", json=FACT, headers=AUTH).headers["x-cache"] == "miss"
    again = client.post("/api/v1/search", json=FACT, headers={"X-API-Key": "a second key"})      # every key sees every CV
    assert again.status_code == 200 and again.headers["x-cache"] == "hit"
    database.close()


def test_after_the_index_or_the_database_changed_nothing_old_is_served(tmp_path_factory, data_dir):
    """One cache that outlives the index (as a cache server would). A change in a CV must make every answer a miss."""
    cache = MemoryCache()

    def served(change=None):
        data = tmp_path_factory.mktemp("data") / "data"
        shutil.copytree(data_dir, data)
        if change:
            change(data / "candidates" / "cand-004.md")
        index = tmp_path_factory.mktemp("index")
        Pipeline.index(data, index, embedder=FakeEmbedder())
        p = Pipeline(Config(), index_dir=index, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=NoLLM())
        database = open_database(index, must_exist=True)
        app = create_app(pipeline=p, database=database, cache=cache, data_dir=data, settings=Settings(api_key_hashes=HASH))
        return TestClient(app), app.state.holder

    def ask(client, path, body):
        reply = client.post(path, json=body, headers=AUTH)
        return reply.headers["x-cache"], reply.json()["answer"]
    asked = (("/api/v1/ask-agentic", SHOW), ("/api/v1/ask", {"question": "What did Lina Haddad build?"}))
    client, before = served()
    assert [ask(client, *one)[0] for one in asked] == ["miss", "miss"]
    assert [ask(client, *one)[0] for one in asked] == ["hit", "hit"]
    same, again = served()                           # the same files, indexed again: the same answers may be given again
    assert (again.pipeline.fingerprint, again.db_fingerprint) == (before.pipeline.fingerprint, before.db_fingerprint)
    assert [ask(same, *one)[0] for one in asked] == ["hit", "hit"]

    # a header line that is in no chunk: only the database changes. Today the shown CV would read the same, but the
    # key must not rest on that: the agent's CV route answers from the database, so a changed database is a new key.
    def languages(path):
        text = path.read_text()
        assert "languages: Arabic, Hebrew, English" in text
        path.write_text(text.replace("languages: Arabic, Hebrew, English", "languages: Arabic, Hebrew, English, French"))
    changed, after = served(languages)
    assert after.pipeline.fingerprint == before.pipeline.fingerprint and after.db_fingerprint != before.db_fingerprint
    assert [ask(changed, *one)[0] for one in asked] == ["miss", "miss"]

    # the text of the CV: the index changes
    def text_of(path):
        path.write_text(path.read_text().replace("## Summary", "## Summary\n\nNow also leads the platform team."))
    rebuilt, later = served(text_of)
    assert later.pipeline.fingerprint != before.pipeline.fingerprint
    assert [ask(rebuilt, *one)[0] for one in asked] == ["miss", "miss"]
