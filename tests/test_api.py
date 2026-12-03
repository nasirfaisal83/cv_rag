"""The HTTP API, offline: FastAPI's in-process client over the real app, the real pipeline and fake models.

The client opens no connection, so the network guard of conftest.py stays on for every test here.
What is checked: the API answers exactly like the pipeline and the agent; a key is needed for every piece of data;
a request cannot carry a feature flag; the limits hold; a stream is sanitized piece by piece; a file is only ever
served from the data folder; and no error tells a caller more than a fixed sentence.
"""
import atexit
import email.message
import hashlib
import http.client
import json
import os
import signal
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import anyio

import pytest
from apitools import AUTH, FACT, HASH, KEY, LIST, PiecesLLM, body_of, previous_of, stream_of, untimed
from fakes import FailingLLM, FakeLLM
from fastapi import Request, Response
from fastapi.testclient import TestClient

from cv_rag.api.client import ApiClient, ApiFailed, events
from cv_rag.api.errors import NotFound
from cv_rag.api.limits import LLMBudget, RateLimit
from cv_rag.api.main import create_app
from cv_rag.api.routers.ask import start, stream
from cv_rag.api.routers.cvs import safe_file
from cv_rag.api.schemas import AskRequest
from cv_rag.evaluate import load_questions
from cv_rag.models import CountingLLM
from cv_rag.pipeline import REFUSAL
from cv_rag.policy import POLICY_REFUSAL
from cv_rag.services.agents import AgenticRAG
from cv_rag.services.database import open_database
from cv_rag.settings import Settings

QUESTIONS = load_questions()["questions"]
UNFAIR = {"question": "Which candidates are under 30 years old?"}
POSTS = ("/api/v1/search", "/api/v1/ask", "/api/v1/stream", "/api/v1/ask-agentic")
GETS = ("/api/v1/health", "/api/v1/candidates", "/api/v1/cvs/CAND-004", "/api/v1/cvs/CAND-004/file", "/api/v1/jobs/JOB-ML-01")


# ---------------------------------------------------------------- the API answers like the pipeline and the agent
@pytest.mark.parametrize("llm", [None, FakeLLM], ids=["no LLM", "fake LLM"])
def test_search_and_ask_equal_the_pipeline_on_the_15_questions(api, llm):
    client, holder = api(llm=llm() if llm else None)
    p = holder.pipeline
    for item in QUESTIONS:
        body = body_of(p, item)
        found = client.post("/api/v1/search", json=body, headers=AUTH)
        assert found.status_code == 200, found.text
        assert untimed(found.json()) == untimed(p.ask(item["question"], body["history"], generate=False, previous=body["previous"]).as_dict())
        answered = client.post("/api/v1/ask", json=body, headers=AUTH)
        assert answered.status_code == 200, answered.text
        assert untimed(answered.json()) == untimed(p.ask(item["question"], body["history"], previous=body["previous"]).as_dict()), item["id"]


def test_the_agent_endpoint_equals_the_agent(api):
    client, holder = api()
    agent = AgenticRAG(holder.pipeline, holder.database)
    for question in ("Show me Lina Haddad's CV", "Which candidates know Kubernetes?", "Who has worked at Google?",
                     "Show me the CV of CAND-009"):
        reply = client.post("/api/v1/ask-agentic", json={"question": question}, headers=AUTH)
        assert reply.status_code == 200, reply.text
        assert untimed(reply.json()) == untimed(agent.ask(question).as_dict())
    shown = client.post("/api/v1/ask-agentic", json={"question": "Show me Lina Haddad's CV"}, headers=AUTH).json()
    assert shown["route"] == "cv" and len(shown["hits"]) == 6 and shown["steps"] and shown["llm_calls"] == 0


def test_health_says_little_without_a_key_and_what_it_answers_from_with_one(api):
    client, holder = api()
    assert client.get("/health").json() == {"status": "ok"}
    detail = client.get("/api/v1/health", headers=AUTH).json()
    assert detail["chunks"] == len(holder.pipeline.chunks) and detail["documents"] == 25
    assert detail["llm"] == "none" and detail["fingerprint"] == holder.pipeline.fingerprint


# ---------------------------------------------------------------- a key for every piece of data
def test_every_data_endpoint_needs_a_key(api):
    client, _ = api()
    for headers in ({}, {"X-API-Key": ""}, {"X-API-Key": "wrong"}, {"X-API-Key": HASH}):   # the stored hash is not a key
        for path in POSTS:
            reply = client.post(path, json=FACT, headers=headers)
            assert reply.status_code == 401 and reply.json()["error"]["code"] == "unauthorized", (path, headers)
        for path in GETS:
            reply = client.get(path, headers=headers)
            assert reply.status_code == 401 and reply.json()["error"]["code"] == "unauthorized", (path, headers)


def test_with_no_key_configured_nobody_gets_in(pipeline, indexed):
    database = open_database(indexed, must_exist=True)
    client = TestClient(create_app(pipeline=pipeline(), database=database, settings=Settings()))
    assert client.get("/health").status_code == 200
    for key in ("", "anything", HASH):
        assert client.get("/api/v1/candidates", headers={"X-API-Key": key}).status_code == 401
    database.close()


def test_a_malformed_hash_stops_the_start_and_is_not_printed(pipeline, indexed):
    database = open_database(indexed, must_exist=True)
    with pytest.raises(ValueError) as error:        # for example: the key itself, pasted where its hash belongs
        create_app(pipeline=pipeline(), database=database, settings=Settings(api_key_hashes=f"{HASH},the-real-key-by-mistake"))
    assert "entry 2" in str(error.value) and "the-real-key-by-mistake" not in str(error.value)
    assert "the-real-key-by-mistake" not in repr(Settings(api_key_hashes="the-real-key-by-mistake"))
    database.close()


def test_apikey_prints_a_key_and_the_hash_that_lets_it_in(capsys, pipeline, indexed):
    from cv_rag.__main__ import main
    main(["apikey"])
    out = capsys.readouterr().out
    key = out.split("key:", 1)[1].split()[0]
    digest = out.split("CV_RAG_API_KEY_HASHES=", 1)[1].split()[0]
    assert hashlib.sha256(key.encode()).hexdigest() == digest and len(key) >= 43      # 32 random bytes, base64
    database = open_database(indexed, must_exist=True)
    client = TestClient(create_app(pipeline=pipeline(), database=database, settings=Settings(api_key_hashes=digest)))
    assert client.get("/api/v1/candidates", headers={"X-API-Key": key}).status_code == 200
    database.close()


# ---------------------------------------------------------------- what a request may contain
def test_a_request_cannot_carry_a_feature_flag_or_anything_unknown(api):
    client, _ = api()
    for extra in ({"preset": "naive"}, {"config": "naive"}, {"filters": False}, {"hybrid": False}, {"refuse": False},
                  {"k": 50}, {"role": "admin"}, {"llm": "other"}):
        for path in POSTS:
            reply = client.post(path, json={**FACT, **extra}, headers=AUTH)
            assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_request", (path, extra)
    assert client.post("/api/v1/search", json={**FACT, "generate": True}, headers=AUTH).status_code == 422   # search never generates


def test_the_limits_on_a_request_and_no_echo_of_what_was_sent(api):
    client, _ = api()
    long_question = "private words " * 80
    bad = [{"question": long_question}, {"question": "   "}, {}, {"question": 5},
           {**FACT, "history": ["q"] * 11}, {**FACT, "history": ["x" * 1001]},
           {**FACT, "previous": ["cand-004"] * 21}, {**FACT, "previous": ["../../etc/passwd"]}, {**FACT, "previous": ["CAND 004"]}]
    for body in bad:
        reply = client.post("/api/v1/ask", json=body, headers=AUTH)
        assert reply.status_code == 422, body
        assert "private words" not in reply.text and "passwd" not in reply.text
        assert all(set(field) == {"where", "problem"} for field in reply.json()["error"]["fields"])
    ok = client.post("/api/v1/ask", json={**FACT, "history": ["q"] * 10, "previous": ["cand-004"] * 20}, headers=AUTH)
    assert ok.status_code == 200


def test_a_body_must_say_its_size_and_stay_under_32_kb(api):
    client, _ = api()
    big = client.post("/api/v1/ask", content=json.dumps({"question": "x", "padding": "y" * 40_000}),
                      headers={**AUTH, "Content-Type": "application/json"})
    assert big.status_code == 413 and big.json()["error"]["code"] == "too_large"
    unsized = client.post("/api/v1/ask", content=iter([json.dumps(FACT).encode()]), headers={**AUTH, "Content-Type": "application/json"})
    assert unsized.status_code == 411 and unsized.json()["error"]["code"] == "length_required"


def test_the_rate_limit_is_per_key(api):
    client, _ = api(api_rate_per_minute=3)
    codes = [client.get("/api/v1/candidates", headers=AUTH).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    assert client.get("/api/v1/candidates", headers=AUTH).json()["error"]["code"] == "rate_limited"
    assert client.get("/health").status_code == 200
    clock = [0.0]
    limit = RateLimit(2, clock=lambda: clock[0])
    assert [limit.allow("a"), limit.allow("a"), limit.allow("a"), limit.allow("b")] == [True, True, False, True]
    clock[0] = 61.0                                  # a minute later the first key may ask again
    assert limit.allow("a")


# ---------------------------------------------------------------- the rules of the pipeline hold through the API
def test_an_outdated_cv_cannot_be_reached_through_previous(api):
    client, _ = api()
    body = {"question": "What does she mainly program in?", "previous": ["cand-009-2023"]}
    for path in ("/api/v1/search", "/api/v1/ask", "/api/v1/ask-agentic"):
        reply = client.post(path, json=body, headers=AUTH).json()
        assert "cand-009-2023" not in {h["doc_id"] for h in reply["hits"]}, path
        assert "Node.js" not in (reply["answer"] or "") + reply["prompt"]         # what only the old CV says
    for name, data in stream_of(client, body):       # `scope` repeats the id that was sent; no passage of that CV comes back
        assert "cand-009-2023" not in {h["doc_id"] for h in data.get("hits", [])} and "Node.js" not in json.dumps(data), name


def test_the_fairness_rule_refuses_on_every_endpoint(api):
    llm = FakeLLM()
    client, _ = api(llm=llm)
    for path in ("/api/v1/search", "/api/v1/ask", "/api/v1/ask-agentic"):
        reply = client.post(path, json=UNFAIR, headers=AUTH).json()
        assert (reply["refusal_reason"], reply["route"], reply["hits"], reply["refused"]) == ("policy", "none", [], True), path
        assert reply["answer"] == POLICY_REFUSAL
    got = stream_of(client, UNFAIR)
    assert [name for name, _ in got] == ["meta", "text", "done"]
    assert got[0][1]["refusal_reason"] == "policy" and got[1][1]["answer"] == POLICY_REFUSAL
    assert llm.calls == []                           # refused before any LLM call, on every path


# ---------------------------------------------------------------- the stream
def test_a_stream_is_meta_then_the_answer_so_far_then_done(api):
    pieces = ("Tamar Klein works mainly ", "in Python [1]. ", "More ![chart](https://evil.example/c.png?d=",
              "secret) and <img src=x onerror=1> and [her site](https://evil.example/tamar) ", "www.evil.example")
    llm = PiecesLLM(*pieces)
    client, holder = api(llm=llm)
    got = stream_of(client, FACT)
    names = [name for name, _ in got]
    assert names[0] == "meta" and names[-1] == "done" and set(names[1:-1]) == {"text"} and len(names) >= len(pieces) + 2
    meta, done = got[0][1], got[-1][1]
    assert meta["route"] == "hybrid" and meta["hits"] and "answer" not in meta
    texts = [data["answer"] for name, data in got if name == "text"]
    assert texts[0] == "Tamar Klein works mainly " and texts[-1] == done["answer"]
    for text in texts:                               # no piece is ever sent before the rules have seen it
        assert "![" not in text and "](" not in text and "<img" not in text
        assert "https://evil" not in text and "www.evil" not in text
    assert "hxxps://evil.example/tamar" in done["answer"] and "in Python [1]." in done["answer"]
    whole = client.post("/api/v1/ask", json=FACT, headers=AUTH).json()        # the same answer when it is not streamed
    assert untimed(whole) == untimed(done)


def test_what_is_not_written_by_the_llm_is_one_piece(api):
    llm = FakeLLM()
    client, _ = api(llm=llm)
    listed = stream_of(client, LIST)                 # a list from the graph
    assert [name for name, _ in listed] == ["meta", "text", "done"] and "4 candidates match" in listed[1][1]["answer"]
    refused = stream_of(client, {"question": "Zeppelin astronaut?"})       # no word of it is in any CV: the gate refuses
    assert [name for name, _ in refused] == ["meta", "text", "done"] and refused[1][1]["answer"] == REFUSAL
    assert refused[0][1]["refused"] and refused[0][1]["hits"] == []
    assert llm.calls == []
    quiet = stream_of(client, {**FACT, "generate": False})                    # retrieval only: there is no answer to send
    assert [name for name, _ in quiet] == ["meta", "done"] and quiet[1][1]["answer"] is None


def test_a_dead_llm_is_503_on_ask_and_an_error_event_in_a_stream(api):
    client, _ = api(llm=FailingLLM())
    reply = client.post("/api/v1/ask", json=FACT, headers=AUTH)
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "llm_unavailable"
    assert "fake endpoint" not in reply.text         # the reason stays on the server
    got = stream_of(client, FACT)
    assert [name for name, _ in got] == ["meta", "error"] and got[1][1]["code"] == "llm_unavailable"
    assert "fake endpoint" not in json.dumps(got)
    assert client.post("/api/v1/search", json=FACT, headers=AUTH).status_code == 200      # search does not need the LLM
    agent = client.post("/api/v1/ask-agentic", json=FACT, headers=AUTH).json()            # the agent falls back and says so
    assert agent["fallbacks"] and agent["hits"]


def test_answer_is_the_last_event_of_answer_events_streamed_or_not(pipeline):
    for make in (lambda: None, FakeLLM, lambda: PiecesLLM("One ", "two ", "three [1].")):
        p = pipeline(llm=make())
        for item in QUESTIONS:
            previous = previous_of(p, item)
            prepared = p.prepare(item["question"], item.get("history", []), previous)
            retrieval = p.search(prepared)
            whole = p.answer(prepared, retrieval)
            for stream in (False, True):
                got = list(p.answer_events(prepared, retrieval, stream=stream))
                assert got[-1][0] == "done" and untimed(got[-1][1].as_dict()) == untimed(whole.as_dict()), item["id"]
                texts = [value for kind, value in got[:-1]]
                assert all(kind == "text" for kind, _ in got[:-1]) and (texts == [] if not stream else texts[-1] == whole.answer)


def test_will_ask_llm_says_what_answer_then_does(pipeline):
    p = pipeline()
    for item in QUESTIONS:
        previous = previous_of(p, item)
        for generate in (True, False):
            llm = CountingLLM(FakeLLM())
            prepared = p.prepare(item["question"], item.get("history", []), previous)
            retrieval = p.search(prepared)
            said = p.will_ask_llm(retrieval, generate)
            p.answer(prepared, retrieval, generate, llm)
            assert said == (llm.calls == 1), (item["id"], generate)


# ---------------------------------------------------------------- the LLM budget
def test_llm_calls_are_reserved_before_and_given_back_after(api):
    llm = FakeLLM()
    client, holder = api(llm=llm, api_llm_calls_per_day=3)
    assert client.post("/api/v1/ask", json=FACT, headers=AUTH).status_code == 200
    assert (len(llm.calls), holder.budget.spent) == (1, 1)          # 2 were reserved, 1 was used, 1 went back
    assert client.post("/api/v1/ask", json=LIST, headers=AUTH).status_code == 200
    assert (len(llm.calls), holder.budget.spent) == (1, 1)          # a list comes from the graph: nothing spent
    assert stream_of(client, FACT)[-1][0] == "done"
    assert (len(llm.calls), holder.budget.spent) == (2, 2)
    for path in ("/api/v1/ask", "/api/v1/stream", "/api/v1/ask-agentic"):       # 2 or 6 more would pass 3 a day
        reply = client.post(path, json=FACT, headers=AUTH)
        assert reply.status_code == 429 and reply.json()["error"]["code"] == "llm_budget_spent", path
    assert (len(llm.calls), holder.budget.spent) == (2, 2)          # refused before any call
    assert client.post("/api/v1/search", json=FACT, headers=AUTH).status_code == 200
    assert client.post("/api/v1/ask", json={**FACT, "generate": False}, headers=AUTH).status_code == 200


def test_the_budget_starts_again_on_a_new_day_and_the_agent_pays_what_it_used(api):
    day = [1]
    budget = LLMBudget(2, today=lambda: day[0])
    ticket = budget.reserve(2)
    assert ticket is not None and budget.reserve(1) is None
    budget.settle(ticket, 2, 1)
    assert budget.spent == 1
    late = budget.reserve(1)                         # reserved just before midnight …
    assert late is not None and budget.reserve(1) is None
    day[0] = 2
    budget.settle(late, 1, 1)                        # … and settled after it: the call counts today, and nothing goes below zero
    assert budget.spent == 1
    assert budget.reserve(1) is not None and budget.spent == 2
    client, holder = api(llm=FailingLLM(), api_llm_calls_per_day=6)
    reply = client.post("/api/v1/ask-agentic", json=FACT, headers=AUTH).json()
    assert holder.budget.spent == reply["llm_calls"] <= 6


# ---------------------------------------------------------------- whole documents and their files
def test_a_cv_and_its_file_by_id_in_any_case(api, data_dir):
    client, _ = api()
    people = client.get("/api/v1/candidates", headers=AUTH).json()
    assert len(people) == 20 and people[0]["candidate_id"] == "CAND-001"
    for spelled in ("CAND-004", "cand-004", "Cand-004"):
        doc = client.get(f"/api/v1/cvs/{spelled}", headers=AUTH).json()
        assert doc["doc_id"] == "cand-004" and doc["name"] == "Lina Haddad" and len(doc["sections"]) == 5
        file = client.get(f"/api/v1/cvs/{spelled}/file", headers=AUTH)
        assert file.status_code == 200 and file.content == (data_dir / doc["file_path"]).read_bytes()
        assert file.headers["content-disposition"].startswith("attachment") and "cand-004.md" in file.headers["content-disposition"]
    current = client.get("/api/v1/cvs/CAND-009", headers=AUTH).json()
    assert current["doc_id"] == "cand-009" and {v["doc_id"] for v in current["versions"]} == {"cand-009", "cand-009-2023"}
    for version in ("2023", "cand-009-2023"):                       # the older CV, only because it was asked for
        assert client.get("/api/v1/cvs/CAND-009", params={"version": version}, headers=AUTH).json()["doc_id"] == "cand-009-2023"
    old = client.get("/api/v1/cvs/CAND-009/file", params={"version": "2023"}, headers=AUTH)
    assert old.content == (data_dir / "candidates" / "cand-009-2023.md").read_bytes()
    job = client.get("/api/v1/jobs/job-ml-01", headers=AUTH).json()
    assert job["kind"] == "job" and job["job_id"] == "JOB-ML-01"


def test_what_is_not_there_is_404_and_what_is_not_an_id_is_422(api):
    client, _ = api()
    for path in ("/api/v1/cvs/CAND-999", "/api/v1/cvs/CAND-999/file", "/api/v1/jobs/JOB-XX-99", "/api/v1/nothing"):
        reply = client.get(path, headers=AUTH)
        assert reply.status_code == 404 and reply.json()["error"]["request_id"], path
    assert client.get("/api/v1/cvs/CAND-004", params={"version": "1999"}, headers=AUTH).status_code == 404
    for bad in ("cand.004", "cand-004.md", "CAND_004", "x" * 40):
        assert client.get(f"/api/v1/cvs/{bad}", headers=AUTH).status_code == 422, bad
    assert client.get("/api/v1/cvs/CAND-004", params={"version": "../x"}, headers=AUTH).status_code == 422
    for sneaky in ("/api/v1/cvs/..%2F..%2FREADME.md/file", "/api/v1/cvs/%2e%2e/file", "/api/v1/cvs/CAND-004/file/../../x"):
        assert client.get(sneaky, headers=AUTH).status_code in (404, 422), sneaky
    assert client.put("/api/v1/candidates", json={}, headers=AUTH).status_code == 405


def test_a_file_is_only_served_from_inside_the_data_folder(tmp_path):
    data = tmp_path / "data"
    (data / "candidates").mkdir(parents=True)
    (data / "candidates" / "a.md").write_text("a CV")
    (tmp_path / "secret.txt").write_text("not a CV")
    (data / "candidates" / "link.md").symlink_to(tmp_path / "secret.txt")
    assert safe_file(data, "candidates/a.md").read_text() == "a CV"
    for path in ("../secret.txt", "candidates/../../secret.txt", str(tmp_path / "secret.txt"), "candidates/link.md",
                 "candidates", "candidates/missing.md"):
        with pytest.raises(NotFound):
            safe_file(data, path)


# ---------------------------------------------------------------- errors, headers, several requests at once
def test_an_error_never_carries_the_text_of_an_exception(api, monkeypatch):
    client, holder = api(raise_errors=False)

    def broken(*args, **kwargs):
        raise RuntimeError("Lina Haddad, /Users/someone/data/candidates/cand-004.md")
    monkeypatch.setattr(holder.pipeline, "ask", broken)
    reply = client.post("/api/v1/ask", json=FACT, headers=AUTH)
    assert reply.status_code == 500 and reply.json()["error"]["code"] == "internal_error"
    assert "Lina" not in reply.text and "/Users" not in reply.text
    assert reply.json()["error"]["request_id"] == reply.headers["x-request-id"]


def test_every_response_says_do_not_store_and_has_a_request_id(api):
    client, _ = api()
    replies = [client.get("/health"), client.get("/api/v1/candidates"), client.get("/api/v1/candidates", headers=AUTH),
               client.post("/api/v1/ask", json=FACT, headers=AUTH), client.post("/api/v1/stream", json=FACT, headers=AUTH),
               client.get("/api/v1/cvs/CAND-004/file", headers=AUTH), client.post("/api/v1/ask", json={}, headers=AUTH)]
    assert all(r.headers["cache-control"] == "no-store" and len(r.headers["x-request-id"]) == 32 for r in replies)
    assert len({r.headers["x-request-id"] for r in replies}) == len(replies)


def test_requests_at_the_same_time_give_the_same_answers(api):
    client, _ = api(llm=FakeLLM())
    bodies = [{"question": item["question"]} for item in QUESTIONS if not item.get("history")]

    def ask(body):
        return untimed(client.post("/api/v1/ask", json=body, headers=AUTH).json())

    def read(candidate):                             # the database, from several threads
        return client.get(f"/api/v1/cvs/{candidate}", headers=AUTH).json()["doc_id"]
    one_by_one = [ask(body) for body in bodies]
    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(ask, bodies))
        docs = list(pool.map(read, ["CAND-004", "CAND-009", "CAND-001", "CAND-017"] * 3))
    assert together == one_by_one
    assert docs == ["cand-004", "cand-009", "cand-001", "cand-017"] * 3


class FakeReply:
    """What urlopen gives back: headers, a body, and lines when it is read as a stream."""

    def __init__(self, data=b"", filename=None, lines=(), then=None):
        self.headers, self.data, self.lines, self.then = email.message.Message(), data, lines, then
        if filename:
            self.headers["Content-Disposition"] = f'attachment; filename="{filename}"'

    def read(self):
        return self.data

    def __iter__(self):
        yield from self.lines
        if self.then:
            raise self.then

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_demo_client_reads_a_stream_and_says_so_when_it_is_cut(monkeypatch):
    lines = [b": ping\n", b"event: meta\n", b'data: {"route": "hybrid"}\n', b"\n",
             b"event: text\r\n", b'data: {"answer":\r\n', b'data:  "two lines"}\r\n', b"\r\n", b'data: {"plain": 1}\n']
    assert list(events(lines)) == [("meta", {"route": "hybrid"}), ("text", {"answer": "two lines"}), ("message", {"plain": 1})]
    with pytest.raises(ValueError):
        ApiClient("file:///etc/passwd")
    client = ApiClient("http://127.0.0.1:1")
    for cut in (http.client.IncompleteRead(b""), ConnectionResetError(), TimeoutError()):
        monkeypatch.setattr(client, "_open", lambda path, body=None, cut=cut: FakeReply(lines=lines[:4], then=cut))
        got = []
        with pytest.raises(ApiFailed) as error:              # one error type, whatever cut the answer
            for event in client.stream("a question"):
                got.append(event)
        assert got == [("meta", {"route": "hybrid"})] and "stopped answering" in str(error.value)


def test_the_demo_client_sends_only_what_the_api_accepts():
    body = ApiClient._body("  Who knows Kafka?  ", ["", "   ", "x" * 1500] + [f"q{n}" for n in range(12)],
                           ["cand-004", "../etc", "CAND 004", None] + ["cand-001"] * 30, 1)
    assert body["question"] == "Who knows Kafka?" and body["generate"] is True
    assert body["history"] == [f"q{n}" for n in range(2, 12)]            # the last 10, none empty
    assert ApiClient._body("q", ["x" * 1500], [], True)["history"] == ["x" * 1000]
    assert body["previous"] == ["cand-004", "cand-001"]                    # each CV once (a shortlist of 5 is 30 passages)
    AskRequest(**body)                               # the API's own model takes it
    for bad in ("", "   ", "x" * 1001):
        with pytest.raises(ApiFailed):
            ApiClient._body(bad, [], [], True)


def test_the_demo_client_writes_a_file_only_inside_its_folder(tmp_path, monkeypatch):
    folder = tmp_path / "downloads"
    folder.mkdir()
    client = ApiClient("http://127.0.0.1:1")
    asked = []
    for filename, doc_id in (("cand-004.md", "cand-004"), ("../../evil.sh", "../../outside"), ("/etc/passwd", "a/b"),
                             ("x.md\n../y", "cand-009-2023"), (None, "cand-001")):
        monkeypatch.setattr(client, "_open", lambda path, body=None, f=filename: asked.append(path) or FakeReply(b"a CV", f))
        target = client.cv_file("CAND-004", doc_id, folder)
        assert target.parent == folder and target.read_bytes() == b"a CV", (filename, doc_id)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["downloads"]                   # nothing next to the folder
    assert sorted(x.name for x in folder.iterdir()) == ["______outside.sh", "a_b", "cand-001", "cand-004.md", "cand-009-2023"]
    assert asked[1] == "/api/v1/cvs/CAND-004/file?version=..%2F..%2Foutside"             # an id cannot add a path to the URL


def test_the_demo_can_show_what_the_api_answers(api):
    from cv_rag.app import plain, view
    from cv_rag.pipeline import Result
    client, _ = api()
    for path, body in (("/api/v1/ask", FACT), ("/api/v1/ask-agentic", {"question": "Show me Lina Haddad's CV"})):
        result = Result(**client.post(path, json=body, headers=AUTH).json())      # an answer has exactly the fields of a Result
        shown = view(result, [], [], body["question"])
        assert len(shown) == 10 and shown[0][-1]["content"] == result.answer and shown[1] == list(dict.fromkeys(h["doc_id"] for h in result.hits))
    # an answer that is still arriving is shown as plain text: half a link or half a table must not be rendered
    assert plain("**bold** [x](y) <b> # h | t") == r"\*\*bold\*\* \[x\]\(y\) \<b\> \# h \| t"


# ---------------------------------------------------------------- what the review of this phase found, each with its test
def raw_post(app, path, body: bytes, headers: dict) -> tuple[int, dict]:
    """One POST straight into the app, with exactly these headers: what a client library would never send."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": path,
             "raw_path": path.encode(), "query_string": b"", "root_path": "", "scheme": "http", "server": ("testserver", 80),
             "client": ("testclient", 50000), "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]}
    anyio.run(app, scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, json.loads(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))


def begin(holder, body):
    """What the stream endpoint does before the first byte, called directly: (started, the request it belongs to)."""
    request = Request({"type": "http", "method": "POST", "path": "/api/v1/stream", "headers": [],
                       "cv_rag.request_id": uuid.uuid4().hex, "cv_rag.key": HASH})
    return start(AskRequest(**body), request, Response(), holder), request


def free_slots(holder) -> int:
    got = 0
    while holder.slots.acquire(blocking=False):
        got += 1
    for _ in range(got):
        holder.slots.release()
    return got


def test_the_key_is_checked_before_the_body_is_read(api):
    client, holder = api()
    json_type = {"Content-Type": "application/json"}
    for path in POSTS:                               # not even "your JSON is broken" without a key
        assert client.post(path, content=b"{", headers=json_type).status_code == 401, path
        assert client.post(path, content=b"{", headers={**json_type, **AUTH}).status_code == 422, path
    assert client.post("/api/v1/no-such-route", content=b"{}", headers=json_type).status_code == 401      # nor which routes exist
    big = json.dumps({"question": "x" * 40_000}).encode()
    assert client.post("/api/v1/ask", content=big, headers=json_type).status_code == 401                 # the key comes first
    app = client.app
    good = json.dumps(FACT).encode()
    base = {"content-type": "application/json", "x-api-key": KEY}
    # a length the body does not keep to, and a Transfer-Encoding next to a length: what is READ is what counts
    assert raw_post(app, "/api/v1/ask", big, {**base, "content-length": "10"})[0] == 413
    status, reply = raw_post(app, "/api/v1/ask", good, {**base, "content-length": str(len(good)), "transfer-encoding": "chunked"})
    assert (status, reply["error"]["code"]) == (411, "length_required")
    assert raw_post(app, "/api/v1/ask", good, {**base, "content-length": str(len(good))})[0] == 200
    assert raw_post(app, "/api/v1/ask", big, {"content-type": "application/json", "content-length": "10"})[0] == 401


def test_a_route_is_closed_when_the_envelope_did_not_check_a_key(pipeline, indexed):
    database = open_database(indexed, must_exist=True)
    app = create_app(pipeline=pipeline(), database=database, settings=Settings(api_key_hashes=HASH))
    app.user_middleware[0].kwargs["protected"] = "/somewhere-else/"      # an envelope that does not recognise the API's paths
    client = TestClient(app)
    for headers in ({}, AUTH):                       # the routes insist on the check themselves: closed, never open
        assert client.get("/api/v1/candidates", headers=headers).status_code == 401
        assert client.post("/api/v1/ask", json=FACT, headers=headers).status_code == 401
    database.close()


def test_the_key_is_also_checked_behind_a_path_prefix(api):
    client, _ = api()
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)
    path = "/hr/api/v1/candidates"                   # behind a proxy that serves the API under /hr
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "path": path,
             "raw_path": path.encode(), "query_string": b"", "root_path": "/hr", "scheme": "http",
             "server": ("testserver", 80), "client": ("testclient", 50000), "headers": []}
    anyio.run(client.app, dict(scope), receive, send)
    assert next(m["status"] for m in sent if m["type"] == "http.response.start") == 401
    sent.clear()
    anyio.run(client.app, {**scope, "headers": [(b"x-api-key", KEY.encode())]}, receive, send)
    assert next(m["status"] for m in sent if m["type"] == "http.response.start") == 200


def test_a_stream_holds_no_slot_while_a_piece_is_on_its_way(api):
    llm = PiecesLLM("Tamar ", "Klein ", "works ", "in Go [1].")
    client, holder = api(llm=llm)
    started, request = begin(holder, FACT)           # what runs before the first byte
    assert (free_slots(holder), holder.budget.spent) == (2, 1)           # nothing held; the answer call is paid for
    sending = stream(request, started, holder)
    for expected in ("meta", "text", "text"):
        assert next(sending).event == expected
        assert free_slots(holder) == 2               # a client that reads slowly, or not at all, holds nothing
    others = [client.post("/api/v1/search", json=FACT, headers=AUTH).status_code for _ in range(3)]
    assert others == [200, 200, 200]                 # and the server answers everyone else meanwhile
    sending.close()                                  # the client left
    assert (free_slots(holder), holder.budget.spent, llm.calls) == (2, 1, 1)


def test_a_busy_server_says_so_and_charges_nothing(api):
    llm = FakeLLM()
    client, holder = api(llm=llm)
    holder.wait_seconds = 0.05
    started, request = begin(holder, FACT)           # a stream that has begun, before the server became busy
    assert holder.budget.spent == 1
    holder.slots.acquire()
    holder.slots.acquire()                           # both slots are taken by long work
    try:
        for path in POSTS:
            reply = client.post(path, json=FACT, headers=AUTH)
            assert reply.status_code == 503 and reply.json()["error"]["code"] == "busy", path
        assert holder.budget.spent == 1 and llm.calls == []              # six refusals, the agent's included: nothing spent
        got = list(stream(request, started, holder))
        assert [e.event for e in got] == ["meta", "error"] and got[1].data["code"] == "busy"
        assert holder.budget.spent == 0              # the call it had paid for was never made: it came back
        assert client.get("/api/v1/candidates", headers=AUTH).status_code == 200         # the database needs no slot
        for _ in range(8):                           # the queue of waiting requests is full
            holder.waiting.acquire()
        holder.wait_seconds = 30
        began = time.perf_counter()
        assert client.post("/api/v1/search", json=FACT, headers=AUTH).status_code == 503
        assert time.perf_counter() - began < 5       # turned away at once, not after the wait
    finally:
        for _ in range(8):
            holder.waiting.release()
        holder.slots.release()
        holder.slots.release()
    assert client.post("/api/v1/ask", json=FACT, headers=AUTH).status_code == 200 and free_slots(holder) == 2


def test_an_error_does_not_repeat_a_field_name_the_caller_made_up(api):
    client, _ = api()
    made_up = "Lina Haddad <img src=x onerror=alert(1)> 054-555-0199"
    reply = client.post("/api/v1/ask", json={**FACT, made_up: 1, "x" * 5000: 2, "history": ["ok", ""]}, headers=AUTH)
    assert reply.status_code == 422 and "Lina" not in reply.text and "xxxx" not in reply.text and len(reply.text) < 600
    where = sorted(field["where"] for field in reply.json()["error"]["fields"])
    assert where == ["body.(unknown field)", "body.(unknown field)", "body.history.1"]


def test_an_llm_that_writes_nothing_gives_the_passages_whole_or_streamed(api):
    for pieces in (("",), ("  ", "\n"), ()):
        client, _ = api(llm=PiecesLLM(*pieces))
        whole = client.post("/api/v1/ask", json=FACT, headers=AUTH).json()
        done = stream_of(client, FACT)[-1][1]
        assert whole["answer"].startswith("[1] Tamar Klein") and untimed(whole) == untimed(done), pieces


class Through:
    """The demo's client with the in-process test client in place of a socket: the same three calls."""

    def __init__(self, client, folder_seen=None):
        self.client = client

    def _post(self, path, question, history, previous, generate):
        reply = self.client.post(path, json=ApiClient._body(question, history, previous, generate), headers=AUTH)
        if reply.status_code != 200:
            raise ApiFailed(f"The API answered {reply.status_code}: {reply.json()['error']['message']}")
        return reply

    def ask_agentic(self, question, history=(), previous=(), generate=True, seen=None):
        reply = self._post("/api/v1/ask-agentic", question, history, previous, generate)
        ApiClient._seen(reply, seen)
        return reply.json()

    def stream(self, question, history=(), previous=(), generate=True, seen=None):
        reply = self._post("/api/v1/stream", question, history, previous, generate)
        ApiClient._seen(reply, seen)
        yield from events(reply.text.splitlines())

    def chat(self, question, turns=(), conversation=None, seen=None):
        reply = self.client.post("/api/v1/chat", json=ApiClient._chat_body(question, turns, conversation), headers=AUTH)
        if reply.status_code != 200:
            raise ApiFailed(f"The API answered {reply.status_code}: {reply.json()['error']['message']}")
        ApiClient._seen(reply, seen)
        return reply.json()

    def feedback(self, trace_id, score, comment=""):
        reply = self.client.post("/api/v1/feedback", json={"trace_id": trace_id, "score": score, "comment": comment}, headers=AUTH)
        if reply.status_code != 200:
            raise ApiFailed(f"The API answered {reply.status_code}: {reply.json()['error']['message']}")
        return reply.json().get("status") == "recorded"

    def cv_file(self, candidate_id, doc_id, folder):
        reply = self.client.get(f"/api/v1/cvs/{candidate_id}/file", params={"version": doc_id}, headers=AUTH)
        target = folder / f"{doc_id}.md"
        target.write_bytes(reply.content)
        return target


def test_the_demo_in_api_mode_keeps_working_after_a_question_the_api_refuses(api, tmp_path, data_dir):
    from cv_rag.app import respond_remote
    client, _ = api(llm=PiecesLLM("Tamar Klein ", "works in **Go** [1]."))
    remote = Through(client)

    def ask(message, chat, previous=(), agent=False):
        return list(respond_remote(remote, tmp_path, message, chat, list(previous), True, agent, False, []))
    assert all(update == {"__type__": "update"} for update in ask("   ", [])[0])        # Enter in an empty box: nothing happens
    refused = ask("a pasted job post " * 80, [])[-1]                                     # 1440 characters
    chat = refused[0]
    assert "at most 1000 characters" in chat[-1]["content"] and len(chat) == 2
    shown = ask("What does Tamar Klein mainly program in?", chat)                        # the long question is now in the history
    growing = [step[0][-1]["content"] for step in shown[:-1]]
    assert growing[0] == "…" and growing[1] == "Tamar Klein " and "\\*\\*Go\\*\\*" in growing[-1]     # plain text while it arrives
    final = shown[-1]
    assert final[0][-1]["content"] == "Tamar Klein works in **Go** [1]." and final[1] == ["cand-009"]
    assert "Searched for" in final[4] and len(final) == 11
    remembered = final[10]                                                               # the turn the chat would send
    assert [t["question"] for t in remembered] == ["What does Tamar Klein mainly program in?"]
    assert remembered[0]["answer"] == final[0][-1]["content"] and remembered[0]["cited"][0].startswith("cand-009#")
    fetched = ask("Show me Lina Haddad's CV", final[0], final[1], agent=True)[-1]        # through the agent: a whole CV
    assert fetched[9]["visible"] and fetched[9]["value"] == str(tmp_path / "cand-004.md")
    assert (tmp_path / "cand-004.md").read_bytes() == (data_dir / "candidates" / "cand-004.md").read_bytes()
    down = ask("What does Tamar Klein mainly program in?", [], agent=False)              # a normal answer hides the button again
    assert down[-1][9] == {"visible": False, "__type__": "update"}


def test_the_demo_keeps_every_copy_of_a_cv_in_a_folder_of_its_own_run(tmp_path, monkeypatch):
    from cv_rag import app
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("GRADIO_TEMP_DIR", "unset")
    at_exit, signals = [], []
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: at_exit.append((fn, a, k)))
    monkeypatch.setattr(signal, "signal", lambda sig, handler: signals.append(sig))
    dead = tmp_path / "cv_rag_demo_999999_killed"            # left by a run that could not clean up (no such process)
    alive = tmp_path / f"cv_rag_demo_{os.getpid()}_running"  # a demo that is running now
    other = tmp_path / "something_else"
    for folder in (dead, alive, other):
        folder.mkdir()
        (folder / "cand-004.md").write_text("a CV")
    folder = app.private_folder()
    assert not dead.exists() and alive.exists() and other.exists()
    assert os.path.dirname(folder) == str(tmp_path) and os.path.basename(folder).startswith(f"cv_rag_demo_{os.getpid()}_")
    assert os.environ["GRADIO_TEMP_DIR"] == folder           # Gradio's own copies go there too
    assert set(signals) == {signal.SIGTERM, signal.SIGHUP}
    fn, args, kwargs = at_exit[0]
    fn(*args, **kwargs)                                      # what runs when the demo ends
    assert not os.path.exists(folder)
