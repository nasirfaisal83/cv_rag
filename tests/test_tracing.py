"""Tracing: one line per question, and by default no text in it that a person wrote.

The line is made by one function from a fixed list of fields. These tests pin that list, read every line the API
writes for both question sets and look for a question, a name or a CV sentence in it, and check the feedback
endpoint, the file's permissions and the command that shows the lines.
"""
import json
import os
import pathlib
import re
import stat
from datetime import datetime, timezone

import pytest
from apitools import AUTH, FACT, HASH, KEY, PiecesLLM, body_of, stream_of
from fakes import ChatFakeLLM, FailingLLM, FakeLLM, ScriptedLLM
from fastapi.testclient import TestClient

from cv_rag.api.main import create_app
from cv_rag.evaluate import load_questions
from cv_rag.pipeline import ROOT
from cv_rag.services.agents import AgenticRAG
from cv_rag.services.database import open_database
from cv_rag.services.tracing import MARKS, JsonlTracer, NullTracer, filter_fields, make_tracer, new_trace_id, read_traces, record, safe_id
from cv_rag.settings import Settings, get_settings

EVERY_SET = (load_questions()["questions"] + load_questions(ROOT / "eval" / "questions_agent.json")["questions"]
             + load_questions(ROOT / "eval" / "questions_jobs.json")["questions"])
ALWAYS = {"trace_id", "time", "source", "path", "key", "status", "cache", "fingerprint",
          "index_version", "tokens"}         # two numbers since phase 11: the index version, the LLM calls' tokens
BY_DEFAULT = ALWAYS | {"route", "how", "relevance", "refused", "refusal_reason", "filters", "steps", "attempts", "llm_calls",
                       "fallbacks", "timings", "question_chars", "answer_chars", "hits"}
ONLY_WHEN_FULL = {"question", "query", "answer", "steps_full"}


def lines_in(folder) -> list[dict]:
    return [json.loads(text) for path in sorted(folder.glob("2*.jsonl")) for text in path.read_text().splitlines()]


# ---------------------------------------------------------------- the line
def test_a_line_has_a_fixed_list_of_fields_and_none_is_text_a_person_wrote(pipeline):
    p = pipeline(llm=FakeLLM())
    r = p.ask("What does Tamar Klein mainly program in?")
    line = record(r, trace_id="a" * 32, source="cli", path="ask", key=HASH, cache="miss", fingerprint=p.fingerprint)
    assert set(line) == BY_DEFAULT
    assert line["key"] == HASH[:12] and line["question_chars"] == len(r.question) and line["answer_chars"] == len(r.answer)
    assert line["hits"] == [{"doc_id": h["doc_id"], "section": h["section"], "rank": h["rank"], "score": h["score"]} for h in r.hits]
    written = json.dumps(line)
    assert "Tamar" not in written and "program" not in written and "Fake answer" not in written
    assert all(h["text"][:40] not in written for h in r.hits)
    full = record(r, trace_id="a" * 32, source="cli", path="ask", content="full")
    assert set(full) == BY_DEFAULT | ONLY_WHEN_FULL and full["question"] == r.question and full["answer"] == r.answer
    failed = record(None, trace_id="b" * 32, source="api", path="ask", status="llm_unavailable")       # a question with no result
    assert set(failed) == ALWAYS and failed["status"] == "llm_unavailable" and failed["key"] is None
    assert (line["index_version"], line["tokens"]) == (None, {})                         # not given: said so, never guessed
    counted = record(r, trace_id="c" * 32, source="cli", path="ask", index_version=p.version)
    assert counted["index_version"] == p.version and isinstance(p.version, int)


def test_the_agents_steps_are_kept_by_name_only_and_each_has_its_time(pipeline, indexed):
    llm = ScriptedLLM('{"scope": 95, "kind": "fact"}', '{"query": "candidates with a private pilot licence certificate"}')
    database = open_database(indexed, must_exist=True)
    r = AgenticRAG(pipeline(llm=llm), database).ask("Zeppelin astronaut pilot?")
    database.close()
    assert any("search again with" in step for step in r.steps)          # a full step line repeats the question in other words
    line = record(r, trace_id=new_trace_id(), source="cli", path="agent")
    assert line["steps"] == ["guardrail", "retrieve #1", "grade", "rewrite", "retrieve #2", "grade", "refuse"]
    assert "pilot licence" not in json.dumps(line) and "Zeppelin" not in json.dumps(line)
    assert record(r, trace_id=new_trace_id(), source="cli", path="agent", content="full")["steps_full"] == r.steps
    steps = {name: ms for name, ms in r.timings.items() if name.startswith("step_")}
    assert set(steps) == {"step_guardrail_ms", "step_retrieve_ms", "step_grade_documents_ms", "step_rewrite_query_ms", "step_refuse_ms"}
    assert all(isinstance(ms, int) and ms >= 0 for ms in steps.values()) and sum(steps.values()) <= r.timings["total_ms"] + 5


def test_the_filters_are_separate_fields_equal_to_the_filters_that_were_used(pipeline):
    p = pipeline()
    seen = set()
    for item in EVERY_SET:
        body = body_of(p, item)
        prepared = p.prepare(body["question"], body["history"], body["previous"])
        got = filter_fields(p.answer(prepared, p.search(prepared), generate=False))
        used = prepared.filters
        assert got == {"current_only": bool(used and used.current_only), "city": used.city if used else None,
                       "min_years": used.min_years if used else None, "scope_size": len(prepared.scope),
                       "excluded": len(used.excluded()) if used else 0}, item["id"]
        seen.add((got["city"], got["min_years"], got["scope_size"] > 0))
    assert ("Haifa", 5, False) in seen and any(scope for _, _, scope in seen)        # the set really has a city, years and a scope


# ---------------------------------------------------------------- the file
def test_lines_go_to_a_file_per_day_that_only_its_owner_can_read(tmp_path, pipeline):
    now = [datetime(2026, 11, 13, 23, 59, 58, tzinfo=timezone.utc)]
    tracer = JsonlTracer(tmp_path / "traces", clock=lambda: now[0])
    r = pipeline().ask("Which candidates know Kubernetes?", generate=False)
    tracer.trace(r, trace_id="1" * 32, source="cli", path="ask")
    tracer.trace(r, trace_id="2" * 32, source="demo", path="agent", key=HASH)
    now[0] = datetime(2026, 11, 14, 0, 0, 3, tzinfo=timezone.utc)
    tracer.trace(None, trace_id="3" * 32, source="api", path="stream", status="busy")
    tracer.feedback("2" * 32, HASH, 1, "right")
    folder = tmp_path / "traces"
    assert sorted(path.name for path in folder.iterdir()) == ["2026-11-13.jsonl", "2026-11-14.jsonl", "feedback.jsonl"]
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in folder.iterdir())
    with (folder / "2026-11-14.jsonl").open("ab") as file:               # what a full disk or a killed process leaves behind
        file.write(b'not json\n123\n["a list"]\n{"trace_id": "cut in the middle of a letter \xc3\n')
    assert [x["trace_id"][0] for x in read_traces(folder)] == ["1", "2", "3"]         # oldest first, across days; feedback is not a trace
    assert [x["trace_id"][0] for x in read_traces(folder, last=2)] == ["2", "3"]
    assert (tracer.owner("1" * 32), tracer.owner("2" * 32), tracer.owner("9" * 32)) == ("", HASH, None)


def test_a_trace_that_cannot_be_written_never_fails_the_question(tmp_path, api):
    blocked = tmp_path / "a file where the folder should be"
    blocked.write_text("")
    tracer = JsonlTracer(blocked)
    client, _ = api(tracer=tracer)
    for _ in range(3):
        assert client.post("/api/v1/ask", json=FACT, headers=AUTH).status_code == 200
    assert tracer.failed == 3


def test_tracing_is_off_unless_asked_for(tmp_path):
    assert isinstance(make_tracer(Settings()), NullTracer) and not NullTracer().on
    ids = make_tracer(Settings(trace="jsonl", trace_dir=str(tmp_path)))
    full = make_tracer(Settings(trace="jsonl", trace_dir=str(tmp_path), trace_content="full"))
    assert (ids.on, ids.content, full.content, ids.folder) == (True, "ids", "full", tmp_path)
    NullTracer().trace(None, trace_id="a" * 32, source="cli", path="ask")
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- through the API
def test_no_question_no_name_and_no_cv_sentence_in_any_trace_of_every_question_set(api, tmp_path):
    tracer = JsonlTracer(tmp_path)
    client, holder = api(llm=ChatFakeLLM(), tracer=tracer, api_rate_per_minute=1000)  # 32 questions × 5 paths: over 120 a minute
    p, sent = holder.pipeline, {}
    for item in EVERY_SET:
        body = body_of(p, item)
        chat = {"question": item["question"], "turns": [{"question": h, "answer": "", "cited": []} for h in item.get("history", [])]}
        for path in ("/api/v1/search", "/api/v1/ask", "/api/v1/ask-agentic", "/api/v1/stream", "/api/v1/chat"):
            reply = client.post(path, json=chat if path.endswith("chat") else body, headers=AUTH)
            assert reply.status_code == 200, (item["id"], path)
            sent[reply.headers["x-request-id"]] = path
    lines = lines_in(tmp_path)
    assert {x["trace_id"]: x["path"] for x in lines} == {rid: {"/api/v1/ask-agentic": "agent"}.get(path, path.rsplit("/", 1)[1])
                                                         for rid, path in sent.items()}        # one line per request, under its own id
    assert all(set(x) == BY_DEFAULT and x["source"] == "api" and x["key"] == HASH[:12] and x["status"] == "ok" for x in lines)
    written = (tmp_path / lines[0]["time"][:10]).with_suffix(".jsonl").read_text()
    for item in EVERY_SET:                           # what was asked
        for question in [item["question"], *item.get("history", [])]:
            assert question not in written, item["id"]
    names = [c.name for c in holder.database.list_candidates()]
    assert len(names) == 20 and not [name for name in names if name in written]                  # who it was about
    sentences = {s.strip() for c in p.chunks for s in re.split(r"(?<=[.!?])\s+|\n+", c["text"]) if len(s.strip()) >= 25}
    assert len(sentences) > 200 and not [s for s in sentences if s in written]                   # what the CVs say
    assert "Fake answer" not in written and "From the CVs" not in written                         # what was answered
    assert KEY not in written and HASH not in written                                              # the key
    assert {x["route"] for x in lines} >= {"graph", "hybrid", "cv", "match", "chat"} and any(x["steps"] for x in lines)
    assert {s for x in lines if x["path"] == "chat" for s in x["steps"]} <= {"search_cvs"}       # a tool's name, never its words


def test_a_failed_question_and_a_cache_hit_are_traced_as_such(api, tmp_path):
    from cv_rag.services.cache import MemoryCache
    client, _ = api(llm=FailingLLM(), tracer=JsonlTracer(tmp_path), cache=MemoryCache())
    assert client.post("/api/v1/ask", json=FACT, headers=AUTH).status_code == 503
    assert [name for name, _ in stream_of(client, FACT)] == ["meta", "error"]
    unfair = {"question": "Which candidates are under 30 years old?"}
    assert client.post("/api/v1/ask", json=unfair, headers=AUTH).json()["refusal_reason"] == "policy"
    assert client.post("/api/v1/ask", json=unfair, headers=AUTH).headers["x-cache"] == "hit"
    assert client.post("/api/v1/ask", json={}, headers=AUTH).status_code == 422          # not a question at all: no line
    got = [(x["path"], x["status"], x["cache"], x.get("refusal_reason")) for x in lines_in(tmp_path)]
    assert got == [("ask", "llm_unavailable", "miss", None), ("stream", "llm_unavailable", "miss", None),
                   ("ask", "ok", "miss", "policy"), ("ask", "ok", "hit", "policy")]
    assert "fake endpoint" not in json.dumps(lines_in(tmp_path))                          # a fixed word, never the exception's text


def test_with_content_full_the_question_and_the_answer_are_kept_and_never_the_passages(api, tmp_path):
    client, holder = api(llm=FakeLLM(), tracer=JsonlTracer(tmp_path, "full"))
    reply = client.post("/api/v1/ask", json=FACT, headers=AUTH).json()
    line = lines_in(tmp_path)[0]
    assert (line["question"], line["answer"], line["query"]) == (FACT["question"], reply["answer"], reply["query"])
    assert all(h["text"][:40] not in json.dumps(line) for h in reply["hits"])


# ---------------------------------------------------------------- feedback
def test_only_the_key_that_asked_can_mark_the_answer(pipeline, indexed, tmp_path):
    import hashlib
    database = open_database(indexed, must_exist=True)
    other = {"X-API-Key": "a second key"}
    settings = Settings(api_key_hashes=f"{HASH},{hashlib.sha256(b'a second key').hexdigest()}")
    client = TestClient(create_app(pipeline=pipeline(), database=database, settings=settings, tracer=JsonlTracer(tmp_path)))
    asked = client.post("/api/v1/search", json=FACT, headers=AUTH).headers["x-request-id"]
    mark = {"trace_id": asked, "score": 1, "comment": "right"}
    assert client.post("/api/v1/feedback", json=mark).status_code == 401
    assert client.post("/api/v1/feedback", json=mark, headers=other).status_code == 404          # not this key's question
    assert client.post("/api/v1/feedback", json={**mark, "trace_id": "f" * 32}, headers=AUTH).status_code == 404
    for bad in ({**mark, "score": 2}, {**mark, "comment": "x" * 501}, {**mark, "trace_id": "../x"}, {**mark, "extra": 1},
                {"score": 1}):
        assert client.post("/api/v1/feedback", json=bad, headers=AUTH).status_code == 422, bad
    assert client.post("/api/v1/feedback", json=mark, headers=AUTH).json() == {"status": "recorded"}
    assert client.post("/api/v1/feedback", json={"trace_id": asked, "score": -1}, headers=AUTH).status_code == 200
    kept = [json.loads(text) for text in (tmp_path / "feedback.jsonl").read_text().splitlines()]
    assert [(x["trace_id"], x["score"], x["comment"], x["key"]) for x in kept] == [(asked, 1, "right", HASH[:12]), (asked, -1, "", HASH[:12])]
    database.close()


def test_there_is_no_feedback_endpoint_while_tracing_is_off(api):
    client, _ = api()
    reply = client.post("/api/v1/feedback", json={"trace_id": "a" * 32, "score": 1}, headers=AUTH)
    assert reply.status_code == 404 and reply.json()["error"]["code"] == "http_404"
    assert "/api/v1/feedback" not in client.get("/openapi.json").json()["paths"]


# ---------------------------------------------------------------- the command that shows them
def test_the_traces_command_shows_the_last_questions(tmp_path, pipeline, capsys, monkeypatch):
    from cv_rag import __main__ as cli
    main = cli.main
    monkeypatch.setattr(cli.console, "width", 200)   # a terminal wide enough for the table
    monkeypatch.setenv("CV_RAG_TRACE_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        main(["traces"])
        assert "No traces" in capsys.readouterr().out
        tracer, p = JsonlTracer(tmp_path), pipeline(llm=FakeLLM())
        tracer.trace(p.ask("Which candidates know Kubernetes?"), trace_id="1" * 32, source="cli", path="ask")
        tracer.trace(p.ask("Zeppelin astronaut?"), trace_id="2" * 32, source="demo", path="ask", cache="miss")
        tracer.trace(None, trace_id="3" * 32, source="api", path="agent", status="busy")
        main(["traces", "--last", "2", "--json"])
        printed = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
        assert [x["trace_id"][0] for x in printed] == ["2", "3"]
        main(["traces"])
        out = capsys.readouterr().out
        assert "graph" in out and "low_relevance" in out and "busy" in out and "cand-003" in out
        assert "Kubernetes" not in out               # the default trace has no question to show
    finally:
        get_settings.cache_clear()


def test_the_trace_folder_is_not_in_git(tmp_path):
    assert "traces/" in (ROOT / ".gitignore").read_text().split()
    assert os.path.basename(str(JsonlTracer().folder)) == "traces" and JsonlTracer().folder.parent == ROOT


# ---------------------------------------------------------------- what the review of this phase found, each with its test
def test_a_file_named_after_a_person_and_a_heading_that_is_a_sentence_stay_out_of_the_line(pipeline):
    r = pipeline().ask("Which candidates know Kubernetes?", generate=False)
    r.hits[0] = {**r.hits[0], "doc_id": "Dana Katz", "section": "Senior Engineer, Orbit Labs (2019-2024), left after a dispute"}
    line = record(r, trace_id="a" * 32, source="api", path="ask")
    assert line["hits"][0]["doc_id"] == safe_id("Dana Katz") and line["hits"][0]["doc_id"].startswith("doc:")
    assert safe_id("cand-009-2023") == "cand-009-2023" and safe_id("job-be-02") == "job-be-02"      # ids, as they are
    assert safe_id("lina-haddad").startswith("doc:") and safe_id("dana").startswith("doc:")         # a file named after a person
    assert line["hits"][0]["section"] == "(other)" and "Dana" not in json.dumps(line) and "Orbit" not in json.dumps(line)
    assert line["hits"][1]["doc_id"] == r.hits[1]["doc_id"] and line["hits"][1]["section"] == r.hits[1]["section"]      # ids and usual headings stay
    full = record(r, trace_id="a" * 32, source="api", path="ask", content="full")
    assert full["hits"][0]["doc_id"] == "Dana Katz"          # asked for in full: as it is


def test_a_folder_and_files_that_were_already_there_become_owner_only(tmp_path, pipeline):
    folder = tmp_path / "traces"
    folder.mkdir(mode=0o755)
    today = f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
    for name in (today, "feedback.jsonl"):
        (folder / name).write_text("")
        os.chmod(folder / name, 0o644)
    tracer = JsonlTracer(folder)
    tracer.trace(pipeline().ask("Which candidates know Kubernetes?", generate=False), trace_id="1" * 32, source="cli", path="ask")
    assert tracer.feedback("1" * 32, None, 1)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert all(stat.S_IMODE((folder / name).stat().st_mode) == 0o600 for name in (today, "feedback.jsonl"))
    assert JsonlTracer("~/somewhere").folder == pathlib.Path.home() / "somewhere"        # "~" is the home folder, not a folder named "~"


def test_every_stream_leaves_exactly_one_line_also_when_the_client_leaves(api, tmp_path):
    from cv_rag.services.cache import MemoryCache
    from test_api import begin, free_slots, stream
    client, holder = api(llm=PiecesLLM("Tamar ", "Klein ", "works in Go [1]."), tracer=JsonlTracer(tmp_path), cache=MemoryCache())
    started, request = begin(holder, FACT)
    sending = stream(request, started, holder)
    assert [next(sending).event for _ in range(2)] == ["meta", "text"]
    sending.close()                                  # the client left in the middle of the answer
    started, request = begin(holder, FACT)           # a whole one: "done" is the last thing, no slot is asked for after it
    holder.wait_seconds = 0.05
    got = []
    for event in stream(request, started, holder):
        got.append(event.event)
        if event.event == "done":                    # the server becomes busy the moment the answer is whole
            holder.slots.acquire()
            holder.slots.acquire()
    holder.slots.release()
    holder.slots.release()
    assert got == ["meta", "text", "text", "text", "done"] and free_slots(holder) == 2
    started, request = begin(holder, FACT)           # the same question again: from the cache, and the client leaves at once
    hit = stream(request, started, holder)
    next(hit)
    hit.close()
    lines = lines_in(tmp_path)
    assert [(x["status"], x["cache"]) for x in lines] == [("client_left", "miss"), ("ok", "miss"), ("ok", "hit")]
    assert len({x["trace_id"] for x in lines}) == 3
    assert (lines[1]["llm_calls"], lines[2]["llm_calls"]) == (0, 0)


def test_a_hit_is_not_counted_as_llm_calls_again(pipeline, indexed):
    llm = ScriptedLLM('{"scope": 95, "kind": "fact"}', "Tamar Klein works in Go [1].")
    database = open_database(indexed, must_exist=True)
    r = AgenticRAG(pipeline(llm=llm), database).ask(FACT["question"])
    database.close()
    about = dict(trace_id="a" * 32, source="api", path="agent")
    assert (r.llm_calls, record(r, cache="miss", **about)["llm_calls"], record(r, cache="hit", **about)["llm_calls"]) == (2, 2, 0)
    assert record(r, cache="hit", **about)["steps"] == record(r, cache="miss", **about)["steps"]      # the path it took is still told


def test_feedback_is_bounded_and_never_says_recorded_when_it_was_not(api, tmp_path):
    client, holder = api(tracer=JsonlTracer(tmp_path))
    asked = client.post("/api/v1/search", json=FACT, headers=AUTH).headers["x-request-id"]
    mark = {"trace_id": asked, "score": 1, "comment": "é" * 500}
    codes = [client.post("/api/v1/feedback", json=mark, headers=AUTH).status_code for _ in range(MARKS + 3)]
    assert codes == [200] * MARKS + [429] * 3 and len((tmp_path / "feedback.jsonl").read_text().splitlines()) == MARKS
    bad = client.post("/api/v1/feedback", json={"trace_id": "x", "score": 7, "comment": 3}, headers=AUTH).json()["error"]["fields"]
    assert sorted(field["where"] for field in bad) == ["body.comment", "body.score", "body.trace_id"]      # an error names the field
    blocked = tmp_path / "a file where the folder should be"
    blocked.write_text("")
    client, _ = api(tracer=JsonlTracer(blocked))
    asked = client.post("/api/v1/search", json=FACT, headers=AUTH).headers["x-request-id"]
    reply = client.post("/api/v1/feedback", json={"trace_id": asked, "score": 1}, headers=AUTH)
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "not_recorded"


def test_the_traces_command_cannot_be_used_to_draw_on_the_readers_terminal(tmp_path, pipeline, capsys, monkeypatch):
    from cv_rag import __main__ as cli
    monkeypatch.setattr(cli.console, "width", 200)
    monkeypatch.setenv("CV_RAG_TRACE_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        r = pipeline().ask("\x1b]0;OWNED\x07\x1b[2J\x1b[1;1H[red]Who knows Kafka?[/red]", generate=False)
        JsonlTracer(tmp_path, "full").trace(r, trace_id="1" * 32, source="api", path="search")
        cli.main(["traces"])
        out = capsys.readouterr().out
        assert "\x1b" not in out and "\x07" not in out and "Who knows Kafka?" in out and "[red]" in out
    finally:
        get_settings.cache_clear()
