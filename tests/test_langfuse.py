"""Langfuse: every question as a timeline, and nothing in it that should not be there.

No Langfuse is needed: `Net` stands in for the network and keeps every request, so a test can read exactly what would
have left the process. The LLM is the REAL OpenAI client with only its HTTP call replaced (fakes.OverHTTP): the other
fakes replace the client itself, and then no LLM call would ever be reported, and these tests would prove nothing.

What is checked: the timeline's four rules (timeline.py); that one function builds what is sent; that by default no
question, name, CV sentence or key is in anything sent, on every path and every question set; that full content goes
to this machine only; that Langfuse being down never costs an answer; the key in no error; sessions and scores; and
that a trace with content is written down before it is sent and deleted when its index version goes.
"""
import io
import json
import logging
import re
import stat
import threading
import urllib.error

import pytest
from apitools import AUTH, FACT, HASH, KEY, LIST, body_of, stream_of
from fakes import ChatFakeLLM, FailingLLM, FakeLLM, OverHTTP, ScriptedLLM

from cv_rag import timeline
from cv_rag.evaluate import load_questions
from cv_rag.models import LLMUnavailable
from cv_rag.pipeline import ROOT
from cv_rag.services import langfuse as lf
from cv_rag.services.agents import AgenticRAG
from cv_rag.services.chat import ChatAgent
from cv_rag.services.database import open_database
from cv_rag.services.langfuse import LangfuseAPI, LangfuseFailed, LangfuseRefused, LangfuseTracer, Sender, payload
from cv_rag.services.tracing import JsonlTracer, NullTracer, Tracers, make_tracer, record, traced
from cv_rag.settings import SecretMissing, Settings
from cv_rag.timeline import Timeline

PUBLIC, SECRET = "pk-lf-the-public-key-of-the-tests", "sk-lf-the-secret-key-of-the-tests"
EVERY_SET = (load_questions()["questions"] + load_questions(ROOT / "eval" / "questions_agent.json")["questions"]
             + load_questions(ROOT / "eval" / "questions_jobs.json")["questions"])


class Net:
    """Stands in for the network to Langfuse: keeps each request, answers {} unless told otherwise.
    `replies`: answers for the first requests (a dict, or an exception to raise); `always`: the answer to every one."""

    def __init__(self, *replies, always=None):
        self.requests, self.replies, self.always = [], list(replies), always

    def __call__(self, request, timeout=None):
        self.requests.append({"method": request.get_method(), "url": request.full_url, "body": request.data or b"",
                              "headers": {k.lower(): v for k, v in request.header_items()}, "timeout": timeout})
        reply = self.always if self.always is not None else (self.replies.pop(0) if self.replies else {})
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    def traces(self) -> list[list[dict]]:
        """The spans of every trace that was sent, one list per request."""
        return [json.loads(r["body"])["resourceSpans"][0]["scopeSpans"][0]["spans"] for r in self.requests
                if r["url"].endswith(lf.OTEL)]

    def to(self, path: str) -> list[dict]:
        return [dict(r, json=json.loads(r["body"])) for r in self.requests if r["url"].split("?")[0].endswith(path)]

    def everything(self) -> str:
        """Every body and every address that left, as one text."""
        return "\n".join(r["url"] + "\n" + r["body"].decode() for r in self.requests)


def tracer_to(net, content="ids", folder=None, url="http://127.0.0.1:3000", index_dir="", **sender) -> LangfuseTracer:
    return LangfuseTracer(LangfuseAPI(url, PUBLIC, SECRET, opener=net), content, folder, index_dir=index_dir,
                          sender=Sender(**sender) if sender else None)


def facts(span: dict) -> dict:
    """A span's attributes as a plain dict."""
    out = {}
    for item in span["attributes"]:
        value = item["value"]
        kind, inner = next(iter(value.items()))
        out[item["key"]] = ([v["stringValue"] for v in inner["values"]] if kind == "arrayValue"
                            else int(inner) if kind == "intValue" else inner)
    return out


def tree(spans: list[dict]) -> dict:
    """span name → the name of the span it lies inside (None for the question itself). Names repeat: the last wins."""
    by_id = {s["spanId"]: s for s in spans}
    return {s["name"]: by_id[s["parentSpanId"]]["name"] if s.get("parentSpanId") else None for s in spans}


def chain(spans: list[dict], span: dict) -> list[str]:
    """The names of the spans a span lies inside, innermost first."""
    by_id, out = {s["spanId"]: s for s in spans}, []
    while span.get("parentSpanId"):
        span = by_id[span["parentSpanId"]]
        out.append(span["name"])
    return out


# ---------------------------------------------------------------- the timeline and its four rules
def test_a_timeline_keeps_text_only_when_it_was_made_for_it_and_nothing_after_it_is_sealed():
    plain, full = Timeline(), Timeline(full=True)
    for watch in (plain, full):
        with watch.active():
            with timeline.span("tool", "search_cvs") as note:
                note["text"] = {"input": {"query": "Tamar Klein"}, "output": "her CV"}
            call = timeline.llm_call("chat", "gpt-4o-mini")
            call.close("ok", {"prompt_tokens": 12, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 5}},
                       "stop", asked=[{"role": "user", "content": "Tamar Klein"}], reply="Go")
            call.close("unavailable")                               # closed once: the second time changes nothing
    assert [(e.kind, e.name, e.text) for e in plain.seal()] == [("tool", "search_cvs", None), ("llm", "chat", None)]   # rule 4
    assert [e.text for e in full.seal()] == [{"input": {"query": "Tamar Klein"}, "output": "her CV"},
                                             {"input": [{"role": "user", "content": "Tamar Klein"}], "output": "Go"}]
    assert plain.events[1].facts == {"model": "gpt-4o-mini", "status": "ok", "tokens_in": 12, "tokens_out": 3,
                                     "tokens_cached": 5, "finish": "stop"}
    assert plain.tokens() == {"input": 12, "output": 3} and Timeline().tokens() == {}
    plain.add("step", "late", 0)                                    # rule 3: sealed
    assert len(plain.events) == 2
    nested = Timeline()
    nested.add("llm", "inner", 5, 9)                                # reported when they END: the inner one first
    nested.add("step", "outer", 5, 20)
    nested.add("step", "first", 1, 3)
    assert [e.name for e in nested.seal()] == ["first", "outer", "inner"]      # in the order they started; the longer one outside
    assert lf.parents(nested.seal()) == [None, None, 1]
    assert timeline.current() is None                               # rule 1: reset when the block ended
    with timeline.span("step", "nobody listens") as note:           # no timeline: every reporter does nothing
        assert note is None
    assert timeline.llm_call("chat", "m") is None
    with timeline.watching(None) as nothing:
        assert nothing is None and timeline.current() is None


def test_what_a_server_sends_as_usage_becomes_numbers_under_fixed_names_and_nothing_else():
    assert timeline.usage_facts({"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}) == {"tokens_in": 9, "tokens_out": 2}
    assert timeline.usage_facts({"prompt_tokens": "Tamar Klein"}) == {} and timeline.usage_facts(None) == {}
    assert timeline.usage_facts({"prompt_tokens": True, "completion_tokens": 2}) == {}
    odd = timeline.usage_facts({"prompt_tokens": 9, "completion_tokens": "many", "note": "Tamar Klein",
                                "prompt_tokens_details": {"cached_tokens": 50}})
    assert odd == {"tokens_in": 9, "tokens_out": 0, "tokens_cached": 9}             # never more cached than were read
    call = timeline.Call(Timeline(), "chat", "m")
    call.close("ok", None, "a reason the server made up: Tamar Klein", tool_calls=2, note="Tamar Klein")
    assert call.timeline.events[0].facts == {"model": "m", "status": "ok", "finish": "other", "tool_calls": 2}


def test_a_reporter_keeps_the_timeline_it_started_under_so_a_stream_closed_elsewhere_still_reports():
    llm = OverHTTP(FakeLLM())
    watch = Timeline()
    with watch.active():
        pieces = llm.stream("system", "Question: What does Tamar Klein program in?")
        first = next(pieces)                                        # the call starts here, under the timeline
    assert first and timeline.current() is None
    pieces.close()                                                  # … and is closed here, outside it (rule 2)
    (event,) = watch.seal()
    assert (event.kind, event.name, event.facts["status"]) == ("llm", "stream", "closed") and "tokens_in" not in event.facts


def test_the_openai_client_reports_every_call_with_its_tokens_also_one_that_failed():
    llm, watch = OverHTTP(FakeLLM()), Timeline(full=True)
    with watch.active():
        llm.chat("system", "Question: one?")
        list(llm.stream("system", "Question: two?"))
        assert OverHTTP(FailingLLM()).structured("system", "user", dict) == (None, "llm_unavailable")
        with pytest.raises(LLMUnavailable):
            list(OverHTTP(FailingLLM()).stream("system", "user"))
    events = watch.seal()
    assert [(e.name, e.facts["status"]) for e in events] == [("chat", "ok"), ("stream", "ok"), ("chat", "unavailable"),
                                                             ("stream", "unavailable")]
    assert events[0].facts == {"model": "gpt-4o-mini", "status": "ok", "tokens_in": 101, "tokens_out": 7, "tokens_cached": 3,
                               "finish": "stop"}
    assert events[1].facts["tokens_in"] == 102 and llm.sent[1]["stream_options"] == {"include_usage": True}
    assert events[1].text["output"].startswith("Fake answer") and events[0].text["input"][1]["content"] == "Question: one?"
    assert "tokens_in" not in events[2].facts and events[2].text["output"] is None       # it failed: asked, and nothing came
    assert [m["role"] for m in events[2].text["input"]] == ["system", "user"] and events[2].text["input"][1]["content"] == "user"
    assert events[2].text["input"][0]["content"].startswith("system")
    silent = OverHTTP(FakeLLM(), usage=False)                       # a server that counts nothing: the same answers
    with Timeline().active() as quiet:
        assert silent.chat("s", "Question: one?") == llm.inner.chat("s", "Question: one?")
        assert "".join(silent.stream("s", "Question: one?")).strip() == llm.inner.chat("s", "Question: one?")
    assert all("tokens_in" not in e.facts and e.facts["status"] == "ok" for e in quiet.seal())


def test_a_stream_asks_for_its_tokens_only_while_a_timeline_listens_and_never_again_after_a_400():
    llm = OverHTTP(FakeLLM())
    whole = "".join(llm.stream("s", "Question: one?"))              # tracing off: the request is what it always was
    assert "stream_options" not in llm.sent[0] and whole.startswith("Fake answer")
    old = OverHTTP(FakeLLM(), refuses_stream_options=True)
    with Timeline().active() as watch:
        assert "".join(old.stream("s", "Question: one?")) == whole  # refused with 400, asked again without: the answer is there
        assert "".join(old.stream("s", "Question: two?")).startswith("Fake answer")
    assert ["stream_options" in sent for sent in old.sent] == [True, False, False]       # … and it is never asked again
    assert [e.facts["status"] for e in watch.seal()] == ["ok", "ok"] and old.usage_in_streams is False
    strict = OverHTTP(FakeLLM(), refuses_stream_options=422)        # a server that says it with another 4xx: the same
    with Timeline().active():
        assert "".join(strict.stream("s", "Question: one?")) == whole and strict.usage_in_streams is False
    for status in (401, 429, 500):                                  # a wrong key, a rate limit, a broken server: not asked twice,
        locked = OverHTTP(FakeLLM(), refuses_stream_options=status)  # and nothing is concluded about the server
        with Timeline().active(), pytest.raises(LLMUnavailable):
            list(locked.stream("s", "Question: one?"))
        assert locked.requests == 1 and locked.usage_in_streams is True
    broken = OverHTTP(FailingLLM())                                 # any other failure is not asked twice
    with Timeline().active(), pytest.raises(LLMUnavailable):
        list(broken.stream("s", "u"))
    assert broken.requests == 1 and broken.usage_in_streams is True


def test_the_rule_agent_reports_each_step_and_each_llm_call_once_nested_in_time(pipeline, indexed):
    llm = OverHTTP(ScriptedLLM('{"scope": 95, "kind": "fact"}', "Tamar Klein works in Go [1]."))
    database = open_database(indexed, must_exist=True)
    try:
        agent, watch = AgenticRAG(pipeline(llm=llm), database), Timeline()
        with watch.active():
            r = agent.ask(FACT["question"])
    finally:
        database.close()
    events = watch.seal()
    spans = payload(record(r, trace_id="a" * 32, source="cli", path="agent", timeline=watch), events, watch.began, watch.began + 10 ** 9)
    spans = spans["resourceSpans"][0]["scopeSpans"][0]["spans"]
    calls = [s for s in spans if s["name"].startswith("llm.")]
    assert len(calls) == llm.requests == r.llm_calls == 2
    assert chain(spans, calls[0]) == ["guardrail", "agent"]                              # the proposal, inside its step
    assert chain(spans, calls[1]) == ["answer", "generate_answer", "agent"]              # the answer: pipeline step inside graph step
    steps = [s["name"] for s in spans if facts(s)["langfuse.observation.type"] == "span"]
    assert steps[0] == "agent" and {"prepare", "guardrail", "retrieve", "search", "generate_answer", "answer"} <= set(steps)
    assert all(s["traceId"] == "a" * 32 and int(s["startTimeUnixNano"]) <= int(s["endTimeUnixNano"]) for s in spans)
    assert len({s["spanId"] for s in spans}) == len(spans) == len(events) + 1


def test_the_chat_agent_reports_each_round_each_tool_and_each_llm_call(pipeline, indexed):
    llm = OverHTTP(ChatFakeLLM())
    database = open_database(indexed, must_exist=True)
    try:
        agent, watch = ChatAgent(pipeline(llm=llm), database), Timeline(full=True)
        with watch.active():
            r = agent.ask(FACT["question"])
    finally:
        database.close()
    events = watch.seal()
    assert r.route == "chat" and r.llm_calls == llm.requests == 2
    assert [e.name for e in events if e.kind in ("llm", "tool")] == ["chat_tools", "search_cvs", "chat_tools"]
    spans = payload(record(r, trace_id="b" * 32, source="cli", path="chat", content="full", timeline=watch), events, watch.began,
                    watch.began + 10 ** 9)["resourceSpans"][0]["scopeSpans"][0]["spans"]
    calls = [s for s in spans if s["name"] == "llm.chat_tools"]
    tool = next(s for s in spans if s["name"] == "search_cvs")
    assert [chain(spans, c) for c in calls] == [["think", "chat"]] * 2 and chain(spans, tool) == ["act", "chat"]
    assert facts(tool)["langfuse.observation.type"] == "tool" and [s["name"] for s in spans].count("finish") == 1
    assert chain(spans, next(s for s in spans if s["name"] == "search")) == ["search_cvs", "act", "chat"]     # the pipeline, inside the tool
    first = facts(calls[0])
    assert first["langfuse.observation.type"] == "generation" and first["langfuse.observation.model.name"] == "gpt-4o-mini"
    assert json.loads(first["langfuse.observation.usage_details"]) == {"input": 98, "output": 7, "input_cached_tokens": 3}
    assert first["langfuse.observation.metadata.tool_calls"] == 1 and first["langfuse.observation.metadata.finish"] == "tool_calls"
    asked = json.loads(first["langfuse.observation.input"])                                 # full content: what the LLM was shown
    assert asked[-1] == {"role": "user", "content": FACT["question"]} and asked[0]["role"] == "system"
    assert json.loads(facts(tool)["langfuse.observation.input"])["query"] == FACT["question"]
    assert "Tamar Klein" in facts(tool)["langfuse.observation.output"]                      # the passages the tool gave
    assert json.loads(facts(spans[0])["langfuse.observation.input"]) == {"question": FACT["question"]}
    assert facts(spans[0])["langfuse.observation.output"] == r.answer


# ---------------------------------------------------------------- what is sent
def test_one_question_is_one_trace_the_question_outermost_and_the_trace_facts_on_every_span(pipeline):
    p, watch = pipeline(llm=OverHTTP(FakeLLM())), Timeline()
    with watch.active():
        r = p.ask(FACT["question"])
    line = record(r, trace_id="c" * 32, source="api", path="ask", key=HASH, cache="miss", fingerprint=p.fingerprint,
                  index_version=p.version, timeline=watch)
    body = payload(line, watch.seal(), 1_000, 5_000_000_000, session="d" * 32)
    spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert tree(spans) == {"ask": None, "prepare": "ask", "search": "ask", "answer": "ask", "llm.chat": "answer"}
    root = facts(spans[0])
    assert (spans[0]["startTimeUnixNano"], spans[0]["endTimeUnixNano"], "parentSpanId" in spans[0]) == ("1000", "5000000000", False)
    for span in spans:                                              # Langfuse v4 reads a trace's facts from each span
        seen = facts(span)
        assert seen["langfuse.trace.name"] == "ask" and seen["langfuse.session.id"] == "d" * 32
        assert seen["langfuse.user.id"] == f"key:{HASH[:12]}" and seen["langfuse.environment"] == "api"
        assert seen["langfuse.trace.tags"] == ["ask", "hybrid"] and seen["langfuse.trace.metadata.index_version"] == p.version
    assert root["langfuse.observation.metadata.llm_calls"] == 0 and root["langfuse.observation.metadata.tokens.input"] == 101
    assert root["langfuse.observation.metadata.hits"][0].startswith("1. cand-")
    assert "langfuse.observation.input" not in root and "langfuse.observation.level" not in root
    again = payload(line, watch.seal(), 1_000, 5_000_000_000, session="d" * 32)
    assert [s["spanId"] for s in again["resourceSpans"][0]["scopeSpans"][0]["spans"]] == [s["spanId"] for s in spans]   # sent twice: one trace
    failed = payload(record(None, trace_id="not an id", source="demo", path="chat", status="llm_unavailable"), [], 5, 1,
                     session="Tamar Klein")
    (only,) = failed["resourceSpans"][0]["scopeSpans"][0]["spans"]
    seen = facts(only)
    assert re.fullmatch(r"[0-9a-f]{32}", only["traceId"]) and only["endTimeUnixNano"] == "5"            # never ends before it starts
    assert seen["langfuse.observation.level"] == "ERROR" and seen["langfuse.observation.status_message"] == "llm_unavailable"
    assert "langfuse.session.id" not in seen and seen["langfuse.user.id"] == "demo"                     # a session that is not an id is not sent
    assert seen["langfuse.trace.tags"] == ["chat", "llm_unavailable"]


def test_no_question_no_name_no_cv_sentence_and_no_key_in_anything_sent_to_langfuse(api, tmp_path):
    net, llm = Net(), OverHTTP(ChatFakeLLM())
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=llm, tracer=tracer, api_rate_per_minute=1000)
    p, asked = holder.pipeline, {}
    for item in EVERY_SET:
        body = body_of(p, item)
        chat = {"question": item["question"], "turns": [{"question": h, "answer": "", "cited": []} for h in item.get("history", [])],
                "conversation": "e" * 32}
        for path in ("/api/v1/search", "/api/v1/ask", "/api/v1/ask-agentic", "/api/v1/stream", "/api/v1/chat"):
            reply = client.post(path, json=chat if path.endswith("chat") else body, headers=AUTH)
            assert reply.status_code == 200, (item["id"], path)
            asked[reply.headers["x-request-id"]] = path
    assert tracer.flush(30) and tracer.failed == tracer.sender.failed == tracer.sender.dropped == 0
    traces = net.traces()
    assert {spans[0]["traceId"] for spans in traces} == set(asked) and len(traces) == len(asked)     # one trace per request, under its id
    assert all(r["headers"]["x-langfuse-ingestion-version"] == "4" and r["timeout"] == lf.TIMEOUT for r in net.requests)
    calls = [s for spans in traces for s in spans if facts(s)["langfuse.observation.type"] == "generation"]
    assert len(calls) == llm.requests > 100                         # every LLM call that was made was reported: the test is not empty
    assert all(json.loads(facts(c)["langfuse.observation.usage_details"])["input"] > 0 for c in calls)
    assert {s["name"] for spans in traces for s in spans} >= {"search", "ask", "agent", "stream", "chat", "prepare", "answer",
                                                             "guardrail", "think", "act", "finish", "search_cvs", "llm.chat",
                                                             "llm.stream", "llm.chat_tools"}
    sent = net.everything()
    for item in EVERY_SET:                                          # what was asked
        for question in [item["question"], *item.get("history", [])]:
            assert question not in sent, item["id"]
    names = [c.name for c in holder.database.list_candidates()]
    assert len(names) == 20 and not [name for name in names if name in sent]                         # who it was about
    sentences = {s.strip() for c in p.chunks for s in re.split(r"(?<=[.!?])\s+|\n+", c["text"]) if len(s.strip()) >= 25}
    assert len(sentences) > 200 and not [s for s in sentences if s in sent]                          # what the CVs say
    assert "Fake answer" not in sent and "From the CVs" not in sent                                  # what was answered
    assert KEY not in sent and HASH not in sent and SECRET not in sent and PUBLIC not in sent        # the keys
    assert "langfuse.observation.input" not in sent and "langfuse.observation.output" not in sent
    assert not (tmp_path / "langfuse").exists()                     # nothing with content was sent: nothing to delete later
    chats = [spans for spans in traces if spans[0]["name"] == "chat"]
    assert chats and all(facts(s)["langfuse.session.id"] == "e" * 32 for spans in chats for s in spans)
    assert all("langfuse.session.id" not in facts(spans[0]) for spans in traces if spans[0]["name"] != "chat")


def test_with_full_content_the_question_the_prompt_and_the_answer_are_sent(api, tmp_path):
    net = Net()
    tracer = tracer_to(net, "full", tmp_path)
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer)
    reply = client.post("/api/v1/ask", json=FACT, headers=AUTH)
    assert reply.status_code == 200 and tracer.flush(10)
    (spans,) = net.traces()
    root, call = facts(spans[0]), facts(next(s for s in spans if s["name"] == "llm.chat"))
    assert json.loads(root["langfuse.observation.input"]) == {"question": FACT["question"]}
    assert root["langfuse.observation.output"] == reply.json()["answer"]
    prompt = json.loads(call["langfuse.observation.input"])[1]["content"]
    assert FACT["question"] in prompt and "Tamar Klein" in prompt and call["langfuse.observation.output"] == reply.json()["answer"]
    assert SECRET not in net.everything() and KEY not in net.everything()
    long = payload(record(None, trace_id="a" * 32, source="cli", path="ask"), [timeline.Event("tool", "t", 0, 1, {}, {"output": "x" * 300_000})], 0, 2)
    cut = facts(long["resourceSpans"][0]["scopeSpans"][0]["spans"][1])["langfuse.observation.output"]
    assert len(cut) < 201_000 and cut.endswith("(cut)")             # one field cannot make a trace too large to send


def test_full_content_is_sent_to_this_machine_only_and_the_key_to_another_machine_only_encrypted(monkeypatch, tmp_path):
    for name in ("public", "secret"):
        (tmp_path / name).write_text(f"{name}-key\n")
    keys = dict(langfuse_public_key_file=str(tmp_path / "public"), langfuse_secret_key_file=str(tmp_path / "secret"))
    monkeypatch.delenv("CV_RAG_IN_CONTAINER", raising=False)
    for url in ("http://127.0.0.1:3000", "http://localhost:3000/", "http://[::1]:3000", "https://127.0.0.1"):
        assert lf.checked_address(url, "full") == lf.checked_address(url, "ids") == url.rstrip("/")
    for url in ("https://cloud.langfuse.com", "https://192.168.1.20:3000", "https://langfuse-web:3000", "https://127.0.0.1.evil.example"):
        with pytest.raises(LangfuseRefused, match="this machine"):
            lf.checked_address(url, "full")
        assert lf.checked_address(url, "ids") == url                # ids and numbers may go anywhere, encrypted
        with pytest.raises(LangfuseRefused):
            make_tracer(Settings(trace="langfuse", trace_content="full", langfuse_url=url, **keys), opener=Net())
    for url in ("http://cloud.langfuse.com", "http://192.168.1.20:3000", "http://langfuse-web:3000"):
        with pytest.raises(LangfuseRefused, match="https"):         # every request carries the key: not in the clear
            lf.checked_address(url, "ids")
    monkeypatch.setenv("CV_RAG_IN_CONTAINER", "1")                  # inside the API's container, the Langfuse container beside it
    assert lf.checked_address("http://langfuse-web:3000", "full") == "http://langfuse-web:3000"
    with pytest.raises(LangfuseRefused):
        lf.checked_address("https://elsewhere:3000", "full")
    for url in ("ftp://127.0.0.1", "127.0.0.1:3000", "file:///etc/passwd", "http://user:pass@127.0.0.1:3000", "http://", "http://[::1"):
        with pytest.raises(LangfuseRefused, match="http"):
            lf.checked_address(url, "ids")


def test_inside_the_container_the_name_of_langfuse_must_lead_to_a_container_beside_it(monkeypatch):
    monkeypatch.setenv("CV_RAG_IN_CONTAINER", "1")
    for address, taken in (("172.18.0.5", True), ("10.0.0.7", True), ("93.184.216.34", False)):
        net = Net()
        api = LangfuseAPI("http://langfuse-web:3000", PUBLIC, SECRET, opener=net, resolve=lambda name: address)
        if taken:
            api.send({"resourceSpans": []})
            assert len(net.requests) == 1
        else:                                       # the container is down and somebody outside answers to its name
            with pytest.raises(LangfuseFailed, match="not a container beside this one"):
                api.send({"resourceSpans": []})
            assert net.requests == []               # nothing left: not the key, not a prompt

    def nobody(name):
        raise OSError("no such name")
    net = Net()
    with pytest.raises(LangfuseFailed):
        LangfuseAPI("http://langfuse-web:3000", PUBLIC, SECRET, opener=net, resolve=nobody).send({})
    assert net.requests == []
    monkeypatch.delenv("CV_RAG_IN_CONTAINER")       # on this machine nothing is looked up: the address is 127.0.0.1
    net = Net()
    LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=net, resolve=nobody).send({})
    assert len(net.requests) == 1


def test_the_request_goes_to_the_address_given_through_no_proxy_and_follows_no_redirect(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:8080")
    opener = LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET).opener.__self__
    handlers = {type(h).__name__ for h in opener.handlers}
    assert "_Straight" in handlers and "HTTPRedirectHandler" not in handlers
    proxies = [h for h in opener.handlers if isinstance(h, urllib.request.ProxyHandler)]
    assert not proxies or all(not h.proxies for h in proxies)       # the environment's proxy is not used
    assert lf._Straight().redirect_request(None, None, 302, "Found", {}, "http://elsewhere.invalid/") is None


# ---------------------------------------------------------------- never in the way, and the key in no error
def test_langfuse_down_slow_or_failing_never_fails_a_question(api, tmp_path, caplog):
    down = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    for trouble in (down, TimeoutError("timed out"), urllib.error.HTTPError("http://127.0.0.1:3000", 500, "boom", None, None)):
        net, now, slept = Net(always=trouble), [0.0], []       # a clock of the test's own: the pause is waited out at once

        def sleep(seconds):
            slept.append(seconds)
            now[0] += seconds
        tracer = tracer_to(net, folder=tmp_path, pause=30, clock=lambda: now[0], sleep=sleep)
        client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer)
        with caplog.at_level(logging.WARNING, logger="cv_rag.langfuse"):
            caplog.clear()
            for body in (FACT, LIST, FACT):
                assert client.post("/api/v1/ask", json=body, headers=AUTH).status_code == 200
            assert [name for name, _ in stream_of(client, FACT)][-1] == "done"
            assert tracer.flush(10)
        assert tracer.sender.failed == 4 and tracer.sender.sent == 0 and len(net.requests) == 4       # each tried once: no second try
        assert slept == [30.0, 30.0, 30.0]              # … and each of the three after the first failure waited out the pause
        tracer.sender.down_until = tracer.sender.clock() + 60                                  # while nothing is sent, the API's
        assert client.get("/api/v1/health", headers=AUTH).json()["backends"]["trace"] == "degraded"    # health says so
        tracer.sender.down_until = 0.0
        assert client.get("/api/v1/health", headers=AUTH).json()["backends"]["trace"] == "ok"
        said = [r.getMessage() for r in caplog.records]
        assert len(said) == 1 and "questions are still answered" in said[0]                     # once per outage, not per question
        assert SECRET not in said[0] and "127.0.0.1" not in said[0] and "Tamar" not in said[0]


def test_after_a_failure_nothing_is_sent_for_a_while_and_a_full_queue_drops_the_newest():
    now, tried, slept, gate = [0.0], [], [], threading.Event()

    def sleep(seconds):                             # the test's clock: a wait is noted, and is over at once
        slept.append(seconds)
        now[0] += seconds
    sender = Sender(size=2, pause=30, clock=lambda: now[0], sleep=sleep)

    def fails():
        tried.append("fails")
        raise LangfuseFailed("Langfuse POST /api/public/otel/v1/traces: HTTP 500")
    assert sender.put(fails) and sender.flush(5)
    assert sender.failed == 1 and sender.down_until == 30.0 and sender.outage and slept == []     # the pause: 30 s from the failure
    now[0] = 12.0                                                   # 12 s later the next one comes: it waits the 18 s that are left
    assert sender.put(lambda: tried.append("sent")) and sender.flush(5) and tried == ["fails", "sent"] and sender.sent == 1
    assert slept == [18.0] and not sender.outage                    # … and it went through: the outage is over
    assert sender.put(lambda: tried.append("at once")) and sender.flush(5) and slept == [18.0]      # no pause when nothing failed

    def waits():
        gate.wait(5)
    assert sender.put(waits)                                        # the thread is busy with this one
    while sender.jobs.qsize():                                      # (taken off the queue)
        pass
    assert sender.put(lambda: None) and sender.put(lambda: None)    # two wait: the queue is full
    assert not sender.put(lambda: tried.append("too late")) and sender.dropped == 1
    assert not sender.flush(0.05)                                   # flush gives up when its time is over, and says so
    gate.set()
    assert sender.flush(5) and "too late" not in tried and sender.sent == 5


def test_the_key_is_in_no_error_and_no_log_and_an_error_carries_no_request(caplog, tmp_path):
    for trouble, said in ((urllib.error.HTTPError("http://127.0.0.1:3000/x", 401, f"bad key {SECRET}", None, None), "HTTP 401"),
                          (urllib.error.URLError(f"cannot reach {SECRET}"), "URLError"), (ValueError(SECRET), "ValueError")):
        api = LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=Net(always=trouble))
        with pytest.raises(LangfuseFailed) as caught:
            api.send({"resourceSpans": []})
        error = caught.value
        assert str(error) == f"Langfuse POST /api/public/otel/v1/traces: {said}"
        assert error.__context__ is None and error.__cause__ is None        # nothing behind it that holds the request and its key
        assert SECRET not in repr(error) and PUBLIC not in repr(error)
    assert SECRET not in repr(vars(api))                            # kept in one private field, and not as it was given
    assert [k for k, v in vars(api).items() if isinstance(v, str) and "Basic " in v] == ["_LangfuseAPI__auth"]
    with caplog.at_level(logging.DEBUG):
        assert tracer_to(Net(always=ValueError(SECRET)), "full", tmp_path).feedback("a" * 32, None, 1, "x") is False
    assert SECRET not in caplog.text and "a mark could not be sent" in caplog.text
    net = Net()
    LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=net).delete(["a" * 32])
    assert net.requests[0]["headers"]["authorization"].startswith("Basic ") and SECRET not in net.everything()


def test_a_trace_that_cannot_be_made_never_fails_the_question(api, tmp_path):
    tracer = tracer_to(Net(), "full", tmp_path / "a-file")
    (tmp_path / "a-file").write_text("not a folder")                # the id of a trace with content cannot be written down
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer)
    assert client.post("/api/v1/ask", json=FACT, headers=AUTH).status_code == 200
    assert tracer.failed == 1 and tracer.flush(5) and tracer.api.opener.requests == []      # … so it is not sent either


# ---------------------------------------------------------------- the tracers together, sessions and scores
def test_make_tracer_reads_the_words_and_both_tracers_get_the_same_trace(api, tmp_path):
    for name in ("public", "secret"):
        (tmp_path / name).write_text(f"{name}-key\n")
    keys = dict(langfuse_public_key_file=str(tmp_path / "public"), langfuse_secret_key_file=str(tmp_path / "secret"),
                trace_dir=str(tmp_path / "traces"))
    assert isinstance(make_tracer(Settings(trace="off", **keys)), NullTracer) and NullTracer().timeline() is None
    assert isinstance(make_tracer(Settings(trace="on", **keys)), NullTracer)             # a word that is not one: off
    assert isinstance(make_tracer(Settings(trace="JSONL", **keys)), JsonlTracer)
    assert isinstance(make_tracer(Settings(trace="langfuse", **keys), opener=Net()), LangfuseTracer)
    with pytest.raises(SecretMissing, match="CV_RAG_LANGFUSE"):                           # asked for, and no key file: said at the start
        make_tracer(Settings(trace="langfuse", trace_dir=str(tmp_path)))
    with pytest.raises(SecretMissing, match="LANGFUSE_SECRET_KEY_FILE"):
        make_tracer(Settings(trace="langfuse", **{**keys, "langfuse_secret_key_file": str(tmp_path / "missing")}))
    with pytest.raises(SecretMissing, match="holds a key, not the name of a file") as pasted:         # a key where a file is named
        make_tracer(Settings(trace="langfuse", **{**keys, "langfuse_secret_key_file": "sk-lf-pasted-by-mistake"}))
    assert "pasted-by-mistake" not in str(pasted.value)             # … is never shown
    net = Net()
    both = make_tracer(Settings(trace="jsonl, langfuse", **keys), opener=net)
    assert isinstance(both, Tracers) and both.on and both.timeline().full is False
    assert make_tracer(Settings(trace="jsonl,langfuse", trace_content="full", **keys), opener=Net()).timeline().full is True
    assert JsonlTracer(tmp_path, "full").timeline().full is False   # a line never holds a prompt: no text is kept for it
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=both)
    reply = client.post("/api/v1/ask", json=FACT, headers=AUTH)
    assert reply.status_code == 200 and both.flush(10)
    (line,) = [json.loads(text) for path in (tmp_path / "traces").glob("2*.jsonl") for text in path.read_text().splitlines()]
    (spans,) = net.traces()
    assert line["trace_id"] == spans[0]["traceId"] == reply.headers["x-request-id"]      # the same id in the file and in Langfuse
    assert line["tokens"] == {"input": 101, "output": 7} and line["index_version"] == holder.pipeline.version
    assert "Tamar" not in json.dumps(line)


def test_a_mark_on_an_answer_becomes_a_score_for_the_key_that_asked_only(api, tmp_path):
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer)
    asked = client.post("/api/v1/ask", json=FACT, headers=AUTH).headers["x-request-id"]
    mark = {"trace_id": asked, "score": -1, "comment": "wrong about Tamar Klein"}
    assert client.post("/api/v1/feedback", json=mark, headers=AUTH).json() == {"status": "recorded"}
    (score,) = net.to(lf.SCORES)
    assert {k: v for k, v in score["json"].items() if k != "id"} == {"traceId": asked, "name": "user_feedback", "value": -1,
                                                                    "dataType": "NUMERIC"}
    assert "Tamar" not in net.everything()                          # a comment is text a person wrote: not sent by default
    assert client.post("/api/v1/feedback", json={**mark, "trace_id": "0" * 32}, headers=AUTH).status_code == 404
    assert len(net.to(lf.SCORES)) == 1                              # an answer nobody asked for: nothing is sent
    full = tracer_to(Net(), "full", tmp_path)
    full.remember(asked, HASH)
    assert full.feedback(asked, HASH, 1, "right about Tamar Klein") is True
    assert full.api.opener.to(lf.SCORES)[0]["json"]["comment"] == "right about Tamar Klein"
    down = tracer_to(Net(always=urllib.error.URLError("down")), folder=tmp_path)
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=down)
    asked = client.post("/api/v1/ask", json=FACT, headers=AUTH).headers["x-request-id"]
    reply = client.post("/api/v1/feedback", json={"trace_id": asked, "score": 1}, headers=AUTH)
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "not_recorded"      # never "recorded" when it was not
    both = Tracers([JsonlTracer(tmp_path / "lines"), down])         # one of two took it: recorded
    both.tracers[0].remember(asked, HASH)
    assert both.owner(asked) == HASH and both.may_mark(asked) and both.feedback(asked, HASH, 1) is True


def test_a_conversation_id_must_be_an_id_and_groups_the_turns(api, tmp_path):
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=OverHTTP(ChatFakeLLM()), tracer=tracer)
    chat = {"question": FACT["question"]}
    for bad in ("Tamar Klein", "e" * 31, "E" * 32, "g" * 32, 5, ""):
        assert client.post("/api/v1/chat", json={**chat, "conversation": bad}, headers=AUTH).status_code == 422, bad
    for turn in range(2):
        assert client.post("/api/v1/chat", json={**chat, "conversation": "ab" * 16}, headers=AUTH).status_code == 200
    assert client.post("/api/v1/chat", json=chat, headers=AUTH).status_code == 200          # none: allowed, and no session
    assert tracer.flush(10)
    sessions = [facts(spans[0]).get("langfuse.session.id") for spans in net.traces()]
    assert sessions == ["ab" * 16, "ab" * 16, None]
    from cv_rag.api.client import ApiClient
    assert ApiClient._chat_body("q", [], "ab" * 16)["conversation"] == "ab" * 16
    assert "conversation" not in ApiClient._chat_body("q", [], "Tamar Klein") and "conversation" not in ApiClient._chat_body("q", [])


def test_the_bot_and_the_evaluation_send_a_conversation_id_of_their_own(pipeline, indexed, tmp_path):
    from test_telegram import ME, bot_with, message
    bot, telegram, fake_api = bot_with({"answer": "one", "hits": []}, {"answer": "two", "hits": []})
    bot.handle(message("Who knows Kafka?"))
    bot.handle(message("And Go?", update_id=2))
    assert len(fake_api.talks) == 2 and fake_api.talks[0] == fake_api.talks[1] == bot.talks[ME].id
    assert re.fullmatch(r"[0-9a-f]{32}", bot.talks[ME].id)

    from cv_rag.services.chat.evaluation import run_conversations, session_of
    net, llm = Net(), OverHTTP(ChatFakeLLM())
    tracer = tracer_to(net, folder=tmp_path)
    database = open_database(indexed, must_exist=True)
    try:
        talks = [{"id": "c01", "turns": [{"question": FACT["question"], "expected": ["cand-009"]}, {"question": "And where?"}]}]
        rows = run_conversations(ChatAgent(pipeline(llm=llm), database), talks, llm, tracer=tracer, run="ab12cd34")
        untraced = run_conversations(ChatAgent(pipeline(llm=llm), database), talks, llm)     # no tracer: as it always was
    finally:
        database.close()
    assert tracer.flush(10) and len(rows) == len(untraced) == 2 and [r["id"] for r in rows] == ["c01.1", "c01.2"]
    traces, scores = net.traces(), net.to(lf.SCORES)
    assert [facts(spans[0])["langfuse.session.id"] for spans in traces] == ["eval-ab12cd34-c01"] * 2
    assert all(facts(spans[0])["langfuse.environment"] == "eval" for spans in traces)
    assert [(s["json"]["traceId"], s["json"]["name"], s["json"]["value"], s["json"]["dataType"]) for s in scores] == [
        (spans[0]["traceId"], "passed", 1 if row["pass"] else 0, "BOOLEAN") for spans, row in zip(traces, rows)]
    assert session_of("AB12", "c 01/x") == "eval-ab12-c-01-x" and FACT["question"] not in net.everything()


# ---------------------------------------------------------------- deleting
def test_a_trace_with_content_is_written_down_before_it_is_sent_and_deleted_with_its_index_version(api, indexed, tmp_path):
    from cv_rag.index import all_versions
    mine, version = lf.ledger_prefix(indexed), all_versions(indexed)[-1]
    order = []

    class Watching(Net):
        def __call__(self, request, timeout=None):
            order.append(sorted(p.name for p in (tmp_path / "langfuse").glob("*.ids")))      # what was written down by now
            return super().__call__(request, timeout)
    net = Watching()
    tracer = tracer_to(net, "full", tmp_path, index_dir=indexed)
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer)
    ids = [client.post("/api/v1/ask", json=body, headers=AUTH).headers["x-request-id"] for body in (FACT, LIST)]
    assert tracer.flush(10)
    ledger = tmp_path / "langfuse" / f"{mine}-v{version}.ids"
    assert order[0] == [ledger.name] and re.fullmatch(r"[0-9a-f]{16}", mine)        # written down BEFORE the first request left
    assert ledger.read_text().split() == ids and stat.S_IMODE(ledger.stat().st_mode) == 0o600
    assert stat.S_IMODE(ledger.parent.stat().st_mode) == 0o700

    settings = Settings(trace_dir=str(tmp_path))
    api_ = LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=net)
    assert lf.forget_versions(indexed, settings, api_) == 0 and ledger.exists()            # its version is still there: kept
    gone = tmp_path / "langfuse" / f"{mine}-v999.ids"               # a version whose folder is gone
    gone.write_text("\n".join(["a" * 32, "b" * 32, "a" * 32, "not an id", ""]))
    other = tmp_path / "langfuse" / f"{'9' * 16}-v999.ids"          # another index folder's: not this one's to delete
    other.write_text("c" * 32 + "\n")
    down = LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=Net(always=urllib.error.URLError("down")))
    with pytest.raises(LangfuseFailed):
        lf.forget_versions(indexed, settings, down)
    (taken,) = (tmp_path / "langfuse").glob(f"{mine}-v999.*.deleting")
    assert not gone.exists() and taken.read_text() == "\n".join(["a" * 32, "b" * 32, "a" * 32, "not an id", ""])   # kept for the next pass
    assert lf.forget_versions(indexed, settings, api_) == 2 and other.exists() and ledger.exists()
    (asked,) = net.to(lf.TRACES)
    assert asked["method"] == "DELETE" and asked["json"] == {"traceIds": ["a" * 32, "b" * 32]}
    (kept,) = (tmp_path / "langfuse").glob(f"{mine}-v999.*.asked")  # asked once: kept, to be asked once more later
    assert lf.forget_versions(indexed, settings, api_) == 0 and kept.exists() and len(net.to(lf.TRACES)) == 1      # not yet
    import os
    import time
    os.utime(kept, (time.time() - lf.AGAIN - 1,) * 2)               # … later: a trace that was still on its way is deleted now
    assert lf.forget_versions(indexed, settings, api_) == 0 and not kept.exists()
    assert net.to(lf.TRACES)[1]["json"] == {"traceIds": ["a" * 32, "b" * 32]}
    assert lf.forget_all(settings, api_) == 3                       # traces --forget: every file, of every index and version
    assert {tuple(r["json"]["traceIds"]) for r in net.to(lf.TRACES)[2:]} == {("c" * 32,), tuple(ids)}
    assert sorted(p.suffix for p in (tmp_path / "langfuse").iterdir()) == [".asked", ".asked"]
    assert lf.forget_all(Settings(trace_dir=str(tmp_path / "nothing")), api_) == 0


def test_an_id_written_down_while_its_file_is_being_deleted_is_not_lost(tmp_path):
    folder = tmp_path / "langfuse"
    tracer = tracer_to(Net(), "full", tmp_path, index_dir=tmp_path / "index")
    tracer.note("a" * 32, 4)
    late = []

    class During(Net):                              # while Langfuse is being asked, the API answers another question
        def __call__(self, request, timeout=None):
            if not late:
                tracer.note("b" * 32, 4)
                late.append(True)
            return super().__call__(request, timeout)
    net = During()
    api_ = LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=net)
    assert lf.forget_all(Settings(trace_dir=str(tmp_path)), api_) == 1
    fresh = folder / lf.ledger_name(tmp_path / "index", 4)
    assert fresh.read_text().split() == ["b" * 32]                  # it went to a new file, which is still there to be deleted
    assert lf.forget_all(Settings(trace_dir=str(tmp_path)), api_) == 1
    assert [r["json"]["traceIds"] for r in net.to(lf.TRACES)] == [["a" * 32], ["b" * 32]]


def test_many_ids_go_in_batches_a_prune_has_a_time_limit_and_a_copied_index_folder_has_files_of_its_own(indexed, tmp_path):
    net = Net()
    api_ = LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=net)
    folder = tmp_path / "langfuse"
    folder.mkdir()
    many = [f"{n:032x}" for n in range(lf.BATCH * 2 + 1)]
    (folder / lf.ledger_name(indexed, 0)).write_text("\n".join(many))
    (folder / lf.ledger_name(indexed, 998)).write_text("e" * 32 + "\n")
    settings = Settings(trace_dir=str(tmp_path))
    assert lf.forget_versions(indexed, settings, api_, seconds=0) == len(many)      # no time left after the first file …
    assert [len(r["json"]["traceIds"]) for r in net.to(lf.TRACES)] == [lf.BATCH, lf.BATCH, 1]
    assert (folder / lf.ledger_name(indexed, 998)).exists()                         # … the second waits for the next pass
    assert lf.forget_versions(indexed, settings, api_) == 1
    copied = tmp_path / "copied-index"                              # a copy of an index folder: no id of its own, another folder
    (copied / "versions" / "3").mkdir(parents=True)
    assert lf.ledger_prefix(copied) != lf.ledger_prefix(indexed) and lf.ledger_name(copied, None).endswith("-v0.ids")
    (folder / lf.ledger_name(copied, 2)).write_text("d" * 32 + "\n")              # its version 2 is gone, its version 3 is not
    (folder / lf.ledger_name(copied, 3)).write_text("f" * 32 + "\n")
    assert lf.forget_versions(copied, settings, api_) == 1 and (folder / lf.ledger_name(copied, 3)).exists()
    assert net.to(lf.TRACES)[-1]["json"] == {"traceIds": ["d" * 32]}
    (folder / "notes.txt").write_text("not one of ours")            # a file that is not one of these is left alone
    assert lf.forget_all(settings, api_) == 1 and (folder / "notes.txt").exists()


def test_a_prune_asks_langfuse_and_never_fails_because_of_it(indexed, tmp_path, monkeypatch, caplog):
    from cv_rag import index
    from cv_rag.settings import get_settings
    asked = []
    monkeypatch.setattr(lf, "forget_versions", lambda index_dir, *a, **k: asked.append(index_dir) or 0)
    index.forget_rows(indexed)
    assert asked == [indexed]

    def broken(index_dir, *a, **k):
        raise LangfuseFailed(f"Langfuse DELETE /api/public/traces: {SECRET}")
    monkeypatch.setattr(lf, "forget_versions", broken)
    with caplog.at_level(logging.WARNING, logger="cv_rag.index"):
        index.forget_rows(indexed)                                  # not an error for whoever pruned
    assert "old traces in Langfuse could not be deleted (LangfuseFailed)" in caplog.text and SECRET not in caplog.text
    monkeypatch.undo()
    monkeypatch.setenv("CV_RAG_TRACE_DIR", str(tmp_path))           # nothing was ever written down: Langfuse is not even asked
    get_settings.cache_clear()
    try:
        assert lf.forget_versions(indexed) == 0
    finally:
        get_settings.cache_clear()


def test_the_traces_command_forgets_and_says_when_it_could_not(tmp_path, monkeypatch, capsys):
    from cv_rag.__main__ import main
    from cv_rag.settings import get_settings
    (tmp_path / "langfuse").mkdir()
    (tmp_path / "langfuse" / f"{'0' * 16}-v4.ids").write_text("a" * 32 + "\n" + "b" * 32 + "\n")
    monkeypatch.setenv("CV_RAG_TRACE_DIR", str(tmp_path))
    get_settings.cache_clear()
    net = Net(urllib.error.URLError("down"))
    monkeypatch.setattr(lf, "api_from", lambda settings, *a, **k: LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=net))
    try:
        with pytest.raises(SystemExit) as stopped:
            main(["traces", "--forget"])
        assert stopped.value.code == 1 and "Nothing was forgotten" in capsys.readouterr().out
        assert len(list((tmp_path / "langfuse").iterdir())) == 1                    # kept for the next try
        main(["traces", "--forget"])
        assert "asked to delete 2 trace(s)" in capsys.readouterr().out
        assert [p.suffix for p in (tmp_path / "langfuse").iterdir()] == [".asked"]   # asked once more at a later pass
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------- the stream, and the programs that ask themselves
def test_a_stream_is_one_trace_with_its_llm_call_also_when_the_client_leaves(api, tmp_path):
    from test_api import begin, stream
    net, llm = Net(), OverHTTP(FakeLLM())
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=llm, tracer=tracer)
    assert [name for name, _ in stream_of(client, FACT)][-1] == "done"       # through the real server: each piece in its own context
    started, request = begin(holder, FACT)
    sending = stream(request, started, holder)
    assert [next(sending).event for _ in range(2)] == ["meta", "text"]
    sending.close()                                                 # the client left in the middle of the answer
    assert tracer.flush(10)
    whole, left = net.traces()
    assert tree(whole) == {"stream": None, "prepare": "stream", "search": "stream", "answer": "stream", "llm.stream": "answer"}
    call = facts(next(s for s in whole if s["name"] == "llm.stream"))
    assert json.loads(call["langfuse.observation.usage_details"])["input"] > 0 and call["langfuse.observation.metadata.status"] == "ok"
    assert "langfuse.observation.level" not in facts(whole[0])
    assert facts(left[0])["langfuse.observation.status_message"] == "client_left"
    call = facts(next(s for s in left if s["name"] == "llm.stream"))      # its call ended when the stream was closed, and is there
    assert (call["langfuse.observation.metadata.status"], call["langfuse.observation.level"]) == ("closed", "WARNING")
    assert "langfuse.observation.usage_details" not in call
    assert tree(left) == {"stream": None, "prepare": "stream", "search": "stream", "answer": "stream", "llm.stream": "answer"}
    assert len({spans[0]["traceId"] for spans in net.traces()}) == 2


def test_traced_runs_a_question_under_its_own_timeline_and_traces_a_failure_too(pipeline, tmp_path):
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    p = pipeline(llm=OverHTTP(FakeLLM()))
    r = traced(tracer, lambda: p.ask(FACT["question"]), session="ab" * 16, trace_id="1" * 32, source="demo", path="ask",
               fingerprint=p.fingerprint, index_version=p.version)
    assert r.answer and timeline.current() is None
    dead = pipeline(llm=OverHTTP(FailingLLM()))
    with pytest.raises(LLMUnavailable):
        traced(tracer, lambda: dead.ask(FACT["question"]), trace_id="2" * 32, source="demo", path="ask")
    assert tracer.flush(10)
    ok, failed = net.traces()
    assert tree(ok)["llm.chat"] == "answer" and facts(ok[0])["langfuse.session.id"] == "ab" * 16
    assert facts(failed[0])["langfuse.observation.status_message"] == "llm_unavailable"
    assert facts(next(s for s in failed if s["name"] == "llm.chat"))["langfuse.observation.level"] == "ERROR"    # the call that failed is there
    assert traced(NullTracer(), lambda: p.ask(LIST["question"]), trace_id="3" * 32, source="cli", path="ask").hits     # tracing off: just runs


def test_the_demo_in_api_mode_learns_the_id_of_each_answer_and_can_mark_it(api, tmp_path):
    from test_api import Through

    from cv_rag.app import respond_remote
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=OverHTTP(ChatFakeLLM()), tracer=tracer)
    remote, answered = Through(client), []
    for agent, talk in ((False, False), (True, False), (False, True)):          # the pipeline's stream, the agent, the chat
        *_, last = respond_remote(remote, tmp_path, FACT["question"], [], [], True, agent, talk, [], "cd" * 16, answered.append)
        assert last[0][-1]["role"] == "assistant"
    assert tracer.flush(10) and len(answered) == 3
    assert answered == [spans[0]["traceId"] for spans in net.traces()]          # the ids the API gave, in order
    assert facts(net.traces()[2][0])["langfuse.session.id"] == "cd" * 16        # the chat carries the conversation's id
    assert remote.feedback(answered[2], 1) is True and net.to(lf.SCORES)[0]["json"]["traceId"] == answered[2]


# ---------------------------------------------------------------- what the review asked to be pinned (phase 11)
class DiesHalfWay(OverHTTP):
    """The LLM's server sends two pieces of an answer, and then the connection breaks."""

    def _send(self, max_tokens, **extra):
        reply = super()._send(max_tokens, **extra)
        if not extra.get("stream"):
            return reply
        lines = reply.read().split(b"\n\n")[:2]

        class Broken:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                yield from (line + b"\n\n" for line in lines)
                raise ConnectionResetError("reset")
        return Broken()


def test_a_stream_that_loses_its_slot_or_its_llm_is_one_trace_with_the_call_inside_its_answer_step(api, tmp_path):
    from test_api import begin, stream
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer)
    started, request = begin(holder, FACT)
    sending = stream(request, started, holder)
    assert [next(sending).event for _ in range(2)] == ["meta", "text"]
    holder.slots.acquire(), holder.slots.acquire()                  # two other questions hold both slots
    holder.wait_seconds = 0.05
    assert [e.event for e in sending] == ["error"]
    holder.slots.release(), holder.slots.release()
    client, holder = api(llm=DiesHalfWay(FakeLLM()), tracer=tracer)
    assert [name for name, _ in stream_of(client, FACT)][-1] == "error"
    assert tracer.flush(10)
    no_slot, dead = net.traces()
    for spans, status, level in ((no_slot, "closed", "WARNING"), (dead, "unavailable", "ERROR")):
        call = facts(next(s for s in spans if s["name"] == "llm.stream"))     # the stream was closed BEFORE the trace was written
        assert (call["langfuse.observation.metadata.status"], call["langfuse.observation.level"]) == (status, level)
        assert tree(spans)["llm.stream"] == "answer" and tree(spans)["answer"] == "stream"     # … and lies inside its step
        assert facts(spans[0])["langfuse.observation.level"] == "ERROR"
    assert facts(no_slot[0])["langfuse.observation.status_message"] != facts(dead[0])["langfuse.observation.status_message"]


def test_a_stream_whose_client_is_gone_before_the_first_event_still_leaves_its_trace(api, tmp_path):
    from test_api import begin, stream
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer)
    started, request = begin(holder, FACT)
    sending = stream(request, started, holder)
    assert next(sending).event == "meta"
    sending.close()                                                 # gone right after the first event: before the answer began
    assert tracer.flush(10)
    (spans,) = net.traces()
    assert facts(spans[0])["langfuse.observation.status_message"] == "client_left"
    assert {s["name"] for s in spans} == {"stream", "prepare", "search"}        # what ran before it left; no LLM call was made


def test_every_route_with_a_dead_llm_keeps_the_failed_call_and_its_steps_on_the_trace(api, tmp_path, monkeypatch):
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    client, holder = api(llm=OverHTTP(FailingLLM()), tracer=tracer, raise_errors=False)
    for path in ("/api/v1/ask", "/api/v1/ask-agentic", "/api/v1/chat"):
        client.post(path, json=FACT, headers=AUTH)
    assert [name for name, _ in stream_of(client, FACT)][-1] == "error"
    assert tracer.flush(10)
    traces = net.traces()
    assert [spans[0]["name"] for spans in traces] == ["ask", "agent", "chat", "stream"]
    for spans in traces:                                            # the timeline is handed over on the failure paths too
        failed = [s for s in spans if s["name"].startswith("llm.") and facts(s)["langfuse.observation.metadata.status"] == "unavailable"]
        assert failed and {"prepare", "think"} & {s["name"] for s in spans}, spans[0]["name"]

    def broken(*a, **k):
        raise RuntimeError("the search broke")
    client, holder = api(llm=OverHTTP(FakeLLM()), tracer=tracer, raise_errors=False)
    monkeypatch.setattr(holder.pipeline.retriever, "hybrid", broken)
    assert client.post("/api/v1/stream", json=FACT, headers=AUTH).status_code == 500       # before the first byte: an ordinary error
    assert tracer.flush(10)
    assert {"prepare", "search"} <= {s["name"] for s in net.traces()[-1]}


def test_whoever_traces_seals_the_timeline_the_question_lasts_as_long_as_it_ran_and_the_queue_is_emptied_at_exit(pipeline, tmp_path, monkeypatch):
    import atexit
    registered = []
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: registered.append(fn))
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    assert registered == [tracer.flush]                             # a program that ends sends what is still waiting
    p, watch = pipeline(llm=OverHTTP(FakeLLM())), tracer.timeline()
    with watch.active():
        r = p.ask(FACT["question"])
    tracer.trace(r, timeline=watch, trace_id="a" * 32, source="cli", path="ask")
    assert watch.sealed
    watch.add("step", "late", 0)                                    # after the trace: ignored
    assert tracer.flush(10)
    (spans,) = net.traces()
    start, end = int(spans[0]["startTimeUnixNano"]), int(spans[0]["endTimeUnixNano"])
    assert end > start and all(start <= int(s["startTimeUnixNano"]) <= int(s["endTimeUnixNano"]) <= end for s in spans[1:])
    assert "late" not in {s["name"] for s in spans}


def test_a_trace_that_waited_while_its_id_was_forgotten_is_not_sent_and_old_deletes_are_asked_again(tmp_path, pipeline):
    import os
    import time
    now, waits = [0.0], []
    net = Net(urllib.error.URLError("down"))                        # the first request fails: the next trace waits out the pause
    gate = threading.Event()

    def sleep(seconds):                                             # … and while it waits, somebody runs `traces --forget`
        waits.append(seconds)
        gate.wait(5)
        now[0] += seconds
    tracer = tracer_to(net, "full", tmp_path, index_dir=tmp_path / "index", pause=30, clock=lambda: now[0], sleep=sleep)
    p = pipeline(llm=OverHTTP(FakeLLM()))
    for trace_id in ("a" * 32, "b" * 32):
        tracer.trace(p.ask(FACT["question"]), trace_id=trace_id, source="cli", path="ask", index_version=4)
    while not waits:
        time.sleep(0.01)
    api_ = LangfuseAPI("http://127.0.0.1:3000", PUBLIC, SECRET, opener=net)
    assert lf.forget_all(Settings(trace_dir=str(tmp_path)), api_) == 2
    gate.set()
    assert tracer.flush(10) and tracer.forgotten == 1               # the second trace was never sent: it would have arrived after
    assert [(r["method"], r["url"].rsplit("/", 1)[1]) for r in net.requests] == [("POST", "traces"), ("DELETE", "traces")]     # its delete
    (asked,) = (tmp_path / "langfuse").glob("*.asked")
    tracer.ask_again()                                              # too soon: nothing
    assert len(net.to(lf.TRACES)) == 1
    os.utime(asked, (time.time() - lf.AGAIN - 1,) * 2)
    tracer.asked_again = time.monotonic() - lf.AGAIN - 1            # a while later, the next trace with content brings the
    tracer.trace(p.ask(FACT["question"]), trace_id="c" * 32, source="cli", path="ask", index_version=4)        # second request with it
    assert tracer.flush(10) and not asked.exists()
    assert net.to(lf.TRACES)[1]["json"] == {"traceIds": ["a" * 32, "b" * 32]}


def test_the_chat_command_starts_a_new_conversation_with_new_and_a_replayed_evaluation_equals_the_recorded_one(
        monkeypatch, pipeline, indexed, tmp_path):
    from cv_rag import __main__ as cli
    from cv_rag.models import Capped, CountingLLM
    from cv_rag.services import tracing
    from cv_rag.services.chat.evaluation import run_conversations, run_questions
    from cv_rag.services.chat.recording import Recorder, Replayer
    net = Net()
    tracer = tracer_to(net, folder=tmp_path)
    database = open_database(indexed, must_exist=True)
    try:
        agent = ChatAgent(pipeline(llm=OverHTTP(ChatFakeLLM())), database)
        monkeypatch.setattr(cli, "_chat_agent", lambda: agent)
        monkeypatch.setattr(tracing, "make_tracer", lambda settings: tracer)
        typed = iter([FACT["question"], LIST["question"], "/new", FACT["question"]])

        def typing(prompt=""):
            try:
                return next(typed)
            except StopIteration:
                raise EOFError from None
        monkeypatch.setattr(cli.console, "input", typing)
        cli.cmd_chat(None)
        assert tracer.flush(10)
        sessions = [facts(spans[0])["langfuse.session.id"] for spans in net.traces()]
        assert sessions[0] == sessions[1] != sessions[2] and len({spans[0]["traceId"] for spans in net.traces()}) == 3

        talks = [{"id": "c01", "turns": [{"question": FACT["question"], "expected": ["cand-009"]}, {"question": "And where does she live?"}]}]
        questions = [{"id": "q01", "question": LIST["question"], "expected": [], "history": [FACT["question"]]}]
        rows = {}
        for mode in ("record", "replay", "replay untraced"):
            net = Net()
            tracer = tracer_to(net, "full", tmp_path / mode) if mode != "replay untraced" else None
            inner = OverHTTP(ChatFakeLLM()) if mode == "record" else Replayer(tmp_path / "replies.jsonl")
            llm = CountingLLM(Recorder(Capped(inner, 100), tmp_path / "replies.jsonl") if mode == "record" else Capped(inner, 10 ** 6))
            agent = ChatAgent(pipeline(llm=inner), database)
            made = run_conversations(agent, talks, llm, tracer=tracer, run="ab12")
            made += run_questions(agent, questions, {}, llm, tracer=tracer, run="ab12")
            rows[mode] = [(r["id"], r["pass"], r["llm_calls"], tuple(r["steps"])) for r in made]
            if tracer:
                assert tracer.flush(10)
                traces = net.traces()
                assert [facts(spans[0])["langfuse.session.id"] for spans in traces] == ["eval-ab12-c01"] * 2 + ["eval-ab12-q01"] * 2
                assert [s["json"]["name"] for s in net.to(lf.SCORES)] == ["passed"] * 3      # the scored turns; not the replayed history
                calls = sum(s["name"].startswith("llm.") for spans in traces for s in spans)
                assert (calls > 0) == (mode == "record")            # a replayed run has its steps and tools, not the LLM's calls
        assert rows["record"] == rows["replay"] == rows["replay untraced"]      # tracing changes no answer
    finally:
        database.close()
