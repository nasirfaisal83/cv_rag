"""The demo on its own, driven as a browser drives it, with no server and no socket.

`app.launch()` is the real one, with the real Gradio event machinery behind it (which hands a function its
`gr.Request`, runs a generator piece by piece, each piece in a context of its own, and brings a thumb as a
`gr.LikeData`). Only three things are replaced: `Blocks.launch` (nothing listens), the pipeline (the fake models over
the temp index) and the tracer (a Langfuse tracer whose network is tests' `Net`).

What is checked: every answer is a trace, the answers of one tab are one session, "New chat" starts another, a thumb
marks the trace of the answer it was put on (and only in the tab that asked), and no timeline is left active.
"""
import asyncio
import json
from types import SimpleNamespace

import gradio as gr
import pytest
from apitools import FACT, LIST
from fakes import ChatFakeLLM, FailingLLM, OverHTTP
from gradio.blocks import SessionState
from gradio.events import EventData
from test_langfuse import Net, facts, tracer_to

from cv_rag import app, timeline
from cv_rag.services import langfuse as lf
from cv_rag.settings import Settings

FLAGS = [True] * 6


def demo_of(monkeypatch, tmp_path, pipeline, indexed, tracer, llm):
    made = {}
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, *a, **k: made.setdefault("demo", self))
    monkeypatch.setattr(app, "private_folder", lambda: str(tmp_path))
    monkeypatch.setattr(app, "get_settings", lambda: Settings())
    monkeypatch.setattr(app, "make_tracer", lambda settings: tracer)
    monkeypatch.setattr(app, "INDEX_DIR", indexed)
    monkeypatch.setattr(app, "Pipeline", lambda cfg, **k: pipeline(llm=llm))
    app.launch()
    return made["demo"]


def drive(demo, name, inputs, request, event_data=None):
    """Run one of the page's functions to its end, as Gradio does for a browser; the last outputs that hold a chat."""
    async def run():
        fn = next(f for f in demo.fns.values() if f.fn.__name__ == name)
        state, iterator, last = SessionState(demo), None, None
        while True:
            out = await demo.process_api(fn, list(inputs), state=state, request=request, iterator=iterator, event_data=event_data)
            iterator = out.get("iterator")
            first = out["data"][0] if out.get("data") else None
            if first is not None and not (isinstance(first, dict) and first.get("__type__") == "update" and len(first) == 1):
                last = out
            if not out.get("is_generating"):
                return last or out
    return asyncio.run(run())


def as_browser(demo, messages):
    """(the chat as the browser sends it back, the chat component)."""
    chat = next(b for b in demo.blocks.values() if isinstance(b, gr.Chatbot))
    return chat.postprocess([{"role": m["role"], "content": m["content"]} for m in messages]).model_dump(), chat


@pytest.mark.parametrize("talk", [False, True])
def test_the_demo_traces_each_answer_groups_a_tabs_answers_and_a_thumb_marks_the_answer_it_is_on(monkeypatch, tmp_path, pipeline,
                                                                                               indexed, talk):
    net = Net()
    tracer = tracer_to(net, "full", tmp_path)
    demo = demo_of(monkeypatch, tmp_path, pipeline, indexed, tracer, OverHTTP(ChatFakeLLM()))
    tab = SimpleNamespace(session_hash="tab-1")
    shown, turns, previous = [], [], []
    for question in (FACT["question"], LIST["question"]):
        sent, chat = as_browser(demo, shown)
        out = drive(demo, "respond", [question, sent, previous, True, False, talk, turns, *FLAGS], tab)
        shown, previous, turns = out["data"][0], out["data"][1], out["data"][10]
        shown = [{"role": m["role"], "content": app.as_text(m["content"])} for m in shown]
    assert tracer.flush(10) and [m["role"] for m in shown] == ["user", "assistant"] * 2
    traces = net.traces()
    sessions = {facts(spans[0]).get("langfuse.session.id") for spans in traces}
    assert len(traces) == 2 and len(sessions) == 1 and None not in sessions       # one tab, one conversation
    assert all(facts(spans[0])["langfuse.environment"] == "demo" for spans in traces)
    for place, spans in ((1, traces[0]), (3, traces[1])):           # a thumb up on the first answer, down on the second
        before = len(net.to(lf.SCORES))
        drive(demo, "mark", [], tab, EventData(chat, {"index": place, "value": [shown[place]["content"]], "liked": place == 1}))
        score = net.to(lf.SCORES)[before]["json"]
        assert score["traceId"] == spans[0]["traceId"] and score["value"] == (1 if place == 1 else -1)
        asked = json.loads(facts(spans[0])["langfuse.observation.input"])["question"]
        assert asked == (FACT["question"] if place == 1 else LIST["question"])   # … the trace of THAT answer
    before = len(net.to(lf.SCORES))
    drive(demo, "mark", [], tab, EventData(chat, {"index": 0, "value": ["q"], "liked": True}))             # on a question: nothing
    drive(demo, "mark", [], SimpleNamespace(session_hash="tab-2"), EventData(chat, {"index": 1, "value": ["x"], "liked": True}))
    assert len(net.to(lf.SCORES)) == before                         # another tab cannot mark this tab's answer
    drive(demo, "new_chat", [], tab)                                # "New chat": the next question is a new conversation
    sent, chat = as_browser(demo, [])
    drive(demo, "respond", [FACT["question"], sent, [], True, False, talk, [], *FLAGS], tab)
    assert tracer.flush(10)
    assert facts(net.traces()[2][0])["langfuse.session.id"] not in sessions
    assert timeline.current() is None                               # no question's timeline is left active (timeline.py, rule 1)


def test_the_demo_with_a_dead_llm_leaves_two_traces_and_a_thumb_marks_the_answer_that_was_shown(monkeypatch, tmp_path, pipeline, indexed):
    net = Net()
    tracer = tracer_to(net, "ids", tmp_path)
    demo = demo_of(monkeypatch, tmp_path, pipeline, indexed, tracer, OverHTTP(FailingLLM()))
    tab = SimpleNamespace(session_hash="tab-1")
    sent, chat = as_browser(demo, [])
    drive(demo, "respond", [FACT["question"], sent, [], True, False, False, [], *FLAGS], tab)
    assert tracer.flush(10)
    failed, shown = net.traces()                                    # the question that failed, then the passages without the LLM
    assert facts(failed[0])["langfuse.observation.status_message"] == "llm_unavailable"
    assert "langfuse.observation.level" not in facts(shown[0]) and failed[0]["traceId"] != shown[0]["traceId"]
    drive(demo, "mark", [], tab, EventData(chat, {"index": 1, "value": ["x"], "liked": False}))
    assert net.to(lf.SCORES)[0]["json"]["traceId"] == shown[0]["traceId"]
    for _ in range(lf_marks() + 3):                                 # a few marks per answer, then no more are taken
        drive(demo, "mark", [], tab, EventData(chat, {"index": 1, "value": ["x"], "liked": True}))
    assert len(net.to(lf.SCORES)) == lf_marks()


def lf_marks() -> int:
    from cv_rag.services.tracing import MARKS
    return MARKS
