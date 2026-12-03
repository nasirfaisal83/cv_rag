"""Pure-logic tests: front matter, chunking, BM25, RRF, filters, question parsing, graph, scoring."""
from cv_rag.chunking import by_sections, chunk_document, context_prefix, recursive
from cv_rag.documents import Document, parse_front_matter
from cv_rag.evaluate import score, summarize
from cv_rag.filters import Filters
from cv_rag.graph import build_graph, candidates_with, entities_in, is_list_question
from cv_rag.index import BM25, tokenize
from cv_rag.pipeline import Result
from cv_rag.query import extract_filters, is_follow_up, refers_back, rewrite, rule_rewrite
from cv_rag.retrieval import rrf

CV = """---
doc_id: cand-999
candidate_id: CAND-999
name: Test Person
location: Haifa
years: 7
headline: Engineer
status: current
---
# Test Person · Engineer

CAND-999 · Haifa · 7 years

## Skills

Python, Kubernetes, Power BI

## Experience

Built things. """ + "Did more things. " * 80


def doc(raw=CV):
    meta, body = parse_front_matter(raw)
    return Document(meta.get("doc_id", "x"), "cand-999.md", body, meta)


# ---------------------------------------------------------------- documents
def test_front_matter_types():
    meta, body = parse_front_matter(CV)
    assert meta["years"] == 7 and meta["name"] == "Test Person" and meta["status"] == "current"   # years is an int
    assert body.startswith("# Test Person")


def test_no_front_matter():
    assert parse_front_matter("plain text") == ({}, "plain text")


# ---------------------------------------------------------------- chunking
def test_sections_and_recursive_split():
    pairs = by_sections(doc().text, max_size=300)
    titles = [t for t, _ in pairs]
    assert titles[0] == "Profile" and "Skills" in titles and titles.count("Experience") >= 2   # long section was split
    assert all(len(text) <= 300 for _, text in pairs)
    assert recursive("a. b. c.", 4) == ["a. b", "c."]           # packs sentences back up to the size


def test_chunk_carries_prefix_and_metadata():
    chunks = chunk_document(doc())
    skills = next(c for c in chunks if c["section"] == "Skills")
    assert skills["context"].startswith("Test Person (CAND-999) · Engineer › Skills\n")
    assert skills["text"] == "Python, Kubernetes, Power BI"               # displayed text stays clean
    assert skills["meta"]["years"] == 7 and skills["meta"]["status"] == "current"
    assert set(skills["meta"]) == {"doc_id", "source", "section", "candidate_id", "name", "headline", "location", "years",
                                   "status"}                               # flat, and nothing else: what filters and graph read
    assert context_prefix({"doc_id": "x"}, "") == "x"


# ---------------------------------------------------------------- index
def test_tokenize_keeps_ids():
    assert tokenize("Does CAND-004 know Power-BI?") == ["cand-004", "know", "power-bi"]


def test_bm25_finds_exact_id_and_respects_filter():
    chunks = chunk_document(doc()) + chunk_document(doc(CV.replace("cand-999", "cand-111").replace("CAND-999", "CAND-111")))
    bm = BM25(chunks)
    assert bm.search("CAND-111", 3)[0]["doc_id"] == "cand-111"
    assert bm.search("CAND-111", 3, allow=lambda m: m["doc_id"] == "cand-999") == []


def test_rrf_math():
    a = [{"id": "x", "rank": 1}, {"id": "y", "rank": 2}]
    b = [{"id": "y", "rank": 1}, {"id": "z", "rank": 2}]
    fused = rrf(a, b, k=60, top=3)
    assert [h["id"] for h in fused] == ["y", "x", "z"]                     # y is in both lists
    assert abs(fused[0]["score"] - (1 / 61 + 1 / 62)) < 1e-9


# ---------------------------------------------------------------- filters
def test_filters_hide_outdated_versions():
    assert Filters().allows({"status": "current"}) and not Filters().allows({"status": "superseded"})
    assert not Filters().allows({})                                       # no status at all → hidden, not shown by default
    assert Filters(current_only=False).allows({"status": "superseded"})
    assert Filters().to_where() == {"status": "current"} and Filters().describe() == "current only"


def test_filters_with_no_condition():
    nothing = Filters(current_only=False)
    assert nothing.to_where() is None                                     # Chroma rejects an empty `where` dict
    assert nothing.allows({}) and nothing.describe() == "none"


def test_filters_city_years_and_where():
    f = Filters(city="Haifa", min_years=5)
    assert f.allows({"status": "current", "location": "Haifa", "years": 5})
    assert not f.allows({"status": "current", "location": "Haifa", "years": 4})
    assert not f.allows({"status": "current", "location": "Haifa"})       # no years → not >= 5
    assert not f.allows({"status": "current", "location": "Amman", "years": 9})
    where = f.to_where()
    assert where["$and"][0] == {"status": "current"}
    assert {"years": {"$gte": 5}} in where["$and"] and {"location": "Haifa"} in where["$and"]
    assert f.describe() == "current only, city=Haifa, years>=5"


def test_filters_scope_to_previous_results():
    f = Filters(doc_id=["cand-005", "cand-006"])
    assert {"doc_id": {"$in": ["cand-005", "cand-006"]}} in f.to_where()["$and"]
    assert f.allows({"status": "current", "doc_id": "cand-006"})
    assert not f.allows({"status": "current", "doc_id": "cand-007"})
    assert "within the previous results (cand-005, cand-006)" in f.describe()
    assert Filters(doc_id="cand-005").to_where()["$and"][-1] == {"doc_id": "cand-005"}      # single id, as before
    assert Filters(current_only=False, doc_id="cand-005").to_where() == {"doc_id": "cand-005"}   # one clause: no $and


# ---------------------------------------------------------------- query
def test_follow_up_detection_and_rule_rewrite():
    assert is_follow_up("And where did he study?") and not is_follow_up("Who made a website much faster to load?")
    q = rule_rewrite(["Who made a website much faster to load?"], "And where did he study?")
    assert "website" in q and "load" in q
    assert rewrite([], "And where did he study?") == ("And where did he study?", "unchanged")
    assert refers_back("Which of them knows Kafka?") == "many" and refers_back("from the above who is a Java developer?") == "many"
    assert refers_back("And where did he study?") == "one" and refers_back("Which candidates know Kafka?") is None
    assert refers_back("Is it open source?") is None                # "it" is a thing, not the previous candidates


def test_llm_rewrite_is_checked():
    class Bad:
        name = "bad"

        def chat(self, s, u, n):
            return "Where did he study?"            # still a pronoun → rejected

    class Good(Bad):
        def chat(self, s, u, n):
            return "Where did the candidate who made a website faster to load study?"

    hist = ["Who made a website much faster to load?"]
    assert rewrite(hist, "And where did he study?", Bad())[1].startswith("rules")
    assert rewrite(hist, "And where did he study?", Good())[1] == "llm"


def test_extract_filters():
    cities = ["Haifa", "Tel Aviv", "Be'er Sheva"]
    assert extract_filters("Who in Haifa has at least 5 years of experience?", cities) == {"city": "Haifa", "min_years": 5}
    assert extract_filters("Who is based in Tel Aviv with 3+ years?", cities) == {"city": "Tel Aviv", "min_years": 3}
    assert extract_filters("Who has more than 5 years?", cities) == {"min_years": 6}
    assert extract_filters("Who studied at the University of Haifa?", cities) == {}
    assert extract_filters("How many years of experience does Rania have?", cities) == {}


# ---------------------------------------------------------------- graph
def test_graph_router_and_intersection():
    a = chunk_document(doc())
    b = chunk_document(doc(CV.replace("cand-999", "cand-111").replace("CAND-999", "CAND-111")
                          .replace("Python, Kubernetes, Power BI", "Python, Kafka").replace("location: Haifa", "location: Amman")))
    g = build_graph(a + b)
    assert entities_in(g, "Which candidates know Kubernetes?") == [("skill", "kubernetes")]
    assert entities_in(g, "Who knows Power BI and lives in Haifa?") == [("skill", "power bi"), ("city", "haifa")]
    assert candidates_with(g, [("skill", "python")]) == [("candidate", "cand-111"), ("candidate", "cand-999")]
    assert candidates_with(g, [("skill", "python"), ("city", "amman")]) == [("candidate", "cand-111")]
    assert is_list_question("Which candidates know Kubernetes?") and not is_list_question("Which candidate built a RAG assistant?")
    assert is_list_question("Who in Haifa has 5+ years?", has_filters=True) and not is_list_question("What did Fadi build?")
    old = chunk_document(doc(CV.replace("cand-999", "cand-old").replace("status: current", "status: superseded")))
    assert ("candidate", "cand-999") in g and ("candidate", "cand-old") not in build_graph(a + b + old)   # an outdated CV is never a node


# ---------------------------------------------------------------- configuration
def test_dotenv_loader(tmp_path, monkeypatch):
    from cv_rag.models import load_dotenv
    env = tmp_path / ".env"
    env.write_text("# comment\nCV_RAG_TEST_A=hello world  # trailing comment\nCV_RAG_TEST_B='quoted'\nCV_RAG_TEST_C=from-file\n")
    monkeypatch.setenv("CV_RAG_TEST_C", "from-shell")
    load_dotenv(env)
    import os
    assert os.environ["CV_RAG_TEST_A"] == "hello world" and os.environ["CV_RAG_TEST_B"] == "quoted"
    assert os.environ["CV_RAG_TEST_C"] == "from-shell"           # the shell wins over the file
    load_dotenv(tmp_path / "missing.env")                        # no file: nothing happens


def test_the_test_environment_is_clean():
    import os
    from cv_rag import models
    assert not [k for k in os.environ if k.startswith(("OPENAI_", "LANGSMITH_", "LANGCHAIN_"))]   # conftest cleared them
    assert os.environ["CV_RAG_LLM"] == "none" and models.get_llm().name == "none"                 # and .env was not read


def test_network_is_blocked(no_network):
    import socket
    import pytest
    with pytest.raises(OSError):
        socket.create_connection(("example.com", 80), timeout=1)
    with pytest.raises(OSError), socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(("127.0.0.1", 9))
    assert len(no_network) == 2                                  # both attempts were recorded...
    no_network.clear()                                           # ...and are expected here, so the guard must not fail this test


def test_models_are_built_once(monkeypatch):
    from cv_rag import models
    built = []

    class Counted:
        def __init__(self):
            built.append(self)

    monkeypatch.setattr(models, "_CACHE", {})
    monkeypatch.setattr(models, "Embedder", Counted)
    monkeypatch.setattr(models, "Reranker", Counted)
    assert models.get_embedder() is models.get_embedder() and models.get_reranker() is models.get_reranker()
    assert len(built) == 2                                       # one embedder and one reranker, however often they are asked for


def test_settings_ignore_unknown_keys_and_hide_secrets(tmp_path, monkeypatch):
    from cv_rag.settings import Settings
    env = tmp_path / ".env"
    env.write_text("CV_RAG_LLM=openai\nOPENAI_API_KEY=sk-test-do-not-print\nOPENAI_MODEL=some-model\nCV_RAG_UNKNOWN_FLAG=1\nOTHER=x\n")
    assert Settings(_env_file=env).llm == "none"                 # the environment (set by conftest) wins over a file
    monkeypatch.delenv("CV_RAG_LLM")
    s = Settings(_env_file=env)                                  # unknown keys must not raise: the error would print the key
    assert s.llm == "openai" and s.openai_model == "some-model" and s.hf_model.startswith("Qwen/")
    assert s.openai_api_key.get_secret_value() == "sk-test-do-not-print"
    assert "sk-test-do-not-print" not in repr(s) and "sk-test-do-not-print" not in str(s.model_dump())
    assert Settings(_env_file=None).openai_api_key is None       # the test environment itself holds no key


# ---------------------------------------------------------------- the LLM: validated JSON, streams, one kind of failure
def test_structured_replies_are_validated():
    from fakes import FailingLLM, ScriptedLLM
    from pydantic import BaseModel
    from cv_rag.models import NoLLM, structured_reply

    class Route(BaseModel):
        kind: str
        score: int

    fenced = 'Sure! ```json\n{"kind": "list", "score": 80}\n``` Hope it helps.'
    assert structured_reply(fenced, Route) == (Route(kind="list", score=80), None)          # prose around the JSON is fine
    assert structured_reply("no json here", Route) == (None, "invalid_json")
    assert structured_reply('{"kind": "list", "score": "high"}', Route) == (None, "schema_invalid")
    assert structured_reply(None, Route) == (None, "llm_unavailable")
    assert ScriptedLLM('{"kind": "fact", "score": 10}').structured("s", "u", Route) == (Route(kind="fact", score=10), None)
    assert FailingLLM().structured("s", "u", Route) == (None, "llm_unavailable")            # an outage is a reason, not a crash
    assert NoLLM().structured("s", "u", Route) == (None, "llm_unavailable") and list(NoLLM().stream("s", "u")) == []
    assert list(ScriptedLLM("the whole answer").stream("s", "u")) == ["the whole answer"]


def test_event_stream_parsing():
    from cv_rag.models import sse_text
    lines = ['data: {"choices": [{"delta": {"role": "assistant"}}]}', "", ": keep-alive",
             'data: {"choices": [{"delta": {"content": "Go"}}]}', 'data: {"choices": [{"delta": {"content": " and Kafka"}}]}',
             "data: not json", "data: [DONE]", 'data: {"choices": [{"delta": {"content": " (ignored)"}}]}']
    assert "".join(sse_text(lines)) == "Go and Kafka"


def test_a_dead_endpoint_is_one_typed_error(monkeypatch, no_network):
    import pytest
    from cv_rag.models import LLMUnavailable, OpenAICompatLLM
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-do-not-print")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm.invalid/v1")
    llm = OpenAICompatLLM()
    with pytest.raises(LLMUnavailable) as failure:
        llm.chat("s", "u")
    assert "llm.invalid" in str(failure.value) and "sk-test-do-not-print" not in str(failure.value)
    assert llm.structured("s", "u", dict) == (None, "llm_unavailable")
    with pytest.raises(LLMUnavailable):
        list(llm.stream("s", "u"))
    assert len(no_network) == 3                                  # three calls, three blocked attempts...
    no_network.clear()                                           # ...all expected here


# ---------------------------------------------------------------- the ladder and its baseline
def test_each_preset_adds_exactly_one_flag():
    from dataclasses import asdict
    from cv_rag.pipeline import LADDER
    for before, after in zip(LADDER, LADDER[1:]):
        changed = [k for k in asdict(after) if k != "name" and asdict(after)[k] != asdict(before)[k]]
        assert len(changed) == 1, f"{before.name} → {after.name} changes {changed}"


def test_baseline_check_reports_every_difference(tmp_path):
    import json
    from cv_rag.evaluate import QUALITY, baseline_of, check_baseline
    row = {"hit@k": 1.0, "recall@k": 1.0, "mrr": 1.0, "refusals": "2/3", "stale": 0, "passed": "14/15", "avg_ms": 237}
    results = [{"config": "full", "metrics": dict(row)}, {"config": "naive", "metrics": dict(row, passed="6/15")}]
    assert "avg_ms" not in QUALITY and set(baseline_of(results)["full"]) == set(QUALITY)
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"rows": baseline_of(results)}))
    assert check_baseline(results, path) == []
    slower = [{"config": r["config"], "metrics": dict(r["metrics"], avg_ms=999)} for r in results]
    assert check_baseline(slower, path) == []                    # time is not quality
    worse = [{"config": "full", "metrics": dict(row, passed="13/15", stale=1)}]
    diffs = check_baseline(worse, path)
    assert len(diffs) == 3 and any("naive" in d for d in diffs) and any("13/15" in d for d in diffs)


# ---------------------------------------------------------------- app boundary
def test_chat_content_becomes_text():
    from cv_rag.app import as_text
    assert as_text("plain") == "plain"
    assert as_text([{"type": "text", "text": "Who made"}, {"type": "text", "text": "a website faster?"}]) == "Who made a website faster?"
    assert as_text({"text": "hi"}) == "hi" and as_text(None) == ""


def test_rewrite_note_shows_what_was_searched():
    from cv_rag.app import rewrite_note
    q = "And where did he study?"
    llm = Result(q, "Where did the candidate who made a website faster study?", "llm", "hybrid", "off")
    assert "Follow-up rewritten (llm)" in rewrite_note(llm) and q in rewrite_note(llm) and llm.query in rewrite_note(llm)
    memory = Result(q, q, "memory: searched within the previous results", "hybrid", "off", scope=["cand-005"])
    assert "resolved by memory" in rewrite_note(memory) and "cand-005" in rewrite_note(memory)
    assert rewrite_note(Result("Who knows Go?", "Who knows Go?", "unchanged", "hybrid", "off")) == ""


# ---------------------------------------------------------------- scoring
def hit(doc_id, rank):
    return {"doc_id": doc_id, "rank": rank, "source": f"{doc_id}.md", "section": "", "text": "", "meta": {}}


def res(hits, refused=False, answer=None):
    return Result("q", "q", "unchanged", "hybrid", "off", hits, refused, None, "", answer, {"total_ms": 1})


def test_scoring_rules():
    item = {"id": "1", "type": "list", "question": "q", "expected": ["a", "b"], "stale": ["a-old"]}
    row = score(item, res([hit("x", 1), hit("a", 2), hit("a-old", 3)]))
    assert row["hit"] and row["recall"] == 0.5 and row["rr"] == 0.5 and row["stale"] and not row["pass"]
    assert score({"id": "2", "type": "refuse", "question": "q", "refuse": True}, res([], refused=True))["pass"]
    ok = score({"id": "4", "type": "exact", "question": "q", "expected": ["a"], "answer_contains": ["yes"]}, res([hit("a", 1)], answer="Yes."))
    assert ok["pass"] and ok["answer_ok"]
    stale_only = score({"id": "5", "type": "version", "question": "q", "expected": ["a"], "stale": ["a-old"]},
                       res([hit("a", 1), hit("a-old", 2)]))
    assert stale_only["recall"] == 1 and stale_only["stale"] and not stale_only["pass"]      # a stale hit alone fails it
    wrong = score({"id": "6", "type": "exact", "question": "q", "expected": ["a"], "answer_contains": ["yes"]}, res([hit("a", 1)], answer="No."))
    assert wrong["answer_ok"] is False and not wrong["pass"]
    by_llm = score({"id": "7", "type": "refuse", "question": "q", "refuse": True}, res([hit("a", 1)], answer="I don't know based on the CVs."))
    assert by_llm["pass"] and "LLM" in by_llm["note"]                    # the gate let it through, the LLM refused
    m = summarize([row, ok])
    assert m["hit@k"] == 1.0 and m["recall@k"] == 0.75 and m["stale"] == 1


def test_loading_a_model_cannot_pin_whoever_asked_for_it(monkeypatch):
    """A large library can keep the call stack it was first imported from. If that stack held the pipeline, the first
    pipeline of a program, and the index version it reads, could never be let go of (found in phase 6)."""
    import gc
    import sys
    import weakref

    import pytest

    from cv_rag import models
    kept = []

    class Greedy:                                    # a model whose library keeps the stack it was loaded from
        def __init__(self):
            kept.append(sys._getframe())

    class Asker:                                     # stands for Pipeline.__init__, which asks for the model
        def __init__(self, get):
            self.model = get()
    for name, get in (("Embedder", models.get_embedder), ("Reranker", models.get_reranker)):
        monkeypatch.setattr(models, "_CACHE", {})
        monkeypatch.setattr(models, name, Greedy)
        asker = Asker(get)
        assert isinstance(asker.model, Greedy) and get() is asker.model           # built once
        gone = weakref.ref(asker)
        del asker
        gc.collect()
        assert gone() is None, name                  # although the library still holds its stack

    class Broken:
        def __init__(self):
            raise RuntimeError("the model cannot be loaded")
    monkeypatch.setattr(models, "_CACHE", {})
    monkeypatch.setattr(models, "Embedder", Broken)
    with pytest.raises(RuntimeError, match="cannot be loaded"):                    # a failure still reaches the caller
        models.get_embedder()
