"""End-to-end over data/ with fake models: the plumbing, the version filter, memory and the graph route."""
import json
import pathlib

import pytest
from fakes import FakeLLM

from cv_rag.evaluate import evaluate, load_questions
from cv_rag.filters import Filters

GOLDEN = pathlib.Path(__file__).parent / "golden" / "ask.json"


def test_index_and_naive_ask(pipeline):
    p = pipeline(name="naive", chunking="naive", hybrid=False, rerank=False, filters=False, graph=False, refuse=False, rewrite=False)
    r = p.ask("CAND-014 Cedar Payments onboarding", generate=False)
    assert r.route == "vector" and len(r.hits) == 3 and r.answer is None
    assert all({"rank", "doc_id", "source", "text", "score", "via", "meta"} <= set(h) for h in r.hits)


def test_a_filter_with_no_condition_searches_everything(pipeline):
    p = pipeline(refuse=False)
    everything = Filters(current_only=False)
    assert everything.to_where() is None                                         # and both engines accept that
    found = {h["doc_id"] for h in p.retriever.hybrid("Tamar Klein Node.js", 20, everything)}
    assert {"cand-009", "cand-009-2023"} <= found                                # the outdated CV is reachable on request
    assert "cand-009-2023" not in {h["doc_id"] for h in p.retriever.hybrid("Tamar Klein Node.js", 20, Filters())}


def test_superseded_versions_are_hidden(pipeline):
    # The outdated CV says "Backend Engineer (Node.js)"; the current one says Go.
    r = pipeline(filters=False, refuse=False, graph=False).ask("Tamar Klein Node.js", generate=False)
    assert "cand-009-2023" in {h["doc_id"] for h in r.hits}                      # the trap: with filters off, it comes back
    r = pipeline(refuse=False).ask("Tamar Klein Node.js", generate=False)
    assert r.hits and all(h["meta"]["status"] == "current" for h in r.hits)       # with filters: never


def test_graph_route_returns_every_match(pipeline):
    r = pipeline().ask("Which candidates know Kubernetes?", generate=True)
    assert r.route == "graph" and {h["doc_id"] for h in r.hits} == {"cand-003", "cand-004", "cand-009", "cand-011"}
    assert r.answer.startswith("4 candidates match “kubernetes”") and "Lina Haddad" in r.answer   # no LLM involved
    r = pipeline().ask("Who in Haifa has at least 5 years of experience?", generate=False)
    assert r.route == "graph" and r.filters == "current only, city=Haifa, years>=5"
    assert {h["doc_id"] for h in r.hits} == {"cand-003", "cand-004", "cand-008", "cand-011", "cand-014", "cand-017"}
    # the years filter really cuts: three of the four current Tel Aviv CVs have fewer than 5 years
    r = pipeline().ask("Who in Tel Aviv has at least 5 years of experience?", generate=False)
    assert r.route == "graph" and {h["doc_id"] for h in r.hits} == {"cand-009"}
    # with filters off the graph route still works: the only condition left is each candidate's own CV
    r = pipeline(filters=False).ask("Which candidates know Kubernetes?", generate=False)
    assert r.route == "graph" and r.filters == "off" and len(r.hits) == 4


def test_conversation_memory_scopes_the_search(pipeline):
    p = pipeline(refuse=False)
    first = p.ask("Which candidates know Kubernetes?", generate=False)
    previous = [h["doc_id"] for h in first.hits]
    assert set(previous) == {"cand-003", "cand-004", "cand-009", "cand-011"}
    r = p.ask("Which of them knows Kafka?", ["Which candidates know Kubernetes?"], generate=False, previous=previous)
    assert r.scope == previous and "within the previous results" in r.filters
    assert r.hits and {h["doc_id"] for h in r.hits} <= set(previous) and "cand-009" in {h["doc_id"] for h in r.hits}
    r = p.ask("Which candidates know Kafka?", ["Which candidates know Kubernetes?"], generate=False, previous=previous)
    assert r.scope == [] and {h["doc_id"] for h in r.hits} == {"cand-006", "cand-007", "cand-009"}   # no back-reference: full search
    # a singular pronoun means the person of the last answer: its top-ranked CV only
    r = p.ask("And where did he study?", ["Who made a website?"], generate=False, previous=["cand-005", "cand-005", "cand-006"])
    assert r.scope == ["cand-005"] and r.hits and all(h["doc_id"] == "cand-005" for h in r.hits)
    # memory works with filters off too: the scope is then the only condition
    r = pipeline(filters=False, refuse=False).ask("Which of them knows Kafka?", ["Which candidates know Kubernetes?"],
                                                  generate=False, previous=previous)
    assert r.filters == "within the previous results (" + ", ".join(previous) + ")"
    assert r.hits and {h["doc_id"] for h in r.hits} <= set(previous)


def test_refusal_and_evaluate(pipeline):
    p = pipeline()
    assert p.ask("zzz qqq", generate=False).refused
    out = evaluate(p, load_questions(), generate=False)
    assert out["metrics"]["stale"] == 0 and len(out["rows"]) == 15
    assert all(x["pass"] for x in out["rows"] if x["type"] in ("list", "filter"))


def test_nothing_retrieved_is_a_refusal_with_no_score(pipeline):
    r = pipeline().ask("Who has more than 20 years of experience?", generate=False)
    assert r.refused and r.hits == [] and r.relevance is None
    json.dumps(r.as_dict(), allow_nan=False)                                   # valid JSON: no Infinity in it


def test_the_llm_is_touched_only_for_a_real_rewrite(pipeline, monkeypatch):
    from cv_rag import models
    p = pipeline()
    p._llm = None                                                              # as in production: built on first use
    monkeypatch.setattr(models, "get_llm", lambda: pytest.fail("the LLM was built for a question that does not need it"))
    r = p.ask("Which candidates know Kubernetes?", generate=True)              # graph answer: no rewrite, no LLM answer
    assert r.route == "graph" and r.answer.startswith("4 candidates")
    r = p.ask("Which candidates know Kafka?", ["Which candidates know Kubernetes?"], generate=True)   # history, not a follow-up
    assert r.route == "graph" and r.how == "unchanged"


def test_follow_up_rewrite_by_the_llm(pipeline):
    llm = FakeLLM()
    r = pipeline(llm=llm).ask("What about Kafka?", ["Which candidates know Kubernetes?"], generate=True)
    assert r.how == "llm" and r.query == "Which candidates know Kubernetes, what about Kafka?"
    assert len(llm.calls) == 1 and {h["doc_id"] for h in r.hits} == {"cand-009"}   # one call (the rewrite); the graph answers


def test_an_llm_outage_is_visible_not_silent(pipeline):
    from fakes import FailingLLM

    from cv_rag.models import LLMUnavailable
    p = pipeline(llm=FailingLLM(), refuse=False)
    prepared = p.prepare("What about Kafka?", ["Which candidates know Kubernetes?"], llm=p.llm)
    assert prepared.how == "rules (LLM unavailable)" and "kubernetes" in prepared.query     # the search still runs, on the rules
    with pytest.raises(LLMUnavailable):                                        # writing the answer cannot fall back quietly
        p.ask("What did Fadi Khalil build at Cedar Payments?", generate=True)
    assert p.ask("What did Fadi Khalil build at Cedar Payments?", generate=False).hits     # retrieval alone is unaffected


def test_search_and_answer_can_be_driven_by_a_caller(pipeline):
    """The three seams an agent uses: decide the graph route itself, repeat a route, retry with other words, keep some hits."""
    p = pipeline()
    kubernetes = {"cand-003", "cand-004", "cand-009", "cand-011"}
    prepared = p.prepare("Give me everyone who knows Kubernetes")              # the rules do not see a list question here
    assert p.search(prepared).route == "hybrid" and len(p.search(prepared).hits) == 3
    by_graph = p.search(prepared, entities=[("skill", "kubernetes")])          # a caller that knows better goes to the graph
    assert by_graph.route == "graph" and {h["doc_id"] for h in by_graph.hits} == kubernetes
    assert p.answer(prepared, by_graph).answer.startswith("4 candidates match “kubernetes”")
    assert p.search(prepared, entities=[("skill", "cobol")]).route == "hybrid"  # nobody in the graph: falls through to search
    listed = p.prepare("Which candidates know Kubernetes?")
    assert p.search(listed).route == "graph" and p.search(listed, route="search").route == "hybrid"
    # A retry fetches with other words but is judged against the question that was asked, so it stays refused.
    nonsense = p.prepare("zzz qqq")
    first, retry = p.search(nonsense), p.search(nonsense, query="Kubernetes Kafka Go", route="search")
    assert first.refused and first.refusal_reason == "low_relevance" and first.hits                # kept for the caller to see
    assert retry.query == "Kubernetes Kafka Go" and retry.refused and retry.relevance == first.relevance
    assert p.answer(nonsense, retry).hits == [] and p.answer(nonsense, retry).refusal_reason == "low_relevance"
    # Keeping only some hits: the answer is written from those, and [n] is the n-th of them.
    fact = p.prepare("What did Fadi Khalil build at Cedar Payments?")
    found = p.search(fact)
    kept = p.answer(fact, found, generate=True, keep=[2, 0])
    assert [h["id"] for h in kept.hits] == [found.hits[2]["id"], found.hits[0]["id"]] and [h["rank"] for h in kept.hits] == [1, 2]
    assert kept.prompt.count("\n[") == 2 and kept.answer.startswith("[1] ")
    # What was decided in prepare() cannot be changed afterwards, and each index has its own fingerprint.
    with pytest.raises(Exception):
        fact.filters.current_only = False
    with pytest.raises(Exception):
        fact.query = "something easier"
    assert len(p.fingerprint) == 16 and p.fingerprint == pipeline().fingerprint != pipeline(chunking="naive").fingerprint


def test_evaluate_can_score_anything_that_answers(pipeline):
    p, calls = pipeline(), []

    def ask(question, *, history, previous, generate):
        calls.append((question, tuple(previous)))
        return p.ask(question, history, generate=generate, previous=previous)

    plain, wrapped = evaluate(p, load_questions()), evaluate(p, load_questions(), ask=ask, name="wrapped")
    assert wrapped["config"] == "wrapped" and wrapped["metrics"] == {**plain["metrics"], "avg_ms": wrapped["metrics"]["avg_ms"]}
    assert len(calls) == 15 and ("Which of them knows Kafka?", ("cand-003", "cand-004", "cand-009", "cand-011")) in calls


def test_a_second_program_cannot_open_the_index(indexed, tmp_path, pipeline):
    import os
    import subprocess
    import sys

    from cv_rag.index import current_dir, lock_index
    reading = pipeline()                             # this program reads the index: it holds the lock for as long as it does
    indexed = current_dir(indexed)                   # the lock belongs to a version: that is the folder a reader holds
    script = ("import sys\nsys.path.insert(0, sys.argv[1])\nfrom cv_rag.index import IndexInUse, lock_index\n"
              "try:\n    lock_index(sys.argv[2])\nexcept IndexInUse as e:\n    print(e)\n    sys.exit(3)\n")
    root = str(pathlib.Path(__file__).resolve().parents[1])
    second = subprocess.run([sys.executable, "-c", script, root, str(indexed)], capture_output=True, text=True)
    assert second.returncode == 3 and f"in use by process {os.getpid()}" in second.stdout       # this test run holds it
    lock_index(indexed)                                                        # the same program may take it again
    free = subprocess.run([sys.executable, "-c", script, root, str(tmp_path)], capture_output=True, text=True)
    assert free.returncode == 0                                                # a folder nobody holds...
    lock_index(tmp_path)                                                       # ...is free again once that program has ended
    assert reading.version == 1


def test_a_removed_cv_leaves_nothing_in_the_index(tmp_path, data_dir):
    import shutil

    from fakes import FakeEmbedder, FakeReranker

    from cv_rag.pipeline import Config, Pipeline
    data, index = tmp_path / "data", tmp_path / "index"
    shutil.copytree(data_dir, data)
    extra = data / "candidates" / "cand-777.md"
    extra.write_text("---\ndoc_id: cand-777\ncandidate_id: CAND-777\nname: Zyx Quuxington\nstatus: current\n---\n"
                     "# Zyx Quuxington\n\n## Skills\n\nFlibbertigibbet\n", encoding="utf-8")

    def stored() -> bytes:
        return b"".join(f.read_bytes() for f in sorted(index.rglob("*")) if f.is_file())

    assert Pipeline.index(data, index, embedder=FakeEmbedder())["docs"] == 26
    assert b"Quuxington" in stored() and b"Flibbertigibbet" in stored()
    extra.unlink()
    p = Pipeline(Config(), index_dir=index, embedder=FakeEmbedder(), reranker=FakeReranker())
    built = Pipeline.index(data, index, embedder=FakeEmbedder())               # a new version, beside the one that is being read
    assert built["docs"] == 25 and built["deleted_versions"] == []
    assert p.ask("Who knows Flibbertigibbet?", generate=False).hits[0]["doc_id"] == "cand-777"     # the reader is not disturbed
    assert b"Quuxington" in stored()                                           # ... and its version is still there, for now
    del p
    import gc
    gc.collect()
    assert Pipeline.index(data, index, embedder=FakeEmbedder())["docs"] == 25  # whoever comes next deletes what nobody reads
    assert b"Quuxington" not in stored() and b"Flibbertigibbet" not in stored() and b"cand-777" not in stored()
    assert sorted(x.name for x in (index / "versions").iterdir()) == ["3"]


def snapshot(r) -> dict:
    return {"query": r.query, "how": r.how, "route": r.route, "filters": r.filters, "refused": r.refused,
            "relevance": r.relevance, "scope": r.scope, "prompt": r.prompt, "answer": r.answer,
            "hits": [[h["id"], h["rank"], round(h["score"], 4), h["via"]] for h in r.hits]}


def test_ask_matches_the_golden_snapshot(pipeline, request):
    """All 15 questions, with their history replayed, in three modes. Recorded before the pipeline was split into
    prepare / search / answer, so any change in what ask() returns shows up here. Timings are not compared.
    Rewrite the file on purpose with: pytest tests/test_pipeline.py --update-golden"""
    got = {}
    for mode, llm in (("no_answer", None), ("no_llm", None), ("fake_llm", FakeLLM())):
        p = pipeline(llm=llm)
        for item in load_questions()["questions"]:
            previous = []
            for earlier in item.get("history", []):
                previous = [h["doc_id"] for h in p.ask(earlier, [], generate=False).hits]
            r = p.ask(item["question"], item.get("history", []), generate=mode != "no_answer", previous=previous)
            got[f"{mode}/{item['id']}"] = snapshot(r)
    if request.config.getoption("--update-golden"):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert got.keys() == want.keys()
    for key, fields in want.items():
        for field, value in fields.items():                                    # only what was recorded is compared
            assert got[key][field] == value, f"{key}: {field} changed"


def test_prompt_carries_the_rewritten_question(pipeline):
    p = pipeline(refuse=False)
    r = p.ask("What about Kafka?", ["Which candidates know Kubernetes?"], generate=False)
    assert r.how == "rules" and r.query != r.question
    assert r.prompt.endswith(f"Question: {r.query}")                       # the LLM reads the stand-alone question
    r = p.ask("And where did he study?", ["Who made a website?"], generate=False, previous=["cand-005"])
    assert r.scope == ["cand-005"] and r.prompt.endswith("Question: And where did he study?")   # memory: as typed
