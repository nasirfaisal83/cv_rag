"""OpenSearch, offline: the queries as dicts, the third filter renderer, and the engine objects over a fake client.

What needs a real OpenSearch is in test_integration.py (pytest -m integration).
"""
import itertools
import json
import re

import pytest
from fakes import FakeEmbedder

from cv_rag import index as index_module
from cv_rag.filters import Filters
from cv_rag.index import STOP, tokenize
from cv_rag.pipeline import Config, Pipeline
from cv_rag.services.opensearch import index_config, query_builder
from cv_rag.services.opensearch.client import OpenSearchKeywords, OpenSearchUnavailable, OpenSearchVectors, engines
from cv_rag.settings import get_settings

CITIES = (None, "Haifa", "Tel Aviv", "Nazareth", "Nowhere")


# ---------------------------------------------------------------- the three renderers of one rule
def chroma_allows(where, meta) -> bool:
    """What Chroma does with a `where` (only the operators to_where() writes)."""
    if where is None:
        return True
    if "$and" in where:
        return all(chroma_allows(part, meta) for part in where["$and"])
    (key, cond), = where.items()
    value = meta.get(key)
    if isinstance(cond, dict):
        (op, arg), = cond.items()
        return {"$gte": lambda: isinstance(value, int) and value >= arg, "$in": lambda: value in arg,
                "$nin": lambda: value not in arg}[op]()
    return value == cond


def opensearch_allows(flt, meta) -> bool:
    """What OpenSearch does with a filter (only the clauses to_opensearch() writes; fields as index_config.document)."""
    if flt is None:
        return True
    for clause in flt["bool"]["filter"]:
        if clause == {"bool": {"must_not": [{"match_all": {}}]}}:
            return False                             # matches nothing
        if "bool" in clause:                         # must_not terms: "anyone else?" leaves these documents out
            (left_out,) = clause["bool"]["must_not"]
            (field, arg), = left_out["terms"].items()
            if meta.get(field) in arg:
                return False
            continue
        (kind, body), = clause.items()
        (field, arg), = body.items()
        value = meta.get(field) if field != "years" or isinstance(meta.get(field), int) else None
        if kind == "term" and value != arg:
            return False
        if kind == "terms" and value not in arg:
            return False
        if kind == "range" and not (value is not None and value >= arg["gte"]):
            return False
    return True


def test_the_three_renderers_agree_on_every_chunk_and_every_filter(pipeline):
    chunks = pipeline().chunks + pipeline(chunking="naive").chunks
    metas = [c["meta"] for c in chunks] + [{"doc_id": "x"}, {"doc_id": "x", "status": "superseded", "years": "7"}]   # odd ones too
    ids = sorted({c["doc_id"] for c in chunks})
    filters = [Filters(current_only=current, city=city, min_years=years, doc_id=doc, exclude=left_out)
               for current, city, years, doc, left_out in itertools.product(
                   (True, False), CITIES, (None, 0, 3, 5, 7, 40),
                   (None, "cand-004", "cand-009-2023", ["cand-004", "cand-009", "cand-009-2023"], ids[:7]),
                   ((), ("cand-004", "cand-009-2023", "cand-004")))]
    checked = 0
    for flt in filters:
        where, os_filter = flt.to_where(), flt.to_opensearch()
        for meta in metas:
            document = index_config.document({"doc_id": meta.get("doc_id"), "context": "", "meta": meta}, [0.0]) | {"meta": meta}
            assert flt.allows(meta) == chroma_allows(where, meta) == opensearch_allows(os_filter, document), (flt, meta)
            checked += 1
    assert checked > 90_000 and Filters(current_only=False).to_opensearch() is None


# ---------------------------------------------------------------- the queries
def test_the_filter_is_inside_both_queries_and_absent_when_there_is_none():
    flt = Filters(city="Haifa", min_years=5).to_opensearch()
    vector = query_builder.vector_query([0.1, 0.2], 20, flt)
    assert vector["query"]["knn"]["vector"]["filter"] == flt and vector["size"] == 20 and vector["_source"] is False
    assert vector["query"]["knn"]["vector"]["method_parameters"]["ef_search"] >= 50                 # exact on our size (measured)
    assert query_builder.vector_query([0.1], 500, None)["query"]["knn"]["vector"]["method_parameters"]["ef_search"] >= 500
    keyword = query_builder.keyword_query("kubernetes", 20, flt)
    assert keyword["query"]["bool"]["filter"] == [flt] and keyword["query"]["bool"]["must"] == [{"match": {"context": "kubernetes"}}]
    assert "filter" not in query_builder.vector_query([0.1], 3, None)["query"]["knn"]["vector"]
    assert "filter" not in query_builder.keyword_query("x", 3, None)["query"]["bool"]


def test_the_index_cuts_words_as_tokenize_does():
    analysis = index_config.body()["settings"]["analysis"]
    pattern = analysis["tokenizer"]["cv_words"]
    assert pattern["group"] == 0 and pattern["flags"] == "CASE_INSENSITIVE"
    assert re.findall(pattern["pattern"], "CAND-004 knows Power-BI, k8s and C++".lower()) == ["cand-004", "knows", "power-bi", "k8s", "and", "c"]
    assert set(analysis["filter"]["cv_stop"]["stopwords"]) == STOP and analysis["analyzer"]["cv_text"]["filter"] == ["lowercase", "cv_stop"]
    assert tokenize("CAND-004 knows Power-BI, k8s and C++") == ["cand-004", "knows", "power-bi", "k8s", "c"]
    similarity = index_config.body()["settings"]["index"]["similarity"]["default"]
    assert similarity == {"type": "BM25", "k1": 1.5, "b": 0.75}                               # the in-memory index's k1 and b
    mapping = index_config.body(64)["mappings"]
    assert mapping["properties"]["vector"]["dimension"] == 64 and mapping["dynamic"] == "strict"
    assert mapping["_source"] == {"excludes": ["vector"]}


def test_index_names_belong_to_one_index_folder_and_version():
    assert index_config.index_name("AbC", 3, "sections") == "cv_rag-abc-v3-sections"
    assert index_config.version_of("cv_rag-abc-v12-naive") == 12 and index_config.version_of("cv_rag-abc") is None
    assert index_config.pattern_of("AbC") == "cv_rag-abc-v*"


# ---------------------------------------------------------------- the engines over a fake client
class FakeClient:
    def __init__(self, ids=(), fail=None, count=None):
        self.ids, self.fail, self.bodies, self.counted = list(ids), fail, [], count

    def search(self, index, body):
        self.bodies.append(body)
        if self.fail:
            raise self.fail
        return {"hits": {"hits": [{"_id": i, "_score": 0.9 - n / 100} for n, i in enumerate(self.ids)]}}

    def count(self, index, body):
        if self.fail:
            raise self.fail
        return {"count": self.counted}


def test_only_passages_of_this_version_that_the_filter_allows_are_handed_out(pipeline):
    chunks = pipeline().chunks
    old = next(c for c in chunks if c["meta"]["status"] == "superseded")
    current = [c for c in chunks if c["meta"]["status"] == "current"][:3]
    fake = FakeClient([current[0]["id"], "cand-999#0", old["id"], current[1]["id"]])      # an unknown id; an outdated one
    keywords = OpenSearchKeywords(fake, "cv_rag-x-v1-sections", chunks)
    hits = keywords.find("anything", 20, Filters())
    assert [h["id"] for h in hits] == [current[0]["id"], current[1]["id"]] and [h["rank"] for h in hits] == [1, 2]
    assert hits[0]["text"] == current[0]["text"] and hits[0]["via"] == "keyword"
    assert fake.bodies[0]["query"]["bool"]["filter"] == [Filters().to_opensearch()]
    vectors = OpenSearchVectors(fake, "cv_rag-x-v1-sections", chunks, FakeEmbedder())
    found = vectors.find("anything", 4)              # no filter asked: the outdated passage is not hidden, the unknown one is
    assert [h["id"] for h in found] == [current[0]["id"], old["id"], current[1]["id"]]
    assert {h["via"] for h in found} == {"vector"} and found[0]["score"] == pytest.approx(2 * 0.9 - 1)          # Chroma's scale


def test_an_opensearch_that_fails_says_so_and_never_repeats_the_question(pipeline):
    class NotFound(Exception):
        status_code = 404
    chunks = pipeline().chunks
    with pytest.raises(OpenSearchUnavailable, match="python -m cv_rag ingest"):
        OpenSearchKeywords(FakeClient(fail=NotFound()), "cv_rag-x-v1-sections", chunks).find("Lina Haddad salary", 3)
    with pytest.raises(OpenSearchUnavailable) as error:
        OpenSearchVectors(FakeClient(fail=ConnectionError("refused: Lina Haddad salary")), "n", chunks, FakeEmbedder()).find("Lina Haddad salary", 3)
    assert "Lina" not in str(error.value) and "ConnectionError" in str(error.value)


def test_a_pipeline_on_opensearch_needs_it_set_up_and_whole(pipeline, indexed, monkeypatch):
    with pytest.raises(OpenSearchUnavailable, match="CV_RAG_OPENSEARCH_URL"):
        Pipeline(Config(backend="opensearch"), index_dir=indexed, embedder=FakeEmbedder())
    with pytest.raises(ValueError, match="'local' or 'opensearch'"):
        Pipeline(Config(backend="elastic"), index_dir=indexed, embedder=FakeEmbedder())
    from cv_rag.services.opensearch import client as module
    monkeypatch.setattr(module, "client", lambda: FakeClient(count=5))                     # it holds 5 passages, not 119
    with pytest.raises(OpenSearchUnavailable, match="not the one cv_rag built"):
        engines("abc", 1, "sections", pipeline().chunks, FakeEmbedder())


def test_a_pipeline_that_could_not_open_opensearch_leaves_its_version_to_others(tmp_path, data_dir, monkeypatch, no_network):
    """Checked from ANOTHER process: inside one process the lock is taken again without asking (found by the review)."""
    import gc
    import subprocess
    import sys

    from cv_rag.index import current_dir
    from cv_rag.pipeline import ROOT
    from cv_rag.services.ingestion import ingest
    index = tmp_path / "index"
    ingest(data_dir, index, FakeEmbedder())
    monkeypatch.setenv("CV_RAG_OPENSEARCH_URL", "https://127.0.0.1:1")
    get_settings.cache_clear()
    try:
        with pytest.raises(OpenSearchUnavailable):
            Pipeline(Config(backend="opensearch"), index_dir=index, embedder=FakeEmbedder())
    finally:
        get_settings.cache_clear()
    gc.collect()
    script = ("import sys\nsys.path.insert(0, sys.argv[1])\nfrom cv_rag.index import IndexInUse, lock_index\n"
              "try:\n    lock_index(sys.argv[2])\nexcept IndexInUse:\n    sys.exit(3)\n")
    other = subprocess.run([sys.executable, "-c", script, str(ROOT), str(current_dir(index))], capture_output=True, text=True)
    assert other.returncode == 0, other.stdout + other.stderr
    no_network.clear()                               # the attempt to reach OpenSearch was the point


def test_the_engine_comes_from_cv_rag_search_and_is_in_every_rung_alike(monkeypatch):
    from dataclasses import asdict

    from cv_rag.pipeline import LADDER
    assert Config().backend == "local" and {c.backend for c in LADDER} == {"local"}
    monkeypatch.setenv("CV_RAG_SEARCH", "OpenSearch")
    assert Config().backend == "opensearch"
    assert "backend" in asdict(Config())             # so the cache key holds it (test_cache loops over Config's fields)



# ---------------------------------------------------------------- what the review of this phase found, each with its test
def test_words_are_cut_by_ascii_rules_only_as_opensearch_does():
    assert tokenize("\u212aubernetes") == ["ubernetes"]                    # the Kelvin sign is not a "k" to OpenSearch
    assert tokenize("AYD\u0130N DEM\u0130R") == ["ayd", "n", "dem", "r"]    # nor is "İ" an "i"
    assert tokenize("Straße MÜLLER Kubernetes") == ["stra", "e", "m", "ller", "kubernetes"]
    from cv_rag.index import BM25
    chunks = [{"id": "a", "context": "kubernetes helm", "meta": {}}, {"id": "b", "context": "שלום עולם", "meta": {}},
              {"id": "c", "context": "python", "meta": {}}]
    bm = BM25(chunks)                                # a passage with no ASCII word counts nowhere, as in Lucene
    assert bm.avg == 1.5 and bm.idf["python"] == pytest.approx(__import__("math").log((2 - 1 + 0.5) / (1 + 0.5) + 1))


def test_an_index_id_is_never_a_pattern_and_the_url_is_never_plain_http(monkeypatch):
    from cv_rag.services.opensearch.client import checked_id, client
    assert checked_id("a" * 32) == "a" * 32
    for bad in ("*", "", "abc", "a" * 31 + "*", "A" * 32):
        with pytest.raises(ValueError):
            checked_id(bad)
    for url in ("http://127.0.0.1:9200", "127.0.0.1:9200", "opensearch:9200"):
        monkeypatch.setenv("CV_RAG_OPENSEARCH_URL", url)
        get_settings.cache_clear()
        with pytest.raises(OpenSearchUnavailable, match="https://"):
            client()
    get_settings.cache_clear()


def test_a_years_filter_beyond_opensearchs_integers_matches_nothing_and_a_long_question_is_cut():
    flt = Filters(min_years=2 ** 31).to_opensearch()
    assert {"bool": {"must_not": [{"match_all": {}}]}} in flt["bool"]["filter"]
    assert opensearch_allows(flt, {"status": "current", "years": 7}) is False and not Filters(min_years=2 ** 31).allows({"status": "current", "years": 7})
    assert Filters(min_years=2 ** 31 - 1).to_opensearch()["bool"]["filter"][1] == {"range": {"years": {"gte": 2 ** 31 - 1}}}
    long_question = " ".join(f"word{n}" for n in range(1500))
    text = query_builder.keyword_query(long_question, 20, None)["query"]["bool"]["must"][0]["match"]["context"]
    assert len(text.split()) == query_builder.MAX_WORDS <= 1024
    assert query_builder.keyword_query("Who knows Kubernetes?", 3, None)["query"]["bool"]["must"][0]["match"]["context"] == "Who knows Kubernetes?"


def test_a_failed_write_says_what_failed_and_never_carries_cv_text(pipeline, monkeypatch):
    from cv_rag.services.opensearch import client as module
    chunks = pipeline().chunks[:3]

    class Indices:
        def exists(self, index):
            return False

        def create(self, index, body):
            assert body["mappings"]["_meta"]["layout"] == index_config.layout()

    class Connection:
        indices = Indices()

        def count(self, index):
            return {"count": 1}

    def failing_bulk(connection, actions, **kwargs):
        docs = list(actions)
        assert {a["_op_type"] for a in docs} == {"create"} and kwargs["raise_on_error"] is False
        return 1, [{"create": {"_id": d["_id"], "error": {"type": "mapper_parsing_exception", "reason": "…"}, "data": d["_source"]}}
                   for d in docs[1:]]
    monkeypatch.setattr(module, "client", lambda: Connection())
    monkeypatch.setattr("opensearchpy.helpers.bulk", failing_bulk)
    with pytest.raises(OpenSearchUnavailable) as error:
        module.write_index("a" * 32, 1, "sections", chunks, [[0.1] * 4] * 3)
    message = str(error.value)
    assert "refused 2 of 3" in message and "mapper_parsing_exception" in message and chunks[1]["id"] in message
    assert all(c["text"][:30] not in message for c in chunks) and "Haifa" not in message


def test_a_search_opensearch_refuses_is_not_called_an_outage(api, monkeypatch):
    from apitools import AUTH, FACT

    from cv_rag.api.answering import code_of
    from cv_rag.services.opensearch.client import OpenSearchRefused
    assert code_of(OpenSearchRefused("x")) == "search_refused" and code_of(OpenSearchUnavailable("x")) == "search_unavailable"
    client, holder = api(raise_errors=False)

    def refused(*args, **kwargs):
        raise OpenSearchRefused("OpenSearch refused the search (HTTP 400)")
    monkeypatch.setattr(holder.pipeline, "ask", refused)
    reply = client.post("/api/v1/search", json=FACT, headers=AUTH)
    assert reply.status_code == 500 and reply.json()["error"]["code"] == "internal_error"

    def down(*args, **kwargs):
        raise OpenSearchUnavailable("OpenSearch cannot answer (ConnectionError)")
    monkeypatch.setattr(holder.pipeline, "ask", down)
    reply = client.post("/api/v1/search", json=FACT, headers=AUTH)
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "search_unavailable"


def test_an_opensearch_that_cannot_be_asked_neither_blocks_ingest_nor_makes_it_rebuild(tmp_path, data_dir, monkeypatch, no_network):
    import shutil

    from cv_rag.services.ingestion import ingest
    data, index = tmp_path / "data", tmp_path / "index"
    shutil.copytree(data_dir, data)
    assert ingest(data, index, FakeEmbedder())["opensearch"] == "off"
    monkeypatch.setenv("CV_RAG_OPENSEARCH_URL", "https://127.0.0.1:1")           # set, but nothing answers there
    get_settings.cache_clear()
    from cv_rag.services.opensearch import client as module
    module._CLIENTS.clear()
    try:
        out = ingest(data, index, FakeEmbedder())
        assert not out["built"] and out["opensearch"].startswith("not checked")    # cannot tell: no pointless rebuild
        (data / "candidates" / "cand-020.md").unlink()
        out = ingest(data, index, FakeEmbedder())
        assert out["built"] and out["opensearch"].startswith("not filled")         # a removed CV is still removed
        assert "cand-020" not in {c["doc_id"] for c in Pipeline(Config(), index_dir=index, embedder=FakeEmbedder()).chunks}
    finally:
        module._CLIENTS.clear()
        get_settings.cache_clear()
    no_network.clear()                               # the attempts above were the point
