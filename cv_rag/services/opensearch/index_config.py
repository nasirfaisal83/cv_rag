"""The layout of an OpenSearch index of cv_rag: what is searched, how text is cut into words, how vectors are compared.

The analyzer must cut text exactly as index.tokenize does, or the keyword engine would not be the same engine:
  tokenize(text) = the matches of [a-z0-9]+(?:-[a-z0-9]+)* in text.lower(), without the stop words
here: a pattern tokenizer that keeps the whole match (group 0, so "cand-004" and "power-bi" stay one word), then
lowercase, then the same stop words. tests/test_integration.py compares the two on every chunk.
"""
from __future__ import annotations

from ...index import STOP

DIMENSIONS = 384                    # all-MiniLM-L6-v2
PREFIX = "cv_rag-"                  # the only indexes the cv_rag user may touch (docker/opensearch-security/roles.yml)
FILTERED = ("doc_id", "status", "location", "years")      # what Filters.to_opensearch() filters on


def index_name(identity: str, version: int, chunking: str) -> str:
    """cv_rag-<index id>-v<version>-<chunking>. A pipeline asks its own version by this name: never an alias, so the
    passages it finds always match the chunks.json it reads."""
    return f"{PREFIX}{identity}-v{int(version)}-{chunking}".lower()


def pattern_of(identity: str) -> str:
    return f"{PREFIX}{identity}-v*".lower()


def version_of(name: str) -> int | None:
    """The version number in an index name, or None."""
    try:
        return int(name.rsplit("-v", 1)[1].split("-", 1)[0])
    except (IndexError, ValueError):
        return None


def layout() -> str:
    """A hash of what body() builds, kept in each index's mapping (_meta.layout). An index OpenSearch made by itself,
    or one built by code with other settings, has another (or none), and is then not used: `ingest` builds again."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(_body(DIMENSIONS), sort_keys=True).encode()).hexdigest()[:16]


def body(dimensions: int = DIMENSIONS, k1: float = 1.5, b: float = 0.75) -> dict:
    """Settings and mapping of one index. One shard, no replica: one node, and BM25's statistics are then exact."""
    built = _body(dimensions, k1, b)
    built["mappings"]["_meta"] = {"layout": layout()}
    return built


def _body(dimensions: int = DIMENSIONS, k1: float = 1.5, b: float = 0.75) -> dict:
    return {
        "settings": {
            "index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0,
                      "similarity": {"default": {"type": "BM25", "k1": k1, "b": b}}},
            "analysis": {
                "tokenizer": {"cv_words": {"type": "pattern", "pattern": "[a-z0-9]+(?:-[a-z0-9]+)*", "group": 0,
                                           "flags": "CASE_INSENSITIVE"}},
                "filter": {"cv_stop": {"type": "stop", "stopwords": sorted(STOP)}},
                "analyzer": {"cv_text": {"type": "custom", "tokenizer": "cv_words", "filter": ["lowercase", "cv_stop"]}},
            },
        },
        "mappings": {
            "dynamic": "strict",
            "_source": {"excludes": ["vector"]},
            "properties": {
                "context": {"type": "text", "analyzer": "cv_text"},          # what both engines search: name + section + text
                "vector": {"type": "knn_vector", "dimension": dimensions,
                           "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene"}},
                "doc_id": {"type": "keyword"},
                "status": {"type": "keyword"},
                "location": {"type": "keyword"},
                "years": {"type": "integer"},
                "meta": {"type": "object", "enabled": False},                 # kept, never searched
            },
        },
    }


def document(chunk: dict, vector) -> dict:
    """One chunk as an OpenSearch document."""
    meta = chunk["meta"]
    return {"context": chunk["context"], "vector": [float(x) for x in vector], "doc_id": chunk["doc_id"],
            "status": meta.get("status"), "location": meta.get("location"),
            "years": meta["years"] if isinstance(meta.get("years"), int) else None, "meta": meta}
