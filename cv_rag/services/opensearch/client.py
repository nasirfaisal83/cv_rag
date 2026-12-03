"""The connection to OpenSearch, and the two engine objects the Retriever asks for passages.

The connection is TLS, and the server's certificate is checked against our own certificate authority
(CV_RAG_OPENSEARCH_CA_FILE, made by `make secrets`): never verify_certs=False. The password comes from a file.
A server that cannot be reached is an error that says so: there is no silent fall back to the other engine, which
would change answers without a word.

Only ids and scores come back from OpenSearch. The passages themselves are taken from the version's chunks.json, the
same objects the local engine hands out, and every hit is checked once more with Filters.allows: if a renderer were
ever wrong, an outdated CV still could not come back.
"""
from __future__ import annotations

import re
import threading
import urllib.parse

from ...index import as_hit
from ...settings import ROOT, get_settings
from . import index_config, query_builder


class OpenSearchUnavailable(RuntimeError):
    """OpenSearch is not set up, cannot be reached, or does not hold this index version. The message says what to do."""


class OpenSearchRefused(OpenSearchUnavailable):
    """OpenSearch answered, and refused the request (HTTP 400). Not an outage: trying again will not help."""


ID = re.compile(r"[0-9a-f]{32}")


def checked_id(identity: str) -> str:
    """An index folder's id, as index.index_id makes them (32 hex characters). Anything else could be a pattern
    ("*") that matches other folders' indexes, so it is refused."""
    if not ID.fullmatch(identity or ""):
        raise ValueError(f"{identity!r} is not an index id (32 hex characters, as `outside-db` lists them)")
    return identity


_CLIENTS: dict[str, object] = {}
_LOCK = threading.Lock()


def configured() -> bool:
    return bool(get_settings().opensearch_url)


def client():
    """The client for CV_RAG_OPENSEARCH_URL, made once per program."""
    settings = get_settings()
    url = settings.opensearch_url
    if not url:
        raise OpenSearchUnavailable("CV_RAG_SEARCH=opensearch needs CV_RAG_OPENSEARCH_URL (and make secrets && make up-search).")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:   # a password must never travel in clear, not even by mistake
        raise OpenSearchUnavailable("CV_RAG_OPENSEARCH_URL must start with https:// (for example https://127.0.0.1:9200).")
    with _LOCK:
        if url not in _CLIENTS:
            from opensearchpy import OpenSearch
            ca = settings.opensearch_ca_file
            if ca and not ca.startswith("/"):
                ca = str(ROOT / ca)
            _CLIENTS[url] = OpenSearch(
                hosts=[{"host": parts.hostname, "port": parts.port or 9200, "scheme": parts.scheme or "https"}],
                http_auth=(settings.opensearch_user, settings.secret("opensearch_password_file") or ""),
                use_ssl=True, verify_certs=True, ca_certs=ca or None,
                ssl_show_warn=False, timeout=10, max_retries=0, retry_on_timeout=False)
        return _CLIENTS[url]


def _ask(search, name: str, body: dict) -> dict:
    try:
        return search(index=name, body=body)
    except Exception as e:  # noqa: BLE001  (opensearchpy's errors, connection errors: one type, and no query text in it)
        status = getattr(e, "status_code", None)
        if status == 404:
            raise OpenSearchUnavailable(f"OpenSearch has no index {name}. Run: python -m cv_rag ingest") from None
        if status == 400:
            raise OpenSearchRefused("OpenSearch refused the search (HTTP 400)") from None
        raise OpenSearchUnavailable(f"OpenSearch cannot answer ({type(e).__name__}"
                                    + (f", HTTP {status}" if isinstance(status, int) else "") + ")") from None


class _Engine:
    def __init__(self, connection, name: str, chunks: list[dict], via: str):
        self.client, self.name, self.via = connection, name, via
        self.by_id = {c["id"]: c for c in chunks}

    def _hits(self, reply: dict, filters, score=lambda s: s) -> list[dict]:
        hits = []
        for found in reply["hits"]["hits"]:
            chunk = self.by_id.get(found["_id"])
            if chunk is None or (filters is not None and not filters.allows(chunk["meta"])):
                continue                                # not in this version's chunks, or not allowed: never handed out
            hits.append(as_hit(chunk, score(found["_score"]), len(hits) + 1, self.via))
        return hits


class OpenSearchVectors(_Engine):
    """The vector search, as the Retriever asks it of Chroma: find(query, k, filters)."""

    def __init__(self, connection, name: str, chunks: list[dict], embedder):
        super().__init__(connection, name, chunks, "vector")
        self.embedder = embedder

    def find(self, query: str, k: int, filters=None) -> list[dict]:
        vector = self.embedder.encode([query])[0]
        reply = _ask(self.client.search, self.name, query_builder.vector_query(vector, k, filters.to_opensearch() if filters else None))
        return self._hits(reply, filters, score=lambda s: 2 * s - 1)      # Lucene's cosine score is (1 + cos) / 2: as Chroma's cos


class OpenSearchKeywords(_Engine):
    """The keyword search (BM25), as the Retriever asks it of the in-memory index: find(query, k, filters)."""

    def __init__(self, connection, name: str, chunks: list[dict]):
        super().__init__(connection, name, chunks, "keyword")

    def find(self, query: str, k: int, filters=None) -> list[dict]:
        reply = _ask(self.client.search, self.name, query_builder.keyword_query(query, k, filters.to_opensearch() if filters else None))
        return self._hits(reply, filters)


def engines(identity: str, version: int, chunking: str, chunks: list[dict], embedder):
    """(vector engine, keyword engine) for one index version, after checking that OpenSearch holds it whole."""
    if not identity:
        raise OpenSearchUnavailable("This index has no identity yet (a copied folder?). Run: python -m cv_rag ingest")
    connection = client()
    name = index_config.index_name(identity, version, chunking)
    counted = _ask(lambda index, body: connection.count(index=index, body=body), name, {"query": {"match_all": {}}})
    if counted.get("count") != len(chunks) or not _laid_out(connection, name):
        raise OpenSearchUnavailable(f"OpenSearch's index {name} is not the one cv_rag built (passages or layout). "
                                    f"Run: python -m cv_rag ingest")
    return OpenSearchVectors(connection, name, chunks, embedder), OpenSearchKeywords(connection, name, chunks)


def _laid_out(connection, name: str) -> bool:
    """Whether the index has the layout this code builds (index_config.layout()): not one OpenSearch made by itself,
    not one an older cv_rag built with other settings."""
    mapping = connection.indices.get_mapping(index=name)
    return mapping.get(name, {}).get("mappings", {}).get("_meta", {}).get("layout") == index_config.layout()


# ---------------------------------------------------------------- writing (ingest) and forgetting (the clean-up)
def write_index(identity: str, version: int, chunking: str, chunks: list[dict], vectors) -> int:
    """Make the OpenSearch index of one chunking of one version, from the chunks and the vectors Chroma got.
    Whatever goes wrong becomes OpenSearchUnavailable with the ids and the kinds of error only: opensearch-py's own
    BulkIndexError carries every failed document, i.e. CV text, in its message."""
    from opensearchpy import helpers
    connection = client()
    name = index_config.index_name(checked_id(identity), version, chunking)
    try:
        if connection.indices.exists(index=name):
            connection.indices.delete(index=name)       # a build that was interrupted: from nothing
        connection.indices.create(index=name, body=index_config.body(len(vectors[0]) if len(vectors) else index_config.DIMENSIONS))
        actions = ({"_index": name, "_id": c["id"], "_op_type": "create", "_source": index_config.document(c, v)}
                   for c, v in zip(chunks, vectors))
        _, failed = helpers.bulk(connection, actions, refresh="wait_for", chunk_size=256, raise_on_error=False,
                                 raise_on_exception=False)
        count = connection.count(index=name)["count"]
    except Exception as e:  # noqa: BLE001
        raise OpenSearchUnavailable(f"OpenSearch could not take the index {name} ({type(e).__name__})") from None
    if failed or count != len(chunks):
        kinds = sorted({(item.get("create") or {}).get("error", {}).get("type", "unknown") for item in failed or []})
        ids = [(item.get("create") or {}).get("_id") for item in (failed or [])][:5]
        raise OpenSearchUnavailable(f"OpenSearch refused {len(failed or [])} of {len(chunks)} passages of {name} "
                                    f"({', '.join(kinds) or 'count differs'}; first: {', '.join(map(str, ids))})")
    return count


def holds(identity: str, version: int, counts: dict[str, int]) -> bool:
    """Whether OpenSearch holds this version whole and as this code lays it out. False when it does not; when it
    cannot be asked (down, not ready yet), OpenSearchUnavailable: "cannot tell" is not "does not hold"."""
    connection = client()
    for chunking, n in counts.items():
        name = index_config.index_name(identity, version, chunking)
        try:
            if not connection.indices.exists(index=name):
                return False
            if connection.count(index=name)["count"] != n or not _laid_out(connection, name):
                return False
        except Exception as e:  # noqa: BLE001
            raise OpenSearchUnavailable(f"OpenSearch cannot be asked ({type(e).__name__})") from None
    return True


def indexes(identity: str | None = None) -> dict[str, int]:
    """{index name: passages} of cv_rag's indexes, of one index folder or of all."""
    pattern = index_config.pattern_of(identity) if identity else f"{index_config.PREFIX}*"
    found = client().cat.indices(index=pattern, format="json", h="index,docs.count")
    return {row["index"]: int(row["docs.count"] or 0) for row in found}


def drop_versions(identity: str, keep, below: int | None) -> list[str]:
    """Delete this index folder's OpenSearch indexes of versions OLDER than `below` (the current version) that are not
    in `keep` (the versions whose folders are on disk, read AFTER listing the indexes). Never a newer one: that is a
    build in progress, as in index.prune. OpenSearch deletes an index's files with it, so the text of a removed CV
    leaves the disk as well."""
    if not identity or not configured() or below is None:
        return []
    found = indexes(checked_id(identity))
    kept = set(keep() if callable(keep) else keep)
    gone = [name for name in found if (index_config.version_of(name) or below) < below and index_config.version_of(name) not in kept]
    for name in gone:
        client().indices.delete(index=name)
    return gone


def forget(identity: str) -> list[str]:
    """Delete every OpenSearch index of one index folder (`outside-db --forget`)."""
    if not configured():
        return []
    gone = list(indexes(checked_id(identity)))
    for name in gone:
        client().indices.delete(index=name)
    return gone
