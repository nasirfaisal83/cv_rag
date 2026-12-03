"""The two queries, as plain dicts. Pure functions: a test reads them without a server.

The filter goes INSIDE both queries. For the vector search that matters: a filter applied after finding the 20
nearest passages could leave fewer than 20, or none, and an outdated CV could be among the nearest. The Lucene
engine applies it while it searches.
"""
from __future__ import annotations

from ...index import tokenize


EF_SEARCH = 100                     # how many candidates HNSW keeps while it searches. Lucene's default is k itself: with
                                    # k = 20 it missed passages of the exact top 20 for 6 of 30 questions (measured); from
                                    # 50 on it found them all. Chroma's default already does.


def vector_query(vector, k: int, flt: dict | None) -> dict:
    knn = {"vector": [float(x) for x in vector], "k": k, "method_parameters": {"ef_search": max(EF_SEARCH, k)}}
    if flt:
        knn["filter"] = flt
    return {"size": k, "_source": False, "query": {"knn": {"vector": knn}}}


MAX_WORDS = 1000                    # OpenSearch makes one clause per word and refuses more than 1024 (max_clause_count)


def keyword_query(text: str, k: int, flt: dict | None) -> dict:
    """A question longer than MAX_WORDS words is searched by its first MAX_WORDS (the API's limit of 1000 characters
    never comes near; a pasted text from the command line can)."""
    words = tokenize(text)
    if len(words) > MAX_WORDS:
        text = " ".join(words[:MAX_WORDS])
    query: dict = {"bool": {"must": [{"match": {"context": text}}]}}
    if flt:
        query["bool"]["filter"] = [flt]
    return {"size": k, "_source": False, "query": query}
