"""Find candidate chunks, merge the two search engines, reorder with the cross-encoder.

  vector    embeddings: meaning, paraphrases
  keyword   BM25: exact names, IDs, tools
  hybrid    both, merged by Reciprocal Rank Fusion: score(chunk) = Σ 1 / (60 + rank in each list).
            A chunk near the top of BOTH lists wins; a chunk only one engine found still gets in.
  rerank    the cross-encoder reads (question, passage) pairs and reorders the pool. It is the most
            accurate judge we have, so its score also decides whether to refuse.
  graph     for "which candidates …" questions: every candidate linked to the named skill or city,
            each represented by their most relevant chunk.
"""
from __future__ import annotations

from dataclasses import replace

from .filters import Filters
from .graph import candidates_with
from .index import BM25, VectorStore


def rrf(*ranked_lists: list[dict], k: int = 60, top: int = 20) -> list[dict]:
    scores: dict[str, float] = {}
    best: dict[str, dict] = {}
    for hits in ranked_lists:
        for h in hits:
            scores[h["id"]] = scores.get(h["id"], 0.0) + 1.0 / (k + h["rank"])
            best.setdefault(h["id"], h)
    order = sorted(scores, key=lambda cid: -scores[cid])[:top]
    return [dict(best[cid], rank=r, score=scores[cid], via="hybrid") for r, cid in enumerate(order, 1)]


class Retriever:
    def __init__(self, store: VectorStore, bm25: BM25, reranker=None, graph=None):
        self.store, self.bm25, self.reranker, self.graph = store, bm25, reranker, graph

    # Each engine gets the Filters object and renders it itself: Chroma as a `where`, the keyword index as a predicate,
    # OpenSearch as a query filter (services/opensearch). So one rule, whatever the engine.
    def vector(self, query: str, pool: int, filters: Filters | None) -> list[dict]:
        return self.store.find(query, pool, filters)

    def keyword(self, query: str, pool: int, filters: Filters | None) -> list[dict]:
        return self.bm25.find(query, pool, filters)

    def hybrid(self, query: str, pool: int, filters: Filters | None) -> list[dict]:
        return rrf(self.vector(query, pool, filters), self.keyword(query, pool, filters), top=pool)

    def rerank(self, query: str, hits: list[dict], k: int) -> list[dict]:
        """Score every (query, passage) pair with the cross-encoder, keep the best k."""
        if not hits:
            return []
        scores = self.reranker.score(query, [h["context"] for h in hits])     # the name prefix matters here too
        order = sorted(range(len(hits)), key=lambda i: -scores[i])[:k]
        return [dict(hits[i], rank=r, score=scores[i], via=f"{hits[i]['via']} → rerank (was #{hits[i]['rank']})")
                for r, i in enumerate(order, 1)]

    def best_relevance(self, query: str, hits: list[dict]) -> float:
        """The cross-encoder's score for the best passage: the refusal signal."""
        return max(self.reranker.score(query, [h["context"] for h in hits]), default=float("-inf"))

    def graph_hits(self, query: str, entities: list[tuple[str, str]], filters: Filters | None) -> list[dict]:
        """Every candidate connected to the named entities, each shown by its best chunk for the query."""
        hits = []
        label = " + ".join(e[1] for e in entities)
        base = filters or Filters(current_only=False)                 # filters off: no condition except the candidate's own CV
        scope = set(base.doc_ids())                                   # conversation memory: only the previous candidates
        left_out = set(base.excluded())                               # or ("anyone else?") everyone but them
        for _, doc_id in candidates_with(self.graph, entities):
            if (scope and doc_id not in scope) or doc_id in left_out:
                continue
            best = self.store.find(query, 1, replace(base, doc_id=doc_id))
            if best:
                hits.append(dict(best[0], rank=len(hits) + 1, via=f"graph: {label} → {doc_id}"))
        return hits
