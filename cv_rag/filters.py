"""What the question asks for, and which CV version counts: applied INSIDE retrieval, before ranking.

One Filters object produces the same rule in three forms, so every search engine agrees:
  to_where()       → a Chroma `where` clause, evaluated by the vector database itself
  allows(meta)     → a Python predicate, used by the in-memory BM25 index (and as a last check on OpenSearch's hits)
  to_opensearch()  → an OpenSearch query filter, applied inside both of its searches
A new filter must be added to all three; tests/test_opensearch_queries.py checks that they agree on every chunk.

The rule hides outdated CV versions and applies what the question states: a city, a minimum number
of years, or (conversation memory) the CVs behind the previous answer: only them ("which of them…", `doc_id`) or
everyone but them ("anyone else?", `exclude`). A chunk with no `status` does
not pass `current_only` either; `documents.load_folder` gives every document a status, so that only
guards against chunks built by hand.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)            # decided once per question in Pipeline.prepare; a retry can never loosen it
class Filters:
    current_only: bool = True        # hide `status: superseded` (old CV versions)
    city: str | None = None          # from the question: "based in Haifa"
    min_years: int | None = None     # from the question: "at least 5 years"
    doc_id: str | list[str] | None = None   # one document (graph route) or several (conversation memory: "the above")
    exclude: tuple = ()              # conversation memory: "anyone else?" leaves the previous answer's CVs out

    def doc_ids(self) -> list[str]:
        return list(self.doc_id) if isinstance(self.doc_id, (list, tuple)) else ([self.doc_id] if self.doc_id else [])

    def excluded(self) -> list[str]:
        return list(dict.fromkeys(self.exclude))

    def clauses(self) -> list[dict]:
        out = []
        if self.current_only:
            out.append({"status": "current"})
        if self.city:
            out.append({"location": self.city})
        if self.min_years is not None:
            out.append({"years": {"$gte": self.min_years}})
        ids = self.doc_ids()
        if len(ids) == 1:
            out.append({"doc_id": ids[0]})
        elif ids:
            out.append({"doc_id": {"$in": ids}})
        if self.excluded():
            out.append({"doc_id": {"$nin": self.excluded()}})
        return out

    def to_where(self) -> dict | None:
        """None means "no condition at all": Chroma rejects an empty `where` dict."""
        c = self.clauses()
        if not c:
            return None
        return c[0] if len(c) == 1 else {"$and": c}

    def to_opensearch(self) -> dict | None:
        """The same rule as an OpenSearch filter. None means no condition (the query then has no filter at all)."""
        out = []
        if self.current_only:
            out.append({"term": {"status": "current"}})
        if self.city:
            out.append({"term": {"location": self.city}})
        if self.min_years is not None:                  # beyond OpenSearch's integers no CV can match: say so, not HTTP 400
            out.append({"range": {"years": {"gte": self.min_years}}} if self.min_years <= 2 ** 31 - 1
                       else {"bool": {"must_not": [{"match_all": {}}]}})
        ids = self.doc_ids()
        if len(ids) == 1:
            out.append({"term": {"doc_id": ids[0]}})
        elif ids:
            out.append({"terms": {"doc_id": ids}})
        if self.excluded():
            out.append({"bool": {"must_not": [{"terms": {"doc_id": self.excluded()}}]}})
        return {"bool": {"filter": out}} if out else None

    def allows(self, meta: dict) -> bool:
        if self.current_only and meta.get("status") != "current":
            return False
        if self.city and meta.get("location") != self.city:
            return False
        if self.min_years is not None and not (isinstance(meta.get("years"), int) and meta["years"] >= self.min_years):
            return False
        if self.doc_id and meta.get("doc_id") not in self.doc_ids():
            return False
        if self.exclude and meta.get("doc_id") in self.excluded():
            return False
        return True

    def describe(self) -> str:
        parts = []
        if self.current_only:
            parts.append("current only")
        if self.city:
            parts.append(f"city={self.city}")
        if self.min_years is not None:
            parts.append(f"years>={self.min_years}")
        if isinstance(self.doc_id, (list, tuple)):
            parts.append("within the previous results (" + ", ".join(self.doc_id) + ")")
        if self.exclude:
            parts.append("not the previous results (" + ", ".join(self.excluded()) + ")")
        return ", ".join(parts) or "none"
