"""Cut a CV into chunks that still make sense on their own.

Why not fixed-size chunks? A CV has natural units: Summary, Skills, Experience, Education.
Cutting every N characters splits a job in half and separates a skill list from the name it
belongs to. So: one chunk per Markdown section, split further only when a section is long.

Why a context prefix? The chunk "Go, PostgreSQL, Kafka, Kubernetes" doesn't say WHOSE skills these
are. The embedding of that text can't match "Which candidates know Kubernetes?" to a person. So the
text that gets embedded and keyword-indexed is "Tamar Klein (CAND-009) · Backend Engineer › Skills"
+ the chunk. The displayed text stays clean.
"""
from __future__ import annotations

import re

from .documents import Document

HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.M)
SEPARATORS = ["\n\n", "\n", ". ", " "]
MAX_SECTION = 700            # characters; a longer section is split at paragraph / line / sentence breaks


def recursive(text: str, size: int = MAX_SECTION, seps: list[str] | None = None) -> list[str]:
    """Split on the biggest natural break first, then pack pieces back up to `size`."""
    seps = SEPARATORS if seps is None else seps
    if len(text) <= size:
        return [text] if text.strip() else []
    if not seps:
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = [p for p in text.split(sep) if p.strip()]
    if len(parts) == 1:
        return recursive(text, size, rest)
    pieces = [q for p in parts for q in ([p] if len(p) <= size else recursive(p, size, rest))]
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(sep) + len(p) > size:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}{sep}{p}" if cur else p
    return [c.strip() for c in chunks + [cur] if c.strip()]


def by_sections(text: str, max_size: int = MAX_SECTION) -> list[tuple[str, str]]:
    """(section title, text) pairs. The level-1 heading is the document title: its body is 'Profile'."""
    matches = list(HEADING.finditer(text))
    if not matches:
        return [("", piece) for piece in recursive(text, max_size)]
    out = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if not body:
            continue
        title = "Profile" if len(m.group(1)) == 1 else m.group(2).strip()
        out += [(title, piece) for piece in recursive(body, max_size)]
    return out


def context_prefix(meta: dict, section: str) -> str:
    """'Lina Haddad (CAND-004) · Machine Learning Engineer › Skills'."""
    who = meta.get("name") or meta.get("title") or meta.get("doc_id", "")
    if meta.get("candidate_id"):
        who += f" ({meta['candidate_id']})"
    if meta.get("headline"):
        who += f" · {meta['headline']}"
    return f"{who} › {section}" if section else who


def chunk_metadata(doc: Document, section: str) -> dict:
    """Flat metadata for the vector DB (str / int / bool only: Chroma metadata can't hold lists).
    These are the fields the filters and the graph read: who, where, how many years, which version."""
    meta = {"doc_id": doc.doc_id, "source": doc.source, "section": section}
    for key in ("candidate_id", "name", "headline", "location", "years", "status", "updated"):
        if doc.meta.get(key) not in (None, ""):
            meta[key] = doc.meta[key]
    return meta


def chunk_document(doc: Document, max_size: int = MAX_SECTION, contextual: bool = True) -> list[dict]:
    chunks = []
    for i, (section, text) in enumerate(by_sections(doc.text, max_size)):
        meta = chunk_metadata(doc, section)
        prefix = context_prefix(doc.meta | {"doc_id": doc.doc_id}, section)
        chunks.append({"id": f"{doc.doc_id}#{i}", "doc_id": doc.doc_id, "source": doc.source, "section": section,
                       "text": text, "context": f"{prefix}\n{text}" if contextual else text, "meta": meta})
    return chunks


def chunk_documents(docs: list[Document], max_size: int = MAX_SECTION, contextual: bool = True) -> list[dict]:
    return [c for d in docs for c in chunk_document(d, max_size, contextual)]
