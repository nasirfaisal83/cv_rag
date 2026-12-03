"""A small knowledge graph for questions that similarity search cannot answer completely.

"Which candidates know Kubernetes?" has four correct answers. A top-3 vector search returns three
chunks, at best. A graph stores the fact as an edge, (candidate) —has_skill→ (skill), so the question
becomes "every node connected to kubernetes": all of them, with no top-K limit.

The skill vocabulary comes from the CVs' own `## Skills` sections (no hardcoded list); a candidate
gets an edge to a skill when it appears as a whole word anywhere in their current CV. Cities come
from the `location` metadata.
"""
from __future__ import annotations

import re

import networkx as nx

LIST_QUESTION = re.compile(r"^\s*(which|who|list|find|show|name|how many)\b", re.I)
# A set is wanted: a plural noun or an "all" word. "Which candidate built X?" (singular) is a normal search.
LIST_MARKERS = re.compile(r"\b(candidates|people|persons|engineers|developers|analysts|scientists|everyone|anyone|"
                          r"all|every|how many|list)\b", re.I)


def skill_vocabulary(chunks: list[dict]) -> set[str]:
    skills = set()
    for c in chunks:
        if c["section"].lower() == "skills":
            skills |= {s.strip().lower() for s in re.split(r"[,;·\n]", c["text"]) if 1 < len(s.strip()) < 40}
    return skills


def build_graph(chunks: list[dict]) -> nx.Graph:
    g = nx.Graph()
    vocab = skill_vocabulary(chunks)
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        if c["meta"].get("candidate_id") and c["meta"].get("status") == "current":      # outdated CVs never become nodes
            by_doc.setdefault(c["doc_id"], []).append(c)
    for doc_id, cs in by_doc.items():
        meta = cs[0]["meta"]
        cand = ("candidate", doc_id)
        g.add_node(cand, name=meta.get("name", doc_id), source=meta["source"])
        text = " ".join(c["text"] for c in cs).lower()
        for skill in vocab:
            if re.search(rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])", text):
                g.add_edge(cand, ("skill", skill), kind="has_skill")
        if meta.get("location"):
            g.add_edge(cand, ("city", meta["location"].lower()), kind="lives_in")
    return g


def entities_in(graph: nx.Graph, question: str) -> list[tuple[str, str]]:
    """Graph entities (skills, cities) named in the question, longest match first, no overlaps."""
    q, found, taken = question.lower(), [], []
    names = sorted((n for n in graph.nodes if n[0] in ("skill", "city")), key=lambda n: -len(n[1]))
    for node in names:
        m = re.search(rf"(?<![a-z0-9]){re.escape(node[1])}(?![a-z0-9])", q)
        if m and not any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
            found.append(node)
            taken.append((m.start(), m.end()))
    return found


def candidates_with(graph: nx.Graph, entities: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Candidates connected to EVERY named entity (the intersection), sorted by id."""
    sets = [{n for n in graph.neighbors(e) if n[0] == "candidate"} for e in entities if e in graph]
    if not sets:
        return []
    common = set.intersection(*sets)
    return sorted(common, key=lambda n: n[1])


def is_list_question(question: str, has_filters: bool = False) -> bool:
    """'Which candidates know X?' yes · 'Which candidate built X?' no · 'Who in Haifa has 5+ years?' yes (filters = a set)."""
    return bool(LIST_QUESTION.match(question)) and (bool(LIST_MARKERS.search(question)) or has_filters)
