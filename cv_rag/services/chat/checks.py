"""The finish rules: what is checked in the chat agent's answer before it is shown. The agent decides and writes;
these guard against harm only (an invented fact about a person, a link planted in a CV), never against its judgment.

  1. citations    "[2, 3]" and "[2-4]" become "[2][3]" and "[2][3][4]"; a number that points at no passage is
                  removed; the passages cited are kept, each once, and numbered again from [1], so [n] is always the
                  n-th passage shown.
  2. candidates   whatever the kind of answer: every candidate it names (by id, full name or a name only they have) is
                  cited at least once with one of their OWN passages, and no sentence or list item cites only passages
                  of people it does not name (uncited_people: the agent asks once more, then a warning line). Per
                  answer, not per sentence: "The best fit is Tamar Klein." needs no citation when her facts have one.
  3. ranking      when the turn counted candidates against a job (match_job), the counted ranking is added as one line
                  at the end, each name with its Profile passage cited: the agent may present, weigh and comment as it
                  judges, and the reader still sees what the CVs hold.
  4. marker       first line: "Not from the CVs: general knowledge." (general), "Partly general knowledge: only the
                  cited parts come from the CVs." (mixed, or general with citations), "Not from the CVs: no passage is
                  cited." (an answer that speaks of candidates and cites nothing, counted: chat: uncited). No marker for
                  "chat" (greetings, thanks, the conversation itself) or "ask_back". Then the fairness rule's notes.
  5. not_in_cvs   the agent's own words, marked as a refusal (refused, refusal_reason "not_in_cvs").
  6. sanitize     policy.sanitize_answer, with the passages kept.
"""
from __future__ import annotations

import re

from ...pipeline import REFUSAL
from ...policy import sanitize_answer
from ..matching import one_per_bracket

CITE = re.compile(r"\[(\d{1,4})\]")
LIST_ITEM = re.compile(r"^(?P<indent>\s*)(?:[-*•+]|\d{1,2}[.)])\s+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"“(\[])")
GENERAL = "*Not from the CVs: general knowledge.*"
MIXED = "*Partly general knowledge: only the cited parts come from the CVs.*"
UNCITED = "*Not from the CVs: no passage is cited.*"
WARNING = "*Some candidates below are named without a citation of their own CV: check what is said about them.*"


class People:
    """The candidates' names, to find who a sentence is about: ids, full names, and first or last names that only one
    candidate has. `docs[candidate id]` = every doc id of that candidate (an older CV too)."""

    def __init__(self, pipeline):
        names, self.docs = {}, {}
        for c in pipeline.chunks:
            cid, name = c["meta"].get("candidate_id"), c["meta"].get("name")
            if cid and name:
                names[cid] = name
                self.docs.setdefault(cid, set()).add(c["doc_id"])
        self.names = names
        parts: dict[str, set] = {}
        for cid, name in names.items():
            for part in {name.split()[0], name.split()[-1]}:
                parts.setdefault(part.lower(), set()).add(cid)
        self.patterns = {}
        for cid, name in names.items():
            words = [re.escape(cid), re.escape(name)] + [re.escape(part) for part in {name.split()[0], name.split()[-1]}
                                                          if len(parts[part.lower()]) == 1]
            self.patterns[cid] = re.compile(r"(?<![\w-])(?:" + "|".join(words) + r")(?![\w-])", re.I)

    def named(self, text: str) -> set[str]:
        return {cid for cid, pattern in self.patterns.items() if pattern.search(text)}


def units(text: str) -> list[str]:
    """The parts of an answer that one citation rule is checked on: a list item with everything indented under it,
    or one sentence of a paragraph."""
    out, item, indent = [], None, 0

    def close():
        nonlocal item
        if item:
            out.append("\n".join(item))
        item = None
    for line in text.splitlines():
        bullet = LIST_ITEM.match(line)
        if not line.strip():
            close()
        elif bullet and (item is None or len(bullet.group("indent")) <= indent):
            close()
            item, indent = [line], len(bullet.group("indent"))
        elif item is not None and (bullet or line[:1].isspace()):
            item.append(line)                               # under the item: its reason, its sub-points
        else:
            close()
            out += [s for s in SENTENCE_END.split(line.strip()) if s.strip()]
    close()
    return out


def valid_numbers(text: str, count: int) -> list[int]:
    return [n for n in (int(x) for x in CITE.findall(text)) if 1 <= n <= count]


def uncited_people(text: str, hits: list[dict], people: People) -> list[str]:
    """What is wrong with the answer's citations, one line each ([] = nothing): a candidate it names whom no citation
    of their own supports, and a part that names candidates but cites only other people's passages."""
    text = one_per_bracket(text)
    everywhere = {hits[n - 1]["doc_id"] for n in valid_numbers(text, len(hits))}
    bad, named_anywhere = [], set()
    for unit in units(text):
        cited = {hits[n - 1]["doc_id"] for n in valid_numbers(unit, len(hits))}
        named = people.named(CITE.sub("", unit))
        named_anywhere |= named
        if named and cited and not any(people.docs.get(cid, set()) & cited for cid in named):
            bad.append("cites only other people's passages: " + " ".join(unit.split())[:240])
    for cid in sorted(cid for cid in named_anywhere if not people.docs.get(cid, set()) & everywhere):
        bad.append(f"{people.names[cid]} ({cid}) is named, and none of their own passages is cited")
    return bad


def ranking_line(match: dict) -> str:
    """The counted ranking in one line: who, in which order, what each one misses, and each one's source."""
    return (f"*Counted from the CVs for {match['label']} ({match['counted']}; {match['meet']} of {match['total']} meet "
            f"every requirement): "
            + " · ".join(f"{n}. {name}{f' [{cite}]' if cite else ''} ({state})" for n, name, state, cite in match["ranking"])
            + ".*")


def finish(text: str, kind: str, hits: list[dict], people: People, match: dict | None, notes: list[str],
           warn: bool = False) -> tuple[str, list[dict], bool, str | None, list[str]]:
    """(the answer as shown, the passages kept, refused, refusal reason, fallbacks)."""
    falls = []
    text = (text or "").strip() or (REFUSAL if kind == "not_in_cvs" else "")
    if match and match["ranking"] and kind != "not_in_cvs":   # with its citations, numbered with the answer's
        text = f"{text}\n\n{ranking_line(match)}"
    text = one_per_bracket(text)
    numbers = list(dict.fromkeys(valid_numbers(text, len(hits))))
    text = CITE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(hits) else "", text)
    if match:                                                  # a ranking: its people's passages in the counted order first
        rank, first = {doc: i for i, doc in enumerate(match["order"])}, {n: i for i, n in enumerate(numbers)}
        numbers.sort(key=lambda n: (rank.get(hits[n - 1]["doc_id"], len(rank)), first[n]))
    new = {old: i for i, old in enumerate(numbers, 1)}
    text = CITE.sub(lambda m: f"[{new[int(m.group(1))]}]", text)
    kept = [dict(hits[old - 1], rank=i) for i, old in enumerate(numbers, 1)]
    for h in kept:
        h.setdefault("score", None)
        h.setdefault("via", "")
    lead = []
    if kind == "general" and not kept:
        lead.append(GENERAL)
    elif kind in ("general", "mixed"):                         # "general" with citations IS mixed
        lead.append(MIXED)
    elif not kept and (kind == "cvs" or people.named(CITE.sub("", text))) and kind != "not_in_cvs":
        lead.append(UNCITED)                                   # it speaks of the CVs, or of candidates, and cites nothing
        falls.append("chat: uncited")
    if warn:
        lead.append(WARNING)
    answer = "\n\n".join(lead + notes + [text or "…"])
    refused = kind == "not_in_cvs"
    return sanitize_answer(answer, kept), kept, refused, "not_in_cvs" if refused else None, falls
