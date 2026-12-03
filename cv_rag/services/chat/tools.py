"""The chat agent's tools: thin wrappers over code that exists and is tested. The agent decides what to call and with
what; a tool does what it is asked and says plainly what it found, so the agent can judge.

  no rules on judgment   the agent may infer what the user did not say ("a backend role: Go, PostgreSQL"), choose
                         cities, years, skills and requirements itself, and read an older CV when the user asks about
                         earlier versions. Its answer says what it assumed (the prompt asks it to; the ranking line
                         shows what was counted).
  jobs                   come from the user: a description pasted or written in the chat, read by the agent into
                         requirements. The job posts saved in data/ are never used here: no tool reaches them, and
                         searches return CV passages only.
  what stays             the fairness rule (a requirement or a search that names a protected attribute is not run);
                         outdated CVs are never part of a search, a list or a ranking; a person must be exactly one
                         candidate (a name that fits two is said, never guessed); passages are numbered once per turn,
                         after the passages behind the last answer (memory.py).
  someone else           when the question asks for more people for the same request ("is there anyone else?"),
                         every person of the last answers is left out (ChatAgent.away), with the people the agent
                         leaves out itself.

A tool never raises for a bad argument: it answers with a sentence the agent can act on. A CV shown with show_cv
ends the turn (`shown`).
"""
from __future__ import annotations

import difflib
import json
import time
from dataclasses import replace

from ... import timeline
from ...filters import Filters
from ...policy import protected_attribute
from .. import matching
from ..agents.nodes.fetch_cv import passages, shown as shown_document

MAX_CVS = 8                 # whole CVs read in one turn (show and match bring their own)
KINDS = ("cvs", "general", "mixed", "not_in_cvs", "ask_back", "chat")


def _nullable(kind: str) -> dict:
    return {"type": [kind, "null"]}


_NAMES = {"type": ["array", "null"], "items": {"type": "string"}}
_GROUP = {"type": "object", "additionalProperties": False, "required": ["skill", "or_instead"],
          "properties": {"skill": {"type": "string", "description": "ONE requirement: a skill as the CVs name it, or a language"},
                         "or_instead": {"type": "array", "items": {"type": "string"},
                                        "description": "skills that would do just as well in its place; usually []"}}}
_REQUIREMENTS = {"type": "object", "additionalProperties": False,
                 "required": ["title", "places", "remote", "min_years", "must_have", "nice_to_have"],
                 "properties": {"title": {"type": "string", "description": "a short name for the job"},
                                "places": {"type": "array", "items": {"type": "string"}, "description": "cities; [] = anywhere"},
                                "remote": {"type": "boolean", "description": "whether remote work is fine"},
                                "min_years": _nullable("integer"),
                                "must_have": {"type": "array", "items": _GROUP},
                                "nice_to_have": {"type": "array", "items": _GROUP}}}


def _tool(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "strict": True, "parameters": {
        "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}}


TOOLS = [
    _tool("search_cvs", "Search the current CVs for passages about anything.",
          {"query": {"type": "string", "description": "what to look for, in plain words"},
           "people": {**_NAMES, "description": "only these candidates' CVs (full names); null = everyone"},
           "city": _nullable("string"), "min_years": _nullable("integer"),
           "leave_out": {**_NAMES, "description": "candidates to leave out (full names)"}}),
    _tool("list_candidates", "Every candidate who has a skill, lives in a city or has at least N years; no arguments = everyone.",
          {"skill": _nullable("string"), "city": _nullable("string"), "min_years": _nullable("integer"), "leave_out": _NAMES}),
    _tool("read_cv", "One candidate's whole CV as numbered passages.",
          {"person": {"type": "string", "description": "full name or id"},
           "version": {**_nullable("string"), "description": "an older CV: its year or id; null = the current CV"}}),
    _tool("show_cv", "Show the user a candidate's CV as stored. Ends the turn.",
          {"person": {"type": "string"}, "version": _nullable("string")}),
    _tool("match_job", "Rank every current candidate against a job's requirements by counting what their CVs hold.",
          {"requirements": _REQUIREMENTS,
           "leave_out": {**_NAMES, "description": "people already shown (\"anyone else?\")"}}),
    _tool("final_answer", "The answer to the user. Call it once, last.",
          {"text": {"type": "string"}, "kind": {"type": "string", "enum": list(KINDS)}}),
]
TOOL_NAMES = tuple(t["function"]["name"] for t in TOOLS)


def passage_line(n: int, h: dict) -> str:
    meta = h.get("meta", {})
    who = f"{meta['name']} ({meta['candidate_id']})" if meta.get("name") and meta.get("candidate_id") else h["doc_id"]
    older = " · an OLDER CV (superseded)" if meta.get("status") == "superseded" else ""
    return f"[{n}] {who}{older} · {h.get('section') or '-'}: {' '.join(h['text'].split())}"


class Toolbox:
    """The tools of one turn, and what they handed over. Built per question; holds no state between questions."""

    def __init__(self, pipeline, database, carried=(), away=()):
        self.p, self.db = pipeline, database
        self.away = set(away)                                   # every CV of the last answers' people, when asked for others
        self.hits: list[dict] = [dict(h) for h in carried]     # passage n is self.hits[n - 1]
        self.read = 0
        self.shown: tuple[str, list] | None = None              # (the document as the answer, its passages)
        self.match: dict | None = None                          # the last ranking: its order, its people, its line
        self.notes: list[str] = []                              # lines put at the top of the answer (the fairness rule's)
        self.steps: list[str] = []
        self.fallbacks: list[str] = []
        self.timings: dict[str, int] = {}

    # ---------------------------------------------------------------- shared
    def note(self, line: str) -> None:
        if line not in self.notes:
            self.notes.append(line)

    def number(self, hits: list[dict]) -> list[int]:
        """The number of each passage, handing over the ones not seen yet. The same chunk keeps its first number."""
        where = {h["id"]: n for n, h in enumerate(self.hits, 1)}
        out = []
        for h in hits:
            if h["id"] not in where:
                self.hits.append(dict(h, score=h.get("score"), via=h.get("via", "")))
                where[h["id"]] = len(self.hits)
            out.append(where[h["id"]])
        return out

    def listed(self, hits: list[dict]) -> str:
        return "\n".join(passage_line(n, self.hits[n - 1]) for n in self.number(hits))

    def person(self, name) -> tuple[str | None, str | None]:
        """(candidate id, None), or (None, a sentence saying what is wrong). A name that fits several candidates comes
        with each one's Profile passage, numbered, so the agent can ask "which one?" and cite them."""
        name = " ".join(str(name or "").split())
        if not name:
            return None, "No person given."
        mentions = self.db.find_candidates(f"{name} CV")
        ids = sorted({cid for m in mentions for cid in m.candidate_ids})
        if len(ids) == 1:
            return ids[0], None
        if ids:
            profiles = [self.profile_of(self.db.get_cv(cid)) for cid in ids]
            return None, (f"“{name}” fits more than one candidate: ask the user which one, or use the id.\n"
                          + self.listed([p for p in profiles if p]))
        return None, f"No candidate is called “{name}”. Use a full name or an id such as CAND-004."

    def profile_of(self, cv) -> dict | None:
        """A CV's Profile passage (its city, years and languages, as the CV says them), else its title line."""
        if cv is None:
            return None
        mine = [c for c in self.p.chunks if c["doc_id"] == cv.doc_id]
        first = next((c for c in mine if c["section"] == "Profile"), mine[0] if mine else None)
        return dict(first, score=None, via="profile") if first else passages(self.p, cv)[0]

    def people(self, names) -> tuple[list[str], str | None]:
        out = []
        for name in as_list(names):
            cid, wrong = self.person(name)
            if wrong:
                return [], wrong
            out.append(cid)
        return list(dict.fromkeys(out)), None

    def every_cv_of(self, candidate_ids) -> list[str]:
        return [d.doc_id for cid in candidate_ids for d in self.db.list_versions(cid)]

    def left_out(self, candidate_ids) -> set[str]:
        """Every CV of the people the agent leaves out, and of the last answers' people when the user asked for others."""
        return set(self.every_cv_of(candidate_ids)) | self.away

    def city(self, city) -> tuple[str | None, str | None]:
        city = " ".join(str(city or "").split())
        if not city:
            return None, None
        found = next((c for c in self.p.cities if c.lower() == city.lower()), None)
        if found is None:
            return None, f"No candidate lives in {city}. The candidates' cities: {', '.join(self.p.cities)}."
        return found, None

    @staticmethod
    def years(n) -> tuple[int | None, str | None]:
        if n is None:
            return None, None
        if matching.whole_years(n) is None:
            return None, "min_years must be a whole number of years from 0 to 60, or null."
        return n, None

    def document(self, person, version):
        """The CV asked for: the current one, or the older one of that year or id."""
        cid, wrong = self.person(person)
        if wrong:
            return None, wrong
        versions = self.db.list_versions(cid)
        version = " ".join(str(version or "").split())
        if not version:
            return versions[0], None
        doc = self.db.get_cv(cid, version)
        stored = "; ".join(f"{(v.updated or '?')[:4]} ({v.doc_id}, {v.status})" for v in versions)
        return (doc, None) if doc else (None, f"No CV of {versions[0].name} for “{version}”. Stored: {stored}.")

    def profile_number(self, doc_id: str) -> int | None:
        """The number of a candidate's Profile passage (their city and years, as the CV says them), else their first."""
        mine = [n for n, h in enumerate(self.hits, 1) if h["doc_id"] == doc_id]
        return next((n for n in mine if self.hits[n - 1].get("section") == "Profile"), mine[0] if mine else None)

    # ---------------------------------------------------------------- the tools
    def run(self, name: str, args: dict) -> str:
        started = time.perf_counter()
        with timeline.span("tool", name) as note:                       # one tool call on the question's timeline, if there is one
            try:
                text = getattr(self, f"tool_{name}")(**args)
            except (TypeError, ValueError, OverflowError, AttributeError):  # arguments of the wrong shape: the schema was not kept
                self.fallbacks.append(f"chat: bad_arguments_{name}")
                text = "The arguments do not fit this tool. Call it again with the arguments its description lists."
            if note and note["full"]:                                   # what it was asked and what it gave: full content only
                note["text"] = {"input": args, "output": text}
        self.timings[f"tool_{name}_ms"] = self.timings.get(f"tool_{name}_ms", 0) + round((time.perf_counter() - started) * 1000)
        return text

    def tool_search_cvs(self, query, people=None, city=None, min_years=None, leave_out=None) -> str:
        query = " ".join(str(query or "").split())[:300]
        self.steps.append(f"search_cvs: {query}")
        if not query:
            return "Give the words to search with."
        if protected_attribute(query):
            return "Not searched: the words name a protected attribute, and candidates are never chosen by one."
        city, wrong = self.city(city)
        years, wrong2 = self.years(min_years)
        scope_ids, wrong3 = self.people(people)
        away_ids, wrong4 = self.people(leave_out)
        if wrong or wrong2 or wrong3 or wrong4:
            return wrong or wrong2 or wrong3 or wrong4
        scope = [self.db.get_cv(cid).doc_id for cid in scope_ids]
        prepared = self.p.prepare(query)                    # no history: the words are searched as they are
        if prepared.blocked:
            return "Not searched: the fairness rule refuses these words."
        filters = Filters(current_only=True, city=city, min_years=years, doc_id=scope or None,
                          exclude=tuple(sorted(self.left_out(away_ids))))
        found = self.p.search(replace(prepared, filters=filters, scope=scope), route="search")
        hits = [h for h in found.hits if filters.allows(h["meta"]) and h["meta"].get("candidate_id")]   # CVs only
        if not hits:
            return "Nothing found in the CVs with these words and filters."
        if found.refused and not scope:
            return ("Nothing relevant: the best passage scores below the relevance threshold, so the CVs do not seem to "
                    "hold this. Try other words, or tell the user the CVs do not say.")
        return f"{len(hits)} passages, best first:\n" + self.listed(hits)

    def tool_list_candidates(self, skill=None, city=None, min_years=None, leave_out=None) -> str:
        skill = " ".join(str(skill or "").split()).lower()
        self.steps.append(f"list_candidates: {skill or 'everyone'}")
        city, wrong = self.city(city)
        years, wrong2 = self.years(min_years)
        away_ids, wrong3 = self.people(leave_out)
        if wrong or wrong2 or wrong3:
            return wrong or wrong2 or wrong3
        exclude = tuple(sorted(self.left_out(away_ids)))
        filters = Filters(current_only=True, city=city, min_years=years, exclude=exclude)
        if skill:
            if protected_attribute(skill):
                return "Not listed: that names a protected attribute, and candidates are never chosen by one."
            if ("skill", skill) not in self.p.graph:
                known = sorted(n[1] for n in self.p.graph.nodes if n[0] == "skill")
                close = difflib.get_close_matches(skill, known, 5, 0.6)
                return f"No CV lists the skill “{skill}”." + (f" Skills with a close name: {', '.join(close)}." if close else "")
            entities = [("skill", skill)] + ([("city", city.lower())] if city else [])
            # The graph itself, whatever the demo's "Graph" box says: a list is the graph's job, never a top-3 search.
            hits = self.p.retriever.graph_hits(skill, entities, filters)
            what = f" with {skill}"
        else:
            cvs = [cv for cv in self.db.current_cvs()
                   if filters.allows({"status": cv.status, "location": cv.location, "years": cv.years, "doc_id": cv.doc_id})]
            hits = [self.profile_of(cv) for cv in cvs]       # the Profile passage: city, years and languages
            what = ""
        where = (f" in {city}" if city else "") + (f" with at least {years} years" if years is not None else "")
        if not hits:
            return f"Nobody{what}{where}" + (" besides the people left out." if exclude else ".")
        return (f"{len(hits)} candidates{what}{where}: EVERY match, in this order. One passage each:\n" + self.listed(hits))

    def tool_read_cv(self, person, version=None) -> str:
        self.steps.append(f"read_cv: {person}")
        doc, wrong = self.document(person, version)
        if wrong:
            return wrong
        if self.read >= MAX_CVS:
            return f"{MAX_CVS} CVs were read in this turn already: answer from what you have."
        self.read += 1
        older = " This is an OLDER CV (superseded): say so wherever you use it." if doc.status != "current" else ""
        return f"The whole CV {doc.doc_id} of {doc.name} ({doc.candidate_id}).{older}\n" + self.listed(passages(self.p, doc))

    def tool_show_cv(self, person, version=None) -> str:
        self.steps.append(f"show_cv: {person}")
        doc, wrong = self.document(person, version)
        if wrong:
            return wrong
        self.shown = (shown_document(doc, self.db.list_versions(doc.candidate_id)), passages(self.p, doc))
        return "Shown to the user."

    def tool_match_job(self, requirements=None, leave_out=None) -> str:
        self.steps.append("match_job: requirements")
        if not isinstance(requirements, dict):
            return "Give the requirements: the job's skills, places and years, as you read them from the user."
        graph, everyone = self.p.graph, self.db.current_cvs()
        languages = sorted({lang for cv in everyone for lang in cv.languages})

        def groups(proposed):                           # one requirement each: its skill, or any skill that does instead
            return [[str(item) for item in [g.get("skill"), *as_list(g.get("or_instead"))] if isinstance(item, (str, int, float))]
                    for g in as_list(proposed) if isinstance(g, dict)]
        years = requirements.get("min_years")
        req, unusable, dropped = matching.custom_requirements(
            requirements.get("title") or "", as_list(requirements.get("places")), requirements.get("remote") is True,
            years, groups(requirements.get("must_have")), groups(requirements.get("nice_to_have")), graph, languages)
        unusable = [f"{skill} (no CV names it)" for skill in unusable]
        if years is not None and req.min_years is None:
            unusable.append(f"min_years {str(years)[:20]} (not a whole number of years)")
        for kind in dropped:                                 # the fairness rule: said to the user, never quoted
            self.note(f"Left out of the requirements: one naming a protected attribute ({kind}). "
                      f"Candidates are never chosen by one.")
        away_ids, wrong = self.people(leave_out)
        if wrong:
            return wrong
        shown_ids = self.left_out(away_ids)
        fits = matching.rank(req, everyone, graph)
        start = matching.page_after(fits, shown_ids)
        top = [f for f in fits[start:] if f.doc_id not in shown_ids][:matching.SHORTLIST]
        numbers = []
        for fit in top:                                     # each one's whole CV, in the counted order
            numbers += self.number(passages(self.p, next(cv for cv in everyone if cv.doc_id == fit.doc_id)))
        table = matching.shortlist_text(req, fits, top, self.hits, None, "", start)
        counted = "; ".join(x for x in (
            f"in {req.place}" if req.place else "",
            f"{req.min_years}+ years" if req.min_years is not None else "",
            "must have " + ", ".join(g.label() for g in req.must) if req.must else "",
            "nice to have " + ", ".join(g.label() for g in req.nice) if req.nice else "") if x) or "no requirement"
        self.match = {"order": [f.doc_id for f in top], "ids": [f.candidate_id for f in top], "counted": counted,
                      "label": req.title, "meet": sum(f.meets for f in fits), "total": len(fits),
                      "ranking": [(n, f.name, "meets every requirement" if f.meets else "missing: " + ", ".join(f.missing(req)),
                                   self.profile_number(f.doc_id)) for n, f in enumerate(top, start + 1)]}
        said = ("Not counted: " + "; ".join(unusable) + ". Tell the user.\n") if unusable else ""
        return (f"{said}Counted from the CVs (you decide how to present it; say what you assumed):\n{table}\n\n"
                "Their CVs:\n" + "\n".join(passage_line(n, self.hits[n - 1]) for n in numbers))


def as_list(value) -> list:
    """A list as a tool expects it: a list as it is, one string as a list of one, anything else as none."""
    return value if isinstance(value, list) else [value] if isinstance(value, str) and value.strip() else []


def arguments(raw: str) -> dict | None:
    """The arguments of a tool call, or None when they are not a JSON object."""
    try:
        value = json.loads(raw or "{}")
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
