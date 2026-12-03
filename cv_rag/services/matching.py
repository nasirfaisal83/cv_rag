"""Who fits a job post. Rules read the post, count and rank; the LLM, when there is one, only reads what the rules
cannot and writes one reason per candidate.

  the post     read by rule from its own text. "Location:" gives the place as written, the cities of it that are
               in the CVs, and whether remote work is allowed ("no remote" is not). A place in which no candidate
               lives is met by nobody, and the answer says why. "5+ years", "at least 5 years" in a must-have line
               give the minimum years, never an age ("30+ years old"). Every line under a requirements heading
               ("Must have", "Requirements", "Qualifications", "Nice to have", in any heading form) becomes GROUPS:
               a group is a set of skills (from the graph, as the list route finds them) or languages (from the CVs'
               headers), and any one of them satisfies it. A line that says "or" is one group ("Power BI or
               Tableau", "Python, Go or Java"); any other is cut at commas and "and" ("Python and PyTorch" is two).
               A skill name that is also an everyday word (go, react, excel …) counts only when written as a name.
               The same group counts once. A line that names a protected attribute (age, gender …) is not used and
               not shown to the LLM (policy.protected_attribute).
  not read     a line in which no skill of the graph and no language appears ("MLOps", "Payments domain") is "not
               checkable", and the answer says so. It is never guessed. With an LLM, ONE call per post may propose
               skills for such lines; a skill is accepted only if it is in the graph, the post does not already ask
               for it, and the word it stands for is a content word of that line (the guardrail's rule for "k8s").
               A line read that way counts when candidates are ranked, but it can never take a candidate off the list
               of those who meet the post: the LLM's reading of a vague line is less sure than a rule's, and a wrong
               reading must not hide a good candidate.
  counted      for every current CV, with no LLM: place, years, and which groups the graph or the header covers.
               Only some CVs when the question says so (match_job): the candidates it names, its city and years.
  ranked       those who meet the place, the years and every must-have the rules read come first; then more
               must-haves covered, more nice-to-haves covered, living in a city the post names (when it also
               allows remote work), candidate id. Outdated CVs are not in the graph and not current: never ranked.
  written      the five best are the shortlist. With an LLM, one call reads their whole CVs and writes one reason
               per candidate with citations; the ORDER is ours, and a reason is kept only if it is about one of our
               candidates, cites only that candidate's own passages, and names no other candidate. Otherwise the
               rule line stands in, and the fallback is counted. Without an LLM the answer is the coverage itself,
               with citations.
  learning     a skill the CV names only as being learned ("Go (learning)", "started learning Go", "basic SQL",
               "(beginner)") is not a skill the candidate has: it covers no requirement. One plain mention anywhere
               else in the CV and it counts. List questions still show such a CV, with the words it uses.
  described    a job the chat agent read from the user (custom_requirements) is turned into the same Requirements:
               the agent decides what the job needs; a skill no CV names is reported back, not counted, and a
               requirement that names a protected attribute is left out.
  limits       the years are the CV's total years: "3+ years of backend experience" is checked as 3+ years.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from pydantic import BaseModel, Field

from ..graph import entities_in
from ..index import STOP
from ..policy import protected_attribute

SHORTLIST = 5           # how many candidates an answer names, and whose whole CVs the writer reads
MOST_PER_LINE = 3       # skills the LLM may read into one line
# "5+ years", "at least 5 years", "5 or more years"; never an age ("30+ years old", "18 years of age").
YEARS = re.compile(r"(?:(?<!\d)(\d{1,2})\s*\+\s*years?|\bat\s+least\s+(\d{1,2})\s+years?|(?<!\d)(\d{1,2})\s+or\s+more\s+years?)"
                   r"\b(?!\s+(?:old|of\s+age)\b)", re.I)
LOCATION = re.compile(r"^\s*location\s*:\s*(?P<where>.+?)\s*$", re.I | re.M)
REMOTE = re.compile(r"\b(?:remote|work\s+from\s+home|wfh)\b", re.I)
NOT_REMOTE = re.compile(r"\b(?:no|not|non)[\s-]*(?:remote|wfh)\b|\bremote\s+(?:is\s+)?not\b", re.I)
# A heading: "## Must have", "# Must have", "**Must have**", or a short line that ends with a colon ("Must have:").
HEADING = re.compile(r"^\s*(?:#{1,6}\s*(?P<hash>.+?)|\*\*(?P<bold>[^*]+?)\*\*:?|(?P<colon>[A-Za-z][^:\n]{0,40}):)\s*$")
BULLET = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+(?P<line>.+?)\s*$")
MUST = re.compile(r"^(?:must|requirements?|required|qualifications|minimum|what\s+you(?:['’]ll|\s+will)?\s+need|you\s+have|"
                  r"what\s+we(?:['’]re|\s+are)\s+looking\s+for)\b", re.I)
NICE = re.compile(r"^(?:nice|bonus|plus|preferred|good\s+to\s+have|an?\s+advantage|extra)\b", re.I)
SPLIT = re.compile(r",|;|&|\band\b", re.I)          # separate requirements, unless the line says "or" (ANY_OF)
ANY_OF = re.compile(r"\b(?:or|either|one\s+of|any\s+of)\b|\band/or\b", re.I)      # then the whole line is one group
CITE = re.compile(r"\[(\d{1,4})\]")
# Skill names that are also everyday words: read as the skill only when written as a name ("Go in production"), never
# in a sentence ("ready to go the extra mile", "React quickly to incidents", "Excel at communication").
EVERYDAY = {"go", "react", "express", "swift", "spark", "excel", "glue", "flutter", "helm"}
AFTER_A_NAME = {"in", "or", "and", "with", "for", "/", ",", "(", ";", "&"}

READ_SYSTEM = """You help check candidates against a job post. Some requirement lines of the post name no skill
from a fixed list. For each numbered line, propose at most three skills FROM THE LIST BELOW that a CV would name to
show that requirement, each with the exact word or words of the line that it stands for. If no skill in the list
shows it, propose nothing for that line. Never invent a skill that is not in the list.
Reply with one JSON object: {{"readings": [{{"line": 1, "skill": "...", "word": "..."}}]}}.

Skills: {skills}"""

WRITE_SYSTEM = """You write a shortlist for a job post, for a recruiter. You get the job post, the candidates in a
fixed order with what fixed rules found (covered, missing), and their CVs as numbered passages.
For EACH candidate write one or two sentences on how they fit this job: what in their CV matches it, and what is
missing. Use ONLY the passages. Do not change the order, do not add or drop candidates, and never mention age,
gender, religion, origin, family or health.
"cites" lists the numbers of the passages that support the reason. It must never be empty, and it may hold only
that candidate's own passages: the numbers given next to their name.
Reply with one JSON object: {"candidates": [{"candidate_id": "CAND-001", "reason": "...", "cites": [3, 4]}]}."""


# ---------------------------------------------------------------- what the post asks for
@dataclass(frozen=True)
class Group:
    items: tuple            # (("skill", "power bi"), ("skill", "tableau")) or (("language", "Arabic"),)
    line: str               # the line of the post it was read from
    by: str = "rules"       # "rules" | "llm"
    word: str = ""          # read by the LLM: the word(s) of the line it was read from

    def label(self) -> str:
        return " or ".join(name for _, name in self.items)


@dataclass(frozen=True)
class Requirements:
    job_id: str
    doc_id: str
    title: str
    text: str                       # the post as the writer gets it: without the lines that name a protected attribute
    cities: tuple = ()              # lower case, as the graph has them; () = no city the CVs know
    remote: bool = False
    min_years: int | None = None
    years_line: str = ""
    must: tuple = ()                # Group, …
    nice: tuple = ()
    unread: tuple = ()              # (("must" | "nice", line), …): no skill and no language in it
    place: str = ""                 # the Location line as written ("Haifa (hybrid)"); "" = the post has none
    sections: bool = True           # whether a Must have / Nice to have section was found at all
    dropped: tuple = ()             # lines not used because they name a protected attribute (age, gender, …)

    @property
    def unknown_place(self) -> bool:
        """The post names a place, it is not remote, and no candidate lives in a city it names: nobody meets it."""
        return bool(self.place) and not self.cities and not self.remote


def written_as_a_name(skill: str, line: str) -> bool:
    """For a skill that is also an everyday word: whether the line writes it as a name. Capitalised, and, when it opens
    the line, followed by nothing, a list sign or a word such as "in" ("Go in production", not "Go the extra mile")."""
    if skill not in EVERYDAY:
        return True
    text = line.strip()
    for m in re.finditer(rf"(?<![\w-]){re.escape(skill)}(?![\w-])", text, re.I):
        if not m.group(0)[0].isupper():
            continue
        if m.start() > 0:
            return True
        after = text[m.end():].strip()
        if not after or after.split()[0].lower() in AFTER_A_NAME or after[0] in AFTER_A_NAME:
            return True
    return False


def read_line(line: str, graph, languages) -> list[Group]:
    """The groups of one requirement line. A line that says "or" ("Power BI or Tableau", "Python, Go or Java", "one of
    …") is ONE group: any of its skills satisfies it, the lenient reading, which hides no candidate. Any other line is
    cut at commas, "and" and "&", one group per part ("Python and PyTorch" is two). A language from the CVs' headers is
    always a language, never also a skill."""
    groups, seen = [], set()
    for part in ([line] if ANY_OF.search(line) else SPLIT.split(line)):
        low = part.lower()
        spoken = [lang for lang in languages if re.search(rf"(?<!\w){re.escape(lang)}(?!\w)", part, re.I)]
        items = [e for e in entities_in(graph, part) if e[0] == "skill" and written_as_a_name(e[1], part)
                 and e[1] not in {lang.lower() for lang in spoken}]
        items += [("language", lang) for lang in spoken]
        items = [i for i in dict.fromkeys(items) if i not in seen]
        if items:
            items.sort(key=lambda item: low.find(item[1].lower()))         # as the line says them
            seen.update(items)
            groups.append(Group(tuple(items), line))
    return groups


def heading_of(raw: str) -> str | None:
    found = HEADING.match(raw)
    if not found:
        return None
    return (found.group("hash") or found.group("bold") or found.group("colon") or "").strip().strip("*:").strip()


def requirements(job, graph, languages) -> Requirements:
    """What a job post asks for, read by rule from its text. `languages`: every language the CVs' headers name."""
    known = sorted({n[1] for n in graph.nodes if n[0] == "city"}, key=len, reverse=True)
    found = LOCATION.search(job.text)
    place = found.group("where") if found else ""
    cities = tuple(c for c in known if re.search(rf"(?<![a-z0-9]){re.escape(c)}(?![a-z0-9])", place.lower()))
    remote = bool(REMOTE.search(place)) and not NOT_REMOTE.search(place)
    must, nice, unread, dropped, min_years, years_line, kind, sections = [], [], [], [], None, "", None, False
    for raw in job.text.splitlines():
        title = heading_of(raw)
        if title is not None and not BULLET.match(raw):
            kind = "must" if MUST.match(title) else "nice" if NICE.match(title) else None
            sections = sections or kind is not None
            continue
        bullet = BULLET.match(raw)
        if kind is None or not bullet:
            continue
        line = bullet.group("line")
        if protected_attribute(line):               # never a requirement, never shown to the writer (policy.py)
            dropped.append(line)
            continue
        years = YEARS.search(line)
        if years and kind == "must" and min_years is None:
            min_years, years_line = int(next(g for g in years.groups() if g)), line
        read = read_line(line, graph, languages)
        earlier = [set(h.items) for h in must + (nice if kind == "nice" else [])]
        (must if kind == "must" else nice).extend(g for g in read if set(g.items) not in earlier)   # the same group counts once
        if not read and line != years_line:
            unread.append((kind, line))
    title = re.sub(r"^\s*job post\s*·\s*", "", job.title or job.doc_id, flags=re.I)
    title = re.sub(rf"\s*\(\s*{re.escape(job.job_id or '')}\s*\)\s*$", "", title, flags=re.I) if job.job_id else title
    text = "\n".join(raw for raw in job.text.splitlines() if not any(line in raw for line in dropped))
    return Requirements((job.job_id or job.doc_id).upper(), job.doc_id, title, text, cities, remote, min_years, years_line,
                        tuple(must), tuple(nice), tuple(unread), place, sections, tuple(dropped))


# ---------------------------------------------------------------- the LLM reads what the rules cannot
class Reading(BaseModel):
    line: int = Field(ge=1, le=100)
    skill: str = Field(max_length=80)
    word: str = Field(max_length=80)


class Readings(BaseModel):
    readings: list[Reading] = Field(default_factory=list, max_length=30)


def content_word(word: str) -> bool:
    """A word that can stand for a skill: at least three letters, and not a word every sentence has ("them", "and")."""
    words = re.findall(r"[a-z0-9][a-z0-9+#.-]*", word.lower())
    return bool(words) and any(len(w) >= 3 and w not in STOP and w not in {"has", "had", "have", "kept", "very"} for w in words)


def read_with_llm(req: Requirements, graph, llm) -> tuple[Requirements, str | None, int]:
    """One structured call for the lines the rules could not read. Returns the requirements with every accepted
    reading as a group of its own (by="llm"), the reason the call failed (None when it did not), and how many readings
    the rules turned away. A reading is kept only when the skill is in the graph, its word is a content word of that
    line, and the post does not already ask for that skill (it would count twice)."""
    if not req.unread:
        return req, None, 0
    skills = sorted(n[1] for n in graph.nodes if n[0] == "skill")
    lines = "\n".join(f"{n}. {line}" for n, (_, line) in enumerate(req.unread, 1))
    reply, reason = llm.structured(READ_SYSTEM.format(skills=", ".join(skills)), f"Lines:\n{lines}", Readings, 300)
    if reply is None:
        return req, reason, 0
    asked = {i for g in req.must + req.nice for i in g.items}
    accepted: dict[int, list[tuple[str, str]]] = {}
    rejected = 0
    for r in reply.readings:
        if not 1 <= r.line <= len(req.unread):
            rejected += 1
            continue
        skill, word, line = r.skill.strip().lower(), r.word.strip(), req.unread[r.line - 1][1]
        if ("skill", skill) not in graph or ("skill", skill) in asked or not content_word(word) \
                or not re.search(rf"(?<!\w){re.escape(word)}(?!\w)", line, re.I):
            rejected += 1                           # not a skill of the CVs, already asked for, or not a word of that line
            continue
        got = accepted.setdefault(r.line, [])
        if skill not in [s for s, _ in got] and len(got) < MOST_PER_LINE:
            got.append((skill, word))
        elif skill not in [s for s, _ in got]:
            rejected += 1
    must, nice, unread = list(req.must), list(req.nice), []
    for n, (kind, line) in enumerate(req.unread, 1):
        if not accepted.get(n):
            unread.append((kind, line))
            continue
        words = {w.lower(): w for _, w in reversed(accepted[n])}      # one spelling per word: the first one given
        group = Group(tuple(("skill", s) for s, _ in accepted[n]), line, "llm", ", ".join(words[k] for k in dict.fromkeys(
            w.lower() for _, w in accepted[n])))
        (must if kind == "must" else nice).append(group)
    return replace(req, must=tuple(must), nice=tuple(nice), unread=tuple(unread)), None, rejected


# ---------------------------------------------------------------- a job described in a chat, not a saved post
def whole_years(n) -> int | None:
    """A number of years as a tool may pass it: a real whole number from 0 to 60, else None ("five", 7.5, true, NaN)."""
    return n if isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= 60 else None


def said(word: str, text: str) -> bool:
    """Whether a text has this word or phrase, as a whole word, in any case ("k8s", "Power BI", "C++", "2023")."""
    word = " ".join((word or "").split())
    return bool(word) and bool(re.search(rf"(?<![\w+#]){re.escape(word)}(?![\w+#])", " ".join(text.split()), re.I))


def custom_requirements(title: str, places, remote: bool, min_years, must, nice, graph,
                        languages) -> tuple[Requirements, list[str], list[str]]:
    """Requirements for a job the chat agent read from what the user wrote (a pasted ad, a description, or its own
    reasonable reading of "a backend role"). The agent decides; this only turns its reading into what rank() counts.
    Returns (the requirements, the skills no CV names, so they cannot be counted, the kinds of protected attribute
    that were left out).
      places      as given; the CVs' cities among them are the cities to meet (a place no candidate lives in is met
                  by nobody, as in a post). Remote as given.
      min_years   a whole number of years, else none.
      must, nice  groups: each a list of skill names (as the CVs name them) or languages; any one satisfies a group.
                  Every group counts fully. A skill no CV names cannot be counted and is reported back.
    The fairness rule holds here too: a requirement or a title that names a protected attribute is left out."""
    known = sorted({n[1] for n in graph.nodes if n[0] == "city"}, key=len, reverse=True)
    kept_places = [p for p in (" ".join(str(p or "").split())[:80] for p in (places if isinstance(places, list) else [])) if p]
    dropped = [kind for kind in (protected_attribute(p) for p in kept_places) if kind]
    kept_places = [p for p in kept_places if not protected_attribute(p)]
    where = ", ".join(kept_places)
    cities = tuple(c for c in known if re.search(rf"(?<![a-z0-9]){re.escape(c)}(?![a-z0-9])", where.lower()))
    remote = remote is True
    place = where + (" or remote" if remote and where else "remote" if remote else "")
    years = whole_years(min_years)
    spoken = {lang.lower(): lang for lang in languages}
    unusable: list[str] = []

    def groups(proposed, kind: str) -> list[Group]:
        out, seen = [], set()
        for group in proposed if isinstance(proposed, list) else []:
            items = []
            for skill in group if isinstance(group, list) else []:
                skill = " ".join(str(skill or "").split()).lower()[:80]
                if not skill:
                    continue
                if protected_attribute(skill):
                    dropped.append(protected_attribute(skill))
                    continue
                item = ("language", spoken[skill]) if skill in spoken else ("skill", skill) if ("skill", skill) in graph else None
                if item is None:
                    unusable.append(skill)
                elif item not in items:
                    items.append(item)
            if items and frozenset(items) not in seen:
                seen.add(frozenset(items))
                out.append(Group(tuple(items), f"{kind}: " + " or ".join(name for _, name in items)))
        return out
    must_groups, nice_groups = groups(must, "must"), groups(nice, "nice")
    asked = [set(g.items) for g in must_groups]
    nice_groups = [g for g in nice_groups if set(g.items) not in asked]        # the same group counts once
    lines = [f"Location: {place}" if place else ""] + ([f"- {years}+ years"] if years is not None else []) \
        + ["Must have:"] + [f"- {g.label()}" for g in must_groups] + ["Nice to have:"] + [f"- {g.label()}" for g in nice_groups]
    text = "\n".join(line for line in lines if line)
    title = " ".join(str(title or "").split())[:80]
    if protected_attribute(title):
        dropped.append(protected_attribute(title))
        title = ""
    title = title or "the job you described"
    return (Requirements("the job you described", "", title, text, cities, remote, years,
                         f"{years}+ years" if years is not None else "", tuple(must_groups), tuple(nice_groups), (),
                         place, True, ()), list(dict.fromkeys(unusable)), sorted(set(dropped)))


def page_after(fits: list, shown) -> int:
    """Where "anyone else?" goes on: after the run of people at the TOP of this ranking who were all shown already
    (0 = from the top). Someone left out further down ("besides Lior Peretz", rank 6) moves nobody above them."""
    shown, start = set(shown), 0
    while start < len(fits) and fits[start].doc_id in shown:
        start += 1
    return start


# ---------------------------------------------------------------- who covers what: no LLM
@dataclass(frozen=True)
class Fit:
    candidate_id: str
    doc_id: str
    name: str
    location: str | None
    years: int | None
    place_ok: bool
    years_ok: bool
    in_named_city: bool
    must: tuple                     # one bool per must-have group, in the order of Requirements.must
    nice: tuple
    meets: bool                     # the place, the years and every must-have the RULES read
    holds: tuple = ()               # the items of every group that this candidate has: (("skill", "sql"), …)

    def missing(self, req: Requirements) -> list[str]:
        out = [] if self.place_ok else [f"lives in {self.location or 'an unknown city'}"]
        if not self.years_ok:
            out.append("years unknown" if self.years is None else f"has {years_text(self.years)}")
        return out + [g.label() for ok, g in zip(self.must, req.must) if not ok]


# A skill named only as being learned: "learning Go", "started learning Go", "basic SQL", "beginner Python" before it;
# "(learning)", "(basic)", "(beginner)", "(some)" after it. "Machine learning", "deep learning" are not "learning X".
LEARNING_BEFORE = re.compile(r"(?:(?<!machine )(?<!deep )(?<!reinforcement )(?<!transfer )(?<!statistical )"
                             r"\blearning|\bbasic|\bbeginner|\bintroductory|\bentry-level)\s+(?:of\s+|in\s+)?$", re.I)
LEARNING_AFTER = re.compile(r"^\s*\((?:learning|currently learning|basic|basics|beginner|some|introductory)\)", re.I)


def only_learning(skill: str, text: str) -> bool:
    """Whether the CV names this skill only as one being learned: every mention is qualified, and there is one at all.
    The same whole-word rule as the graph's (graph.build_graph), so it judges exactly the mentions the graph counted."""
    found = list(re.finditer(rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])", (text or "").lower()))
    return bool(found) and all(LEARNING_BEFORE.search(text[max(0, m.start() - 40):m.start()])
                               or LEARNING_AFTER.match(text[m.end():m.end() + 30]) for m in found)


def has(item, cv, graph) -> bool:
    kind, name = item
    if kind == "language":
        return name.lower() in {lang.lower() for lang in cv.languages}
    return graph.has_edge(("candidate", cv.doc_id), ("skill", name)) and not only_learning(name, getattr(cv, "text", ""))


def rank(req: Requirements, cvs, graph) -> list[Fit]:
    """Every current CV, best fit first. Counting only: no LLM."""
    fits = []
    for cv in cvs:
        if cv.kind != "cv" or cv.status != "current" or not cv.candidate_id:
            continue
        city = (cv.location or "").strip().lower()
        named = bool(req.cities) and city in req.cities
        holds = tuple(dict.fromkeys(i for g in req.must + req.nice for i in g.items if has(i, cv, graph)))
        must = tuple(any(i in holds for i in g.items) for g in req.must)
        nice = tuple(any(i in holds for i in g.items) for g in req.nice)
        place_ok = req.remote or named or not (req.cities or req.place)     # a place nobody lives in: nobody meets it
        years_ok = req.min_years is None or (cv.years is not None and cv.years >= req.min_years)
        meets = place_ok and years_ok and all(ok for ok, g in zip(must, req.must) if g.by == "rules")
        fits.append(Fit(cv.candidate_id.upper(), cv.doc_id, cv.name or cv.candidate_id, cv.location, cv.years,
                        place_ok, years_ok, named, must, nice, meets, holds))
    return sorted(fits, key=lambda f: (not f.meets, -sum(f.must), -sum(f.nice), not f.in_named_city, f.candidate_id))


# ---------------------------------------------------------------- the answer
class Reason(BaseModel):
    candidate_id: str = Field(max_length=40)
    reason: str = Field(max_length=1200)
    cites: list[int] = Field(default_factory=list, max_length=12)  # the passages behind it: a field, because in measured
    #                                                                  runs gpt-4o-mini often wrote no [n] in the text


class Shortlist(BaseModel):
    candidates: list[Reason] = Field(default_factory=list, max_length=12)


def spans(top: list[Fit], hits: list[dict]) -> dict[str, tuple[int, int]]:
    """{candidate id: (first, last)} numbers of that candidate's passages among the hits (numbered from 1)."""
    out: dict[str, tuple[int, int]] = {}
    for n, h in enumerate(hits, 1):
        for f in top:
            if h["doc_id"] == f.doc_id:
                first, _ = out.get(f.candidate_id, (n, n))
                out[f.candidate_id] = (first, n)
    return out


def years_text(years: int | None) -> str:
    return "? years" if years is None else f"{years} year{'' if years == 1 else 's'}"


def place_words(req: Requirements) -> str:
    """The place as the post writes it, and what the rules made of it."""
    if not req.place:
        return "anywhere (the post has no Location line)" if req.doc_id else "anywhere"
    if req.unknown_place:
        return f"in {req.place} (no candidate lives in a city it names, so nobody meets the place)"
    return f"in {req.place}" + (" (remote work allowed)" if req.remote and "remote" not in req.place.lower() else "")


def writer_prompt(req: Requirements, top: list[Fit], hits: list[dict]) -> str:
    where = spans(top, hits)
    lines = []
    for i, f in enumerate(top, 1):                  # exactly what the rules found: the writer must not have to guess it
        first, last = where.get(f.candidate_id, (0, 0))
        lacks = [g.label() for ok, g in zip(f.must + f.nice, req.must + req.nice) if not ok]
        state = "Meets the place, the years and every must-have the rules read" if f.meets else \
            "Does not meet: " + ", ".join(f.missing(req))
        lines.append(f"{i}. {f.name} ({f.candidate_id}), passages [{first}] to [{last}]. Lives in {f.location or '?'}, "
                     f"{years_text(f.years)} in total. {state}. "
                     f"Has: {', '.join(name for _, name in f.holds) or 'none of the listed skills'}. "
                     f"Lacks: {', '.join(lacks) or 'nothing the rules list'}.")
    passages = "\n\n".join(f"[{n}] ({h['meta'].get('name', h['doc_id'])} · {h['source']} › {h['section']}) {h['text']}"
                           for n, h in enumerate(hits, 1))
    return (f"Job post {req.job_id}:\n{req.text.strip()}\n\n"
            f"Candidates, in the order the rules ranked them:\n" + "\n".join(lines) + f"\n\nCV passages:\n{passages}")


def one_per_bracket(text: str) -> str:
    """"[2, 3]" and "[2-4]" written as "[2][3]" and "[2][3][4]": the same citations, in the one form the answer uses.
    Each number is still checked on its own."""
    def spread(m) -> str:
        numbers = []
        for part in re.split(r"\s*,\s*", m.group(1)):
            span = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
            low, high = (int(span.group(1)), int(span.group(2))) if span else (int(part), int(part))
            numbers += list(range(low, high + 1)) if 0 <= high - low < 10 else [low, high]
        return "".join(f"[{n}]" for n in numbers)
    return re.sub(r"\[(\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–]\s*\d+)?)*)\]", spread, text)


def checked_reasons(reply: Shortlist | None, top: list[Fit], hits: list[dict],
                    named=lambda text: set()) -> tuple[dict[str, str], list[str]]:
    """({candidate id: reason} for every reason the rules keep, [why, for each of our candidates without one]).
    A reason is kept when it is about one of OUR candidates, says something, names no other candidate (`named(text)`:
    the candidate ids the database finds in it, by id or full name), and cites at least one passage (in its text as
    [n], or in its "cites" field), every one of them that candidate's own. Its citations are shown as [n] after it when
    its text has none. Why one is not kept, in fixed words: reason_missing (none, or an empty one, was written for that
    candidate), reason_uncited (no citation), reason_cites_others (a citation that is not one of that candidate's
    passages), reason_names_others (it speaks of another candidate: a reason must not promote or blame someone else).
    A reason about someone who is not on the shortlist is ignored: it can add no one."""
    where, ours, kept, why = spans(top, hits), [f.candidate_id for f in top], {}, {}
    for r in (reply.candidates if reply else []):
        cid, text = r.candidate_id.strip().upper(), one_per_bracket(" ".join(r.reason.split()))
        if cid not in ours or cid in kept or cid not in where or not text:
            continue
        inline = [int(n) for n in CITE.findall(text)]
        cited = list(dict.fromkeys(inline + list(r.cites)))
        first, last = where[cid]
        if not cited:
            why.setdefault(cid, "reason_uncited")
        elif not all(first <= n <= last for n in cited):
            why.setdefault(cid, "reason_cites_others")
        elif {other.upper() for other in named(text)} - {cid}:
            why.setdefault(cid, "reason_names_others")
        else:
            kept[cid] = text if inline else f"{text} " + "".join(f"[{n}]" for n in cited)
    return kept, [why.get(cid, "reason_missing") for cid in ours if cid not in kept]


def evidence(f: Fit, req: Requirements, hits: list[dict]) -> str:
    """The rule line of one candidate: what is covered, each skill with the passage that names it ([n]; a language
    comes from the CV's header, which no passage holds), and what is not covered."""
    def cite(item) -> str:
        kind, name = item
        if kind == "language":
            return name
        pattern = re.compile(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", re.I)
        n = next((n for n, h in enumerate(hits, 1) if h["doc_id"] == f.doc_id and pattern.search(h["text"])), None)
        return f"{name} [{n}]" if n else name

    def shown(groups) -> str:
        items = dict.fromkeys(i for g in groups for i in g.items if i in f.holds)
        return ", ".join(cite(i) for i in items) or "none"
    lacks = [g.label() for ok, g in zip(f.must + f.nice, req.must + req.nice) if not ok]
    return f"Must: {shown(req.must)} · Nice: {shown(req.nice)} · Lacks: {', '.join(lacks) or 'nothing the rules read'}"


def shortlist_text(req: Requirements, fits: list[Fit], top: list[Fit], hits: list[dict],
                   reasons: dict[str, str] | None = None, among: str = "", start: int = 0) -> str:
    """The answer, in OUR order. `reasons`: the LLM's checked reasons; a candidate without one gets the rule line.
    `among`: who was ranked when it was not everyone ("the 4 candidates of the previous answer", "candidates in Tel Aviv").
    `start`: how many of the ranking were already shown ("is there anyone else?"): the list goes on from there."""
    reasons = reasons or {}
    musts = ", ".join(g.label() + (f" (read by the LLM from “{g.word}”)" if g.by == "llm" else "") for g in req.must)
    nices = ", ".join(g.label() + (f" (read by the LLM from “{g.word}”)" if g.by == "llm" else "") for g in req.nice)
    years = f"at least {req.min_years} years in total" if req.min_years is not None else "no minimum years"
    lines = [f"**Shortlist for {req.job_id}** · {req.title}",
             f"Checked by rule: {place_words(req)} · {years} · must have: {musts or 'nothing the rules could read'} · "
             f"nice to have: {nices or 'nothing'}."]
    if not req.sections:
        lines.append("The post has no section the rules read as requirements (Must have, Nice to have, Requirements): "
                     "only the place and the years were checked.")
    if req.min_years is not None and not re.fullmatch(rf"\s*{req.min_years}\s*\+\s*years?\s*", req.years_line, re.I):
        lines.append(f"“{req.years_line}” is checked as years only: the CVs state total years.")
    for kind, line in req.unread:
        lines.append(f"Not checkable ({'a must-have' if kind == 'must' else 'a nice-to-have'}; no skill in the CVs names it): “{line}”.")
    for line in req.dropped:
        lines.append(f"Not used: “{line}” names a protected attribute, and candidates are never chosen by one.")
    meet = sum(f.meets for f in fits)
    lines.append((f"Among {among}: " if among else "")
                 + f"{meet} of {len(fits)} candidates meet the place, the years and every must-have the rules read.")
    if start:
        lines.append(f"The {start} ranked first were shown already: " + (f"ranks {start + 1} to {start + len(top)} of {len(fits)} follow."
                     if top else f"there is no one else among the {len(fits)}."))
    lines.append("")
    for i, f in enumerate(top, start + 1):
        by_llm = [g.label() for ok, g in zip(f.must, req.must) if not ok and g.by == "llm"]
        state = ("meets every requirement the rules read" + (f" · lacks (read by the LLM): {', '.join(by_llm)}" if by_llm else "")
                 if f.meets else "missing: " + ", ".join(f.missing(req)))
        nice = f" · nice to have {sum(f.nice)}/{len(f.nice)}" if req.nice else ""
        lines.append(f"{i}. **{f.name}** ({f.candidate_id}) · {f.location or '?'} · {years_text(f.years)} · {state}{nice}")
        lines.append("   " + (reasons.get(f.candidate_id) or evidence(f, req, hits)))
    return "\n".join(lines)
