"""The first step: which path answers this question? Rules first; the LLM only where rules cannot tell.

Four paths:
  cv            a whole CV from the database: "show me Lina Haddad's CV", a summary, a comparison of named people
  match         who fits a job post: "Who fits JOB-ML-01?" (nodes/match_job.py, services/matching.py)
  search        the pipeline's own search, optionally sent straight to the graph with entities decided here
  out_of_scope  not about the candidates or the job posts (decided after the search, in grade_documents)

What is decided by rules alone, with no LLM call:
  - a MATCH request: exactly one job id in the question as typed, and a word that asks who fits it ("fits",
    "match", "shortlist", "best candidates for"). It comes first, so "show me the best candidates for JOB-ML-01" is
    a match, and "show me JOB-ML-01" still shows the post, whatever was asked before;
  - a SHOW request: starts with a show word and asks for a CV, resume or profile (or a job post by its id);
  - a WHOLE-CV question: names a candidate (or points back at one), has a word such as "summarise" or "compare",
    and does not point at other people ("else", "besides", or "who" when fewer than two candidates are named);
  - a question that names a candidate is never a list question, so it never goes to the graph.
None of the first three fires on the 15 evaluation questions, which is why the agent with no LLM equals the pipeline
on them (a test keeps it so).

Everything else goes to the LLM once, for a PROPOSAL (scope score, kind, at most one skill), and rules decide:
  - out of scope only if the score is low AND the question is not a follow-up AND names nothing from the data AND
    the pipeline's own search then finds nothing relevant either. A scope score alone is not trusted: in the first
    measured run a hosted model gave "Who made a website much faster to load?" 10 out of 100;
  - "cv" only if the question really names a candidate and no word points at other people;
  - a proposed skill only if it exists in the graph AND the word it stands for is in the question;
  - the LLM never supplies a city, and never a candidate;
  - a question becomes a list on the LLM's word only if it asks nothing else (its other words are filler).
If the LLM is missing or its reply is rejected, the pipeline's own router decides, and the failure is counted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ....graph import entities_in, is_list_question
from ....index import STOP, tokenize
from ....query import acceptable_rewrite, continues_away, is_follow_up, last_stand_alone, topic_words
from ...database import CV_WORD
from ..models import Guard
from ..prompts import GUARD_SYSTEM
from ..state import fallback, step

SHOW = re.compile(r"^\s*(?:(?:please|pls|kindly|can you|could you|would you|i want to|i would like to|i'd like to|let me)\s+)*"
                  r"(?:show|get|open|fetch|send|give|download|display|print|see|view|pull up|bring up)\b", re.I)
CV_NOUN = re.compile(rf"(?<!\w){CV_WORD}s?(?!\w)", re.I)
JOB_ID = re.compile(r"(?<![\w-])job-[a-z0-9]+(?:-[a-z0-9]+)*(?!\w)", re.I)
JOB_SHAPE = re.compile(r"job-[a-z]{1,10}-\d{1,6}", re.I)       # what a job id looks like: "job-related" does not
# Asks who fits a job post. Together with exactly one job id it is the match route; no question of the two
# evaluation files holds a job id, so it cannot change them (a test keeps it so).
MATCH = re.compile(r"\b(?:fits?|fitting|match(?:es|ing)?|suits?|suitable|suited|shortlist|short-list|qualif(?:y|ies|ied)|"
                   r"rank|recommend(?:ed)?|(?:best|good|right|ideal|strong|top)\s+(?:fit|match|candidates?|people|person|for)|"
                   r"(?:candidates?|people|someone|anyone)\s+for|(?:interview|hire|consider)\s+for)\b", re.I)
# A job post named by its title ("who is the best fit for the backend engineer role?") needs a word that asks about
# the post itself or who fits it: "Rank the backend engineers by experience" is about candidates, not a post.
POST_WORD = r"(?:role|position|job|post|opening|vacancy)s?"   # what makes a title a post: "the data analyst role"
SENIORITY = {"senior", "junior", "lead", "principal", "staff", "mid", "level", "sr", "jr"}
WHOLE = re.compile(r"\b(?:summary|summarise|summarize|summarised|summarized|overview|compare|comparison|background|profile|"
                   r"tell me about|describe)\b", re.I)
OTHERS = re.compile(r"\b(?:else|other|others|besides|except|apart from|which candidates?|anyone|everyone|similar)\b", re.I)
WHO = re.compile(r"\b(?:who|whom|whose)\b", re.I)          # points at other people, unless the question names two or more
PERSONAL = re.compile(rf"(?:['’]s\s+{CV_WORD}|\b(?:his|her|their)\s+{CV_WORD}|{CV_WORD}\s+(?:of|for|from|by)\s+\S)", re.I)
OLDER = re.compile(r"\b(?:old|older|previous|earlier|former|outdated|past)\b", re.I)
YEAR = re.compile(r"(?<![\w-])((?:19|20)\d{2})(?!\w)")
# Words that add nothing to "who has skill X" or "who lives in city Y". If a question has other words, it asks for more.
FILLER = {"everyone", "everybody", "anyone", "anybody", "someone", "people", "persons", "person", "candidates", "candidate",
          "engineers", "developers", "knows", "know", "known", "knowing", "based", "living", "lives", "live", "located",
          "experience", "experienced", "skilled", "skills", "skill", "please", "give", "list", "show", "find", "name", "names",
          "tell", "all", "any", "has", "have", "having", "with", "worked", "work", "works", "working", "using", "uses", "use",
          "used", "familiar", "that", "some", "get", "want", "need", "looking", "there"}
MAX_PEOPLE = 3      # how many whole CVs one answer may read


@dataclass(frozen=True)
class Plan:
    route: str                          # "cv" | "match" | "search"
    mode: str = ""                      # cv: "show" | "read" | "versions" | "job" | "nobody" | "ambiguous" | "too_many"
    people: tuple = ()                  # cv: candidate ids
    version: str | None = None          # cv: a year or a doc id that asks for an older CV
    job_id: str | None = None           # cv (mode "job"): the post to show · match: the post to rank candidates for
    names: tuple = ()                   # cv: the candidates an ambiguous name could mean, as "Name (ID)"
    entities: tuple | None = None       # search: graph entities decided here (None = the pipeline's router looks itself)
    force: str | None = None            # search: "graph" | "search" | None (None = the pipeline's router decides)
    scope_doubt: bool = False           # search: the LLM thinks it is out of scope; true only if the search finds nothing
    why: str = ""                       # one line for the Steps tab


def people_named(question: str, ctx, prepared=None) -> tuple[list[str], list[str]]:
    """(candidate ids the question means, names that fit more than one candidate).
    A name or an id in the question comes first. With none, a pointing word ("her CV") means the candidates behind
    the previous answer: the memory scope that prepare() already computed."""
    mentions = ctx.database.find_candidates(question)
    unclear = [f"{m.text}: " + ", ".join(m.candidate_ids) for m in mentions if len(m.candidate_ids) > 1]
    ids = list(dict.fromkeys(m.candidate_ids[0] for m in mentions if len(m.candidate_ids) == 1))
    if not ids and not unclear:
        docs = [ctx.database.get_document(doc_id) for doc_id in (prepared or ctx.prepared).scope]
        ids = list(dict.fromkeys(d.candidate_id for d in docs if d and d.candidate_id))
    return ids, unclear


def about_others(question: str, named: int) -> bool:
    """Does the question point at people other than the ones it names? ("Who else …", "besides", "Who worked with X?")
    "Who is the better fit, A or B?" names two people and asks about them, so there "who" does not count."""
    return bool(OTHERS.search(question)) or (named < 2 and bool(WHO.search(question)))


def version_asked(question: str, ctx, people: list[str]) -> tuple[str | None, bool]:
    """(the year or doc id of an older CV the question asks for, whether it asks for "an older one" without saying which)."""
    for candidate_id in people:
        for doc in ctx.database.list_versions(candidate_id):
            if re.search(rf"(?<![\w-]){re.escape(doc.doc_id)}(?!\w)", question, re.I) and doc.status != "current":
                return doc.doc_id, False
    year = YEAR.search(question)
    if year:
        return year.group(1), False
    return None, bool(OLDER.search(question))


def title_words(title: str) -> list[str]:
    """The words that name a job post: "Job post · Senior Machine Learning Engineer (JOB-ML-01)" → machine, learning,
    engineer. Brackets, the "Job post ·" prefix, seniority words and stop words are not part of it."""
    text = re.sub(r"\([^)]*\)", " ", re.sub(r"^\s*job post\s*·\s*", "", title or "", flags=re.I))
    return [w for w in re.findall(r"[a-z0-9+#.]+", text.lower()) if w not in SENIORITY and w not in STOP]


def plain_title_text(text: str) -> str:
    """Lower case, "back-end" as "backend", "ML" as "machine learning": how a question names a post's title."""
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", "", text.lower())
    return re.sub(r"\bml\b", "machine learning", text)


def job_by_title(text: str, titles: dict) -> str | None:
    """The one job post whose title the text names as a post: its title words in a row, followed by a word such as
    "role" or "position" ("the backend engineer role", "the senior ML engineer position"). "Which backend engineer
    would fit a startup?" names people, not a post. None when no post, or more than one, fits."""
    text = plain_title_text(text)
    found = []
    for job, title in (titles or {}).items():
        words = title_words(title)
        if words and re.search(r"\b" + r"\s+".join(re.escape(w) for w in words) + r"s?(?:\s+\w+)?\s+" + POST_WORD + r"\b", text):
            found.append(job)
    return found[0].upper() if len(found) == 1 else None


def job_to_match(question: str, query: str, exists=None, titles: dict | None = None, earlier: str | None = None) -> str | None:
    """The job post a question asks candidates for ("Who fits JOB-ML-01?", "who is the best fit for the backend
    engineer role?"), or None.
      - The job comes from the question AS TYPED: exactly one job id, or else exactly one post named by its title
        (with a word such as "role" or "fit"). A follow-up that names no job is never a match: after "Who fits
        JOB-ML-01?", the rewrite of "Who knows Kafka?" carries the old question's words, and it is still about Kafka.
      - One exception: a question that asks for SOMEONE ELSE and nothing new ("is there anyone else?",
        query.continues_away) continues the earlier question. When that earlier question (`earlier`, the last one that
        was not itself a follow-up) was a match, this is a match for the same post again, with the people already
        shown left out, so it gives the next ones. Never from the rewritten query: "Is there anyone else who knows
        Kafka?" asks about Kafka.
      - An id must look like one (JOB-ML-01: letters, then digits), or be a job post that exists (`exists`):
        "job-related" and "job-share" are words, not posts.
      - The word that asks who fits may come from the question or, for a follow-up such as "and for JOB-BE-02?",
        from its stand-alone query. Never when the question asks to SEE something: "show me JOB-BE-02" shows the post."""
    def named_in(text: str) -> str | None:
        ids = list(dict.fromkeys(m.group(0).upper() for m in JOB_ID.finditer(text)))
        if ids:
            return ids[0] if len(ids) == 1 and (JOB_SHAPE.fullmatch(ids[0]) or (exists is not None and exists(ids[0]))) else None
        return job_by_title(text, titles or {})
    if JOB_ID.search(question):
        job = named_in(question)
        asks = MATCH.search(question) or (not SHOW.match(question) and MATCH.search(query))
        return job if job and asks else None
    by_title = job_by_title(question, titles or {})
    if by_title:                                # "What does the backend engineer role require?" asks about the post
        return by_title if MATCH.search(question) else None
    if earlier and continues_away(question, earlier):
        return job_to_match(earlier, earlier, exists, titles)
    return None


def job_titles(ctx) -> dict:
    return {(j.job_id or j.doc_id).upper(): j.title or "" for j in ctx.database.list_jobs()}


def by_rules(question: str, ctx, prepared=None) -> Plan | None:
    """The cases a rule decides alone. None = no rule applies."""
    prepared = prepared or ctx.prepared
    wanted = job_to_match(question, prepared.query, ctx.database.get_job, job_titles(ctx),
                          last_stand_alone(ctx.pipeline._context(ctx.history)))
    if wanted:                                  # before "show me JOB-…": "show me the best candidates for JOB-ML-01"
        return Plan("match", job_id=wanted, why="a job post, and a word that asks who fits it")
    showing = bool(SHOW.match(question))
    job = JOB_ID.search(question)
    if showing and job and ctx.database.get_job(job.group(0)):
        return Plan("cv", "job", job_id=job.group(0), why="a job post was asked for by its id")
    if showing and CV_NOUN.search(question):
        people, unclear = people_named(question, ctx, prepared)
        if unclear:
            return Plan("cv", "ambiguous", names=tuple(unclear), why="the name fits more than one candidate")
        if not people and PERSONAL.search(question):
            return Plan("cv", "nobody", why="a CV was asked for, but no candidate could be told from the question")
        if not people:
            return None                         # "show me profiles in data science": not one person's CV, so not a fetch
        if len(people) > MAX_PEOPLE:
            return Plan("cv", "too_many", people=tuple(people), why=f"more than {MAX_PEOPLE} CVs were asked for")
        version, some_older = version_asked(question, ctx, people)
        if some_older:
            return Plan("cv", "versions", people=tuple(people), why="an older CV was asked for without saying which")
        return Plan("cv", "show", people=tuple(people), version=version, why="a CV was asked for")
    if WHOLE.search(question):
        people, unclear = people_named(question, ctx, prepared)
        if people and not unclear and not about_others(question, len(people)):
            if len(people) > MAX_PEOPLE:
                return Plan("cv", "too_many", people=tuple(people), why=f"more than {MAX_PEOPLE} candidates were named")
            return Plan("cv", "read", people=tuple(people), why="the question needs the whole CV of the named candidates")
    return None


def by_router(question: str, ctx, why: str) -> Plan:
    """The pipeline's own router, with one rule added: a question that names a candidate is about that person, not a list."""
    named = bool(ctx.database.find_candidates(question))
    return Plan("search", force="search" if named else None, why=why + ("; it names a candidate, so it is not a list" if named else ""))


def by_proposal(guard: Guard, question: str, ctx, prepared=None, continues: bool = False) -> Plan:
    """What the rules make of the LLM's proposal. `continues`: the rules accepted the LLM's word that the question
    continues the earlier one (and its full question is `prepared`): such a question is never out of scope."""
    p, prepared = ctx.pipeline, prepared or ctx.prepared
    query = prepared.query
    mentions = ctx.database.find_candidates(question)
    found = entities_in(p.graph, query)                                 # skills and cities the rules find themselves
    follow_up = continues or (bool(ctx.history) and (bool(prepared.scope) or is_follow_up(question)))
    if guard.scope < ctx.guardrail_threshold and not follow_up and not mentions and not found:
        return Plan("search", scope_doubt=True, why=f"the LLM scored the scope {guard.scope} (below {ctx.guardrail_threshold}): "
                                                    f"out of scope if the search finds nothing relevant either")
    if guard.kind == "cv":
        people, unclear = people_named(question, ctx, prepared)
        if people and not unclear and not about_others(question, len(people)):
            if len(people) > MAX_PEOPLE:
                return Plan("cv", "too_many", people=tuple(people), why=f"more than {MAX_PEOPLE} candidates were named")
            return Plan("cv", "read", people=tuple(people), why="the LLM proposed the whole CV, and the question names the candidate")
    if guard.kind == "list" and not mentions and p.cfg.graph:
        entities, word = list(found), ""
        skill = (guard.skill or "").strip().lower()
        if not entities and skill and ("skill", skill) in p.graph and guard.word \
                and re.search(rf"(?<!\w){re.escape(guard.word.strip())}(?!\w)", question, re.I):
            entities, word = [("skill", skill)], guard.word        # e.g. "k8s" → kubernetes: in the graph, and said in the question
        if entities:
            has_filters = bool(prepared.filters and (prepared.filters.city or prepared.filters.min_years is not None))
            said = {t for name in [e[1] for e in entities] + [word] for t in tokenize(name)}
            extra = [w for w in topic_words(query) if w not in said and w not in FILLER]
            if is_list_question(query, has_filters) or not extra:
                return Plan("search", entities=tuple(entities), force="graph",
                            why="a list question: " + " + ".join(e[1] for e in entities) + (f" (for “{word}”)" if word else ""))
    return by_router(question, ctx, "the LLM's proposal changed nothing")


def earlier_question(ctx) -> str | None:
    """The question this one may continue: the last earlier one the fairness rule did not refuse. A refused question
    was never answered, and nothing may be inherited from it (Pipeline._context)."""
    usable = ctx.pipeline._context(ctx.history)
    return usable[-1] if usable else None


def continued(guard: Guard, question: str, ctx) -> tuple[object | None, str, bool]:
    """The LLM says the question continues the earlier one, and writes it in full. The rules decide whether that full
    question is used. All must hold:
      - there is an earlier question, and the rules did not already rewrite or scope this one;
      - the LLM judged the full question in scope: "follow_up" alone never cancels a low score, so "What is the
        capital of France?" stays out of scope whatever the LLM says it continues;
      - it passes the check every rewrite passes (query.acceptable_rewrite), is at most 400 characters, and adds no
        topic word of its own: every word it asks about is in the question or in the earlier one. So the LLM cannot
        bring in a city, a skill, a job post or a person that nobody said.
    Then the question is prepared again with it; the fairness rule runs on it there.
    Returns (the new prepared question or None, a note for the step line, whether a full question was turned away)."""
    earlier = earlier_question(ctx)
    if not (guard.follow_up and guard.standalone and earlier) or ctx.prepared.how != "unchanged" or ctx.prepared.scope:
        return None, "", False
    full = " ".join(guard.standalone.split())
    said = set(topic_words(question)) | set(topic_words(earlier))
    added = sorted(set(topic_words(full)) - said)
    if guard.scope < ctx.guardrail_threshold or len(full) > 400 or added or not acceptable_rewrite(earlier, full):
        why = ("it was scored out of scope" if guard.scope < ctx.guardrail_threshold else
               "it adds words nobody said" if added else "it fails the rewrite check")
        return None, f"; the LLM took it as a follow-up, but its full question was not accepted ({why})", True
    return ctx.pipeline.prepare(question, ctx.history, ctx.previous, query=full), f"; a follow-up, in full: “{full}”", False


def guardrail(state, runtime) -> dict:
    ctx = runtime.context
    question = ctx.question
    if ctx.prepared.blocked:                    # the fairness rule already refused it in prepare(): nothing to route
        return {"plan": Plan("search", why="refused by the fairness rule"), "steps": step(state, "guardrail: refused by the fairness rule")}
    plan = by_rules(question, ctx)
    out: dict = {}
    note = ""
    if plan is None and ctx.llm is None:
        plan = by_router(question, ctx, "no LLM: the pipeline's router decides")
    elif plan is None:
        skills = ", ".join(sorted(n[1] for n in ctx.pipeline.graph.nodes if n[0] == "skill"))
        earlier = earlier_question(ctx)
        shown = f"\nEarlier question: {earlier}" if earlier else ""
        guard, reason = ctx.llm.structured(GUARD_SYSTEM.format(skills=skills), f"Question: {ctx.prepared.query}{shown}", Guard, 200)
        if guard is None:
            out["fallbacks"] = fallback(state, "guardrail", reason)
            plan = by_router(question, ctx, f"the LLM's reply was not usable ({reason}): the pipeline's router decides")
        else:
            prepared, note, turned_away = continued(guard, question, ctx)
            if turned_away:                     # counted, as a rejected rewrite is: and such an answer is never cached
                out["fallbacks"] = fallback(state, "guardrail", "follow_up_rejected")
            if prepared is not None and prepared.blocked:
                out["prepared"] = prepared      # written in full, it is a question the fairness rule refuses: not searched
                plan = Plan("search", why="refused by the fairness rule, once written in full")
            elif prepared is not None:
                out["prepared"] = prepared
                plan = by_proposal(guard, question, ctx, prepared, continues=True)
            else:
                plan = by_proposal(guard, question, ctx)
    label = plan.route if plan.route != "cv" else f"cv ({plan.mode})"
    return {**out, "plan": plan, "steps": step(state, f"guardrail: {label}. {plan.why}{note}")}


def after_guardrail(state) -> str:
    return state["plan"].route
