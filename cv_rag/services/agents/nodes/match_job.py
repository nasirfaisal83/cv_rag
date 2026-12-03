"""The match route: "Who fits JOB-ML-01?" A shortlist for a job post, ranked by rules (services/matching.py).

  read     the post from the database, its requirements by rule; with an LLM, one call for the lines the rules
           cannot read (accepted only as the rules allow)
  rank     every current CV, by counting: no LLM. Only some of them when the question says so: the candidates it
           names ("Does Tamar Klein fit JOB-DA-03?"), its city and years ("Who in Tel Aviv fits …", by the one filter
           rule, Filters.allows), or the people of the previous answer ("which of them fits …", the memory scope).
           A name that fits two candidates fetches nobody, as on the CV route.
  write    the five best, with their whole CVs as the passages. With an LLM, one call writes a reason per candidate;
           the rules keep a reason only if it cites that candidate's own passages, and the order is never the LLM's.
           Without an LLM (or when a reason is not kept) the coverage line stands in, with citations.

The refusal gate is off on this route, as on the graph and CV routes: the people are chosen by structure.
Every answer passes policy.sanitize_answer, as every answer of the pipeline does.
"""
from __future__ import annotations

import re
from dataclasses import replace

from ....models import LLMUnavailable
from ....pipeline import Result
from ....policy import sanitize_answer
from ... import matching
from ..state import fallback, prepared_of, step
from .fetch_cv import passages

# The question names people to leave OUT: "Does anyone besides Tamar Klein fit …?"
BESIDES = re.compile(r"\b(?:besides|except(?:\s+for)?|excluding|other\s+than|apart\s+from|but\s+not|instead\s+of)\b", re.I)


def _result(state, ctx, answer: str | None, hits: list, prompt: str = "") -> Result:
    p = prepared_of(state, ctx)
    return Result(p.question, p.query, p.how, "match", p.filters.describe() if p.filters else "off", hits, False, None,
                  prompt, None if answer is None else sanitize_answer(answer, hits), dict(p.timings), list(p.scope))


def match_job(state, runtime) -> dict:
    ctx, plan, db, graph = runtime.context, state["plan"], runtime.context.database, runtime.context.pipeline.graph
    job = db.get_job(plan.job_id)
    if job is None:
        known = ", ".join(j.job_id or j.doc_id for j in db.list_jobs()) or "none"
        text = f"There is no job post {plan.job_id}. The job posts are: {known}."
        return {"result": _result(state, ctx, text, []), "steps": step(state, "match_job: no such job post")}
    mentions = db.find_candidates(ctx.question)     # as typed: "Does Tamar Klein fit JOB-DA-03?" is about her
    unclear = [f"{m.text}: " + ", ".join(m.candidate_ids) for m in mentions if len(m.candidate_ids) > 1]
    if unclear:
        text = "That name fits more than one candidate (" + "; ".join(unclear) + "). Use the full name or the id."
        return {"result": _result(state, ctx, text, []), "steps": step(state, "match_job: the name is ambiguous")}
    named = {m.candidate_ids[0].upper() for m in mentions}
    leave_named = bool(named) and bool(BESIDES.search(ctx.question))   # "anyone besides Tamar Klein": everyone but her
    everyone = db.current_cvs()
    prepared = prepared_of(state, ctx)
    cvs, among, f = everyone, [], prepared.filters
    shown = set(f.excluded()) if f is not None else set()      # "anyone else?": the people already shown
    if f is not None:                               # the question's own filters, by the one rule (filters.Filters.allows),
        keep = replace(f, exclude=())               # all but the exclusion: the ranking goes ON after the people shown
        cvs = [cv for cv in cvs if keep.allows({"status": cv.status, "location": cv.location, "years": cv.years, "doc_id": cv.doc_id})]
        among += [f"the {len(prepared.scope)} candidates of the previous answer"] if f.doc_id else []
        among += [f"candidates in {f.city}"] if f.city else []
        among += [f"candidates with at least {f.min_years} years"] if f.min_years is not None else []
    if named and leave_named:
        cvs = [cv for cv in cvs if cv.candidate_id.upper() not in named]
        among.append("candidates other than the ones the question names")
    elif named:                                     # the people asked about, whatever was shown before
        cvs = [cv for cv in everyone if cv.candidate_id.upper() in named]
        among, shown = ["the candidates the question names"], set()
    req = matching.requirements(job, graph, sorted({lang for cv in everyone for lang in cv.languages}))
    falls = list(state.get("fallbacks", []))
    llm = ctx.llm if ctx.generate else None
    turned_away = 0
    if llm is not None and req.unread:
        req, reason, turned_away = matching.read_with_llm(req, graph, llm)
        if reason:
            falls = fallback({"fallbacks": falls}, "match_read", reason)
    fits = matching.rank(req, cvs, graph)
    seen = [i for i, fit in enumerate(fits) if fit.doc_id in shown]
    start = max(seen) + 1 if seen else 0           # after the last person already shown: a third "anyone else?" goes on
    top = fits[start:start + matching.SHORTLIST]
    hits = []
    for fit in top:                                 # the whole CV of each, in OUR order: [n] in the answer is the n-th
        doc = next(cv for cv in cvs if cv.doc_id == fit.doc_id)
        hits += [dict(h, via=f"match: {req.job_id}") for h in passages(ctx.pipeline, doc, len(hits) + 1)]
    prompt, reasons = "", {}
    if llm is not None and top:
        prompt = matching.writer_prompt(req, top, hits)
        try:
            reply, reason = llm.structured(matching.WRITE_SYSTEM, prompt, matching.Shortlist, 900)
        except LLMUnavailable:                      # structured() reports it as a reason; kept here for any other LLM
            reply, reason = None, "llm_unavailable"
        if reply is None:
            falls = fallback({"fallbacks": falls}, "match", reason)
        else:
            def names_in(text):
                return {cid for m in db.find_candidates(text) for cid in m.candidate_ids}
            reasons, rejected = matching.checked_reasons(reply, top, hits, names_in)
            for why in rejected:                    # one per candidate whose reason the rules did not keep, and why
                falls = fallback({"fallbacks": falls}, "match", why)
    answer = matching.shortlist_text(req, fits, top, hits, reasons, " and ".join(among), start)
    meet = sum(fit.meets for fit in fits)
    written = f", {len(reasons)} reason(s) by the LLM" if llm is not None else ""
    read = f", {turned_away} LLM reading(s) not accepted" if turned_away else ""
    return {"result": _result(state, ctx, answer, hits, prompt), "fallbacks": falls,
            "steps": step(state, f"match_job: {req.job_id}, {meet} of {len(fits)} meet it; shortlist "
                                 + ", ".join(fit.doc_id for fit in top) + written + read)}
