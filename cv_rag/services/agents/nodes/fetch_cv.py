"""The CV route: whole documents from the database, not three passages from a search.

  show      "Show me Lina Haddad's CV": the answer IS the CV. No LLM is called.
  read      a summary or a comparison: the whole CVs (three at most) become the numbered passages, and
            generate_answer writes from them.
  versions  "her old CV", with no year: the list of the versions that exist, so the user can pick one.
  job       a job post, asked for by its id.
  nobody / ambiguous / too_many   a fixed sentence that says what is wrong. Nothing is fetched.

On this route the refusal gate is off, as it is on the graph route: the person is known, so when the CV does not
hold the answer, "I don't know" comes from the grounded prompt. An older version is fetched only when it was asked
for by year or by doc id.
"""
from __future__ import annotations

from ....pipeline import Result, Retrieval
from ....policy import sanitize_answer
from ..state import prepared_of, step


def passages(pipeline, doc, first_rank: int = 1) -> list[dict]:
    """A stored document as hits: one title line (name and headline are in no chunk's text), then its chunks in order."""
    meta = {"doc_id": doc.doc_id, "source": doc.file_name, "section": "Title", "status": doc.status, "file_path": doc.file_path}
    meta.update({k: v for k, v in (("candidate_id", doc.candidate_id), ("name", doc.name), ("headline", doc.headline),
                                    ("updated", doc.updated)) if v})
    line = " · ".join(x for x in (doc.name, doc.headline) if x) or (doc.title or doc.doc_id)
    title = {"id": f"{doc.doc_id}#title", "doc_id": doc.doc_id, "source": doc.file_name, "section": "Title",
             "text": line, "context": line, "meta": meta}
    chunks = [title] + [c for c in pipeline.chunks if c["doc_id"] == doc.doc_id]
    return [dict(c, rank=first_rank + i, score=None, via=f"cv: {doc.doc_id}") for i, c in enumerate(chunks)]


def shown(doc, versions: list) -> str:
    """A CV as the answer: one line that says which document it is, the text, and where the file is."""
    others = [f"{(v.updated or '?')[:4]} ({v.doc_id})" for v in versions if v.doc_id != doc.doc_id]
    which = f"*{doc.candidate_id or doc.job_id} · {doc.doc_id} · {doc.status}" + (f" · updated {doc.updated}" if doc.updated else "") + "*"
    where = f"File: `data/{doc.file_path}`" + (f" · other versions: {', '.join(others)}" if others else "")
    return f"{which}\n\n{doc.text.strip()}\n\n{where}"


def _said(state, ctx, answer: str, hits: list, how: str) -> Result:
    p = prepared_of(state, ctx)
    return Result(p.question, p.query, p.how, "cv", p.filters.describe() if p.filters else "off", hits, False, None, "",
                  sanitize_answer(answer, hits), dict(p.timings), list(p.scope))


def fetch_cv(state, runtime) -> dict:
    ctx, plan, db = runtime.context, state["plan"], runtime.context.database
    if plan.mode == "nobody":
        text = "I could not tell whose CV you mean. Use a full name or an id, for example: show me the CV of CAND-004."
        return {"result": _said(state, ctx, text, [], plan.mode), "steps": step(state, "fetch_cv: nobody found")}
    if plan.mode == "ambiguous":
        text = "That name fits more than one candidate (" + "; ".join(plan.names) + "). Use the full name or the id."
        return {"result": _said(state, ctx, text, [], plan.mode), "steps": step(state, "fetch_cv: the name is ambiguous")}
    if plan.mode == "too_many":
        text = f"That is {len(plan.people)} candidates. Please name at most three, so that their whole CVs can be read."
        return {"result": _said(state, ctx, text, [], plan.mode), "steps": step(state, "fetch_cv: too many candidates")}
    if plan.mode == "job":
        job = db.get_job(plan.job_id)
        hits = passages(ctx.pipeline, job)
        return {"result": _said(state, ctx, shown(job, []), hits, plan.mode), "steps": step(state, f"fetch_cv: job post {job.doc_id}")}
    if plan.mode == "versions":
        lines = []
        for candidate_id in plan.people:
            versions = db.list_versions(candidate_id)
            lines.append(f"**{versions[0].name}** has {len(versions)} CV(s): "
                         + ", ".join(f"{(v.updated or '?')[:4]} ({v.doc_id}, {v.status})" for v in versions))
        text = "\n".join(lines) + "\n\nAsk for one by its year, for example: show me the 2023 CV of " + plan.people[0] + "."
        return {"result": _said(state, ctx, text, [], plan.mode), "steps": step(state, "fetch_cv: listed the versions")}
    docs, missing = [], []
    for candidate_id in plan.people:
        doc = db.get_cv(candidate_id, plan.version)
        (docs if doc else missing).append(doc or candidate_id)
    if missing:                                     # the year or doc id asked for does not exist for this candidate
        known = "; ".join(f"{c}: " + ", ".join(f"{(v.updated or '?')[:4]} ({v.doc_id})" for v in db.list_versions(c)) for c in missing)
        text = f"There is no CV for “{plan.version}”. Stored versions: {known}."
        return {"result": _said(state, ctx, text, [], plan.mode), "steps": step(state, "fetch_cv: no such version")}
    hits = []
    for doc in docs:
        hits += passages(ctx.pipeline, doc, len(hits) + 1)
    fetched = ", ".join(d.doc_id for d in docs)
    if plan.mode == "show":                         # the document itself is the answer: no LLM
        text = "\n\n---\n\n".join(shown(d, db.list_versions(d.candidate_id)) for d in docs)
        return {"result": _said(state, ctx, text, hits, plan.mode), "steps": step(state, f"fetch_cv: showed {fetched}")}
    retrieval = Retrieval("cv", hits, query=prepared_of(state, ctx).query)     # "read": the whole CVs are the passages to answer from
    return {"retrieval": retrieval, "keep": None, "steps": step(state, f"fetch_cv: read {fetched} ({len(hits)} passages)")}


def after_fetch(state) -> str:
    return "done" if "result" in state else "read"
