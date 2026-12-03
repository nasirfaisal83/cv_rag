"""Command line.

  python -m cv_rag index                              read data/, chunk, embed, store (both chunkings): a new version, from nothing
  python -m cv_rag ingest [--force]                   the same, but only what changed is embedded; works while the API runs
  python -m cv_rag ask "Which candidates know Kafka?" [--history "earlier question"] [--config naive] [--agent]
  python -m cv_rag eval [--config full] [--answers]   score eval/questions.json with one preset
  python -m cv_rag eval --agent [--answers]           the agent next to the pipeline, on the three question files
  python -m cv_rag agent-graph                        the agent's steps, as a Mermaid diagram
  python -m cv_rag compare [--check eval/baseline.json]   the ablation ladder, one table; --check fails if quality moved
  python -m cv_rag serve [--port 7863]                the Gradio demo
  python -m cv_rag api [--port 8000]                  the HTTP API, on this machine only; needs a key:
  python -m cv_rag apikey                             make a key for the API (prints the line for .env)
  python -m cv_rag eval --via-api                     the same questions over HTTP: must equal `eval`
  python -m cv_rag eval --cache [--agent] [--answers] the questions twice through the API's cache: same answers, 0 LLM calls
  python -m cv_rag traces [--last 20] [--json]        what the system did for the last questions (needs CV_RAG_TRACE=jsonl)
  python -m cv_rag outside-db [--forget INDEX_ID]     the indexes with rows in PostgreSQL; forget one that no longer exists
  python -m cv_rag cv "Tamar Klein" [--version 2023]  one whole CV from the database, by name or id
  python -m cv_rag candidates                         everyone in the database
  python -m cv_rag match JOB-ML-01 [--top 5] [--json] who fits a job post, by the rules alone (the agent: "Who fits JOB-ML-01?")
  python -m cv_rag bot                                the Telegram bot: answers the listed users through the HTTP API
  python -m cv_rag chat                               a conversation in the terminal (the chat agent; needs CV_RAG_LLM=openai)
  python -m cv_rag ask --chat "Who fits a Go job in Haifa?"   one question through the chat agent
  python -m cv_rag eval --chat [--regression] [--max-llm-calls N] [--record F | --replay F]   the chat agent, measured
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import warnings

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

warnings.filterwarnings("ignore")
console = Console()


def cmd_index(args):
    from .pipeline import Pipeline
    out = Pipeline.index(args.data)
    console.print(f"[green]✓[/] {out['docs']} documents → {out['sections']} section chunks, {out['naive']} naive chunks, "
                  f"graph with {out['graph']} nodes, {out['database']} documents in the database · version {out['version']}")
    for change in out["status_changes"]:
        console.print(f"  [dim]status:[/] {escape(change)}")


def cmd_ingest(args):
    """Bring the index up to date with data/: only what changed is embedded. Works while the API or the demo runs."""
    from .services.ingestion import ingest
    out = ingest(args.data, _index_dir(), force=args.force)
    if not out["built"]:
        console.print(f"[green]✓[/] nothing changed: version {out['version']} is up to date "
                      f"({out['docs']} documents, 0 chunks embedded)")
    else:
        console.print(f"[green]✓[/] version {out['version']} · {out['docs']} documents: {len(out['added'])} added, "
                      f"{len(out['changed'])} changed, {len(out['removed'])} removed, {out['unchanged']} unchanged\n"
                      f"  {out['embedded']} chunks embedded, {out['reused']} reused · graph: {out['graph']} nodes · "
                      f"{out['database']} documents in the database")
        for name, paths in (("added", out["added"]), ("changed", out["changed"]), ("removed", out["removed"])):
            if paths:
                console.print(f"  [dim]{name}:[/] {escape(', '.join(paths))}")
    for change in out["status_changes"]:
        console.print(f"  [dim]status:[/] {escape(change)}")
    if out.get("opensearch", "off") not in ("off", "ok"):
        console.print(f"  [yellow]OpenSearch: {escape(out['opensearch'])}. Run `python -m cv_rag ingest` again when it answers.[/]")
    if out.get("deleted_versions"):
        console.print(f"  [dim]deleted the old version(s) {', '.join(map(str, out['deleted_versions']))}: nobody reads them any more[/]")
    elif out["built"] and out.get("previous") is not None:
        console.print("  [dim]the old version is still held by a running program; it is deleted when that program has moved on[/]")


def _index_dir():
    from .pipeline import INDEX_DIR
    return INDEX_DIR


def cmd_cv(args):
    """Print one CV from the database. Reads only the database: no index lock, no models, so it works beside the demo."""
    from .pipeline import INDEX_DIR
    from .services.database import open_database
    db = open_database(INDEX_DIR, must_exist=True)
    people = sorted({cid for m in db.find_candidates(f"{args.who} CV") for cid in m.candidate_ids})   # a name or an id IS the argument
    if len(people) != 1:
        if people:
            console.print(f"[red]✗[/] {escape(args.who)!r} matches {len(people)} candidates. Use the full name or the id:")
            for line in db.list_candidates():
                if line.candidate_id in people:
                    console.print(f"   {line.candidate_id}  {escape(line.name or '')}")
        else:
            console.print(f"[red]✗[/] Nobody matches {escape(args.who)!r}. `python -m cv_rag candidates` lists everyone.")
        sys.exit(1)
    versions = db.list_versions(people[0])
    named = args.who.strip().lower()                    # "cand-009-2023" as the argument asks for that version
    doc = db.get_cv(people[0], args.version or (named if any(v.doc_id.lower() == named for v in versions) else None))
    if doc is None:
        known = ", ".join(f"{(v.updated or '?')[:4]} ({v.doc_id})" for v in versions)
        console.print(f"[red]✗[/] {versions[0].name} has no CV for {escape(str(args.version))!r}. Stored: {known}")
        sys.exit(1)
    if args.json:
        print(json.dumps(doc.as_dict(), ensure_ascii=False, indent=1))
        return
    console.print(Panel(Text(doc.text.strip()), title=f"{doc.candidate_id} · {doc.doc_id} · {doc.status} · updated {doc.updated}",
                        border_style="green" if doc.status == "current" else "yellow"))
    others = [f"{(v.updated or '?')[:4]} ({v.doc_id}, {v.status})" for v in versions if v.doc_id != doc.doc_id]
    console.print(f"[dim]file: data/{doc.file_path} · " + (f"other versions: {', '.join(others)}" if others else "no other version") + "[/]")


def cmd_match(args):
    """Who fits a job post, by the rules alone: what the agent's shortlist is ranked by. No LLM, no model, no index
    lock: it reads the database and the chunk file of the current version, so it works while the API or the demo runs."""
    from .graph import build_graph
    from .index import current_dir, load_chunks
    from .pipeline import INDEX_DIR
    from .services import matching
    from .services.database import open_database
    home = current_dir(INDEX_DIR)                        # one version for both: the database and the graph
    db = open_database(home, must_exist=True)
    try:
        job = db.get_job(args.job)
        if job is None:
            console.print(f"[red]✗[/] There is no job post {escape(args.job)!r}. Job posts: "
                          + ", ".join(j.job_id or j.doc_id for j in db.list_jobs()))
            sys.exit(1)
        cvs = db.current_cvs()
    finally:
        db.close()
    graph = build_graph(load_chunks(home / "sections"))
    req = matching.requirements(job, graph, sorted({lang for cv in cvs for lang in cv.languages}))
    fits = matching.rank(req, cvs, graph)
    if args.json:
        from dataclasses import asdict
        print(json.dumps({"requirements": {k: v for k, v in asdict(req).items() if k != "text"},
                          "fits": [asdict(f) for f in fits]}, ensure_ascii=False, indent=1))
        return
    years = f"at least {req.min_years} years" if req.min_years is not None else "no minimum years"
    console.print(f"[bold]{escape(req.job_id)}[/] · {escape(req.title)} · {escape(matching.place_words(req))} · {years}")
    for kind, groups in (("must have", req.must), ("nice to have", req.nice)):
        console.print(f"  [dim]{kind}:[/] " + escape(", ".join(g.label() for g in groups) or "nothing the rules could read"))
    for kind, line in req.unread:
        console.print(f"  [yellow]not checkable ({kind}):[/] {escape(line)}")
    for line in req.dropped:
        console.print(f"  [yellow]not used (it names a protected attribute):[/] {escape(line)}")
    if not req.sections:
        console.print("  [yellow]no Must have / Nice to have section was found: only the place and the years are checked[/]")
    t = Table(title=f"{sum(f.meets for f in fits)} of {len(fits)} candidates meet the place, the years and every must-have")
    for col in ("#", "candidate", "city", "years", "must", "nice", "meets", "missing"):
        t.add_column(col)
    for n, f in enumerate(fits[:args.top] if args.top else fits, 1):
        t.add_row(str(n), escape(f"{f.name} ({f.candidate_id})"), escape(f.location or "?"), "?" if f.years is None else str(f.years),
                  f"{sum(f.must)}/{len(f.must)}", f"{sum(f.nice)}/{len(f.nice)}", "[green]yes[/]" if f.meets else "no",
                  escape(", ".join(f.missing(req)) or "—"))
    console.print(t)
    console.print(f"[dim]the rules alone. The agent's answer to “Who fits {req.job_id}?” names the first {matching.SHORTLIST} of "
                  f"this order; with an LLM, its reading of a not-checkable line can move them within it[/]")


def cmd_candidates(args):
    from .pipeline import INDEX_DIR
    from .services.database import open_database
    lines = open_database(INDEX_DIR, must_exist=True).list_candidates()
    t = Table(title=f"{len(lines)} candidates")
    for col in ("id", "name", "headline", "city", "years", "CVs"):
        t.add_column(col)
    for c in lines:
        t.add_row(c.candidate_id, c.name or "—", c.headline or "—", c.location or "—", "—" if c.years is None else str(c.years), str(c.versions))
    console.print(t)


def show_chat_answer(r) -> None:
    """One answer of the chat agent in the terminal: the answer, then where its [n] come from, then the tools used."""
    console.print(Panel(Text((r.answer or "").replace("&lt;", "<")), border_style="red" if r.refused else "green",
                        title="refused" if r.refused else r.route))
    for h in r.hits:
        if r.route != "cv":
            console.print(f"[dim][{h['rank']}] {escape(h['meta'].get('name') or h['doc_id'])} · {escape(h['source'])} › "
                          f"{escape(h['section'])}[/]")
    tools = " → ".join(s.split(":")[0] for s in r.steps) or "none"
    console.print(f"[dim]tools: {escape(tools)} · LLM calls: {r.llm_calls} · fallbacks: "
                  f"{escape(', '.join(r.fallbacks)) or 'none'} · {r.timings.get('total_ms', 0)} ms[/]")


def _chat_agent():
    from .pipeline import PRESETS, Pipeline
    from .services.chat import ChatAgent
    from .services.database import open_database
    p = Pipeline(PRESETS["full"])
    p.warm_up()
    return ChatAgent(p, open_database(p.home, must_exist=True))


def cmd_chat(args):
    """A conversation in the terminal. /new forgets it; Ctrl+D or /quit ends it. The conversation lives here only."""
    from .models import LLMUnavailable
    from .services.chat.evaluation import remembered
    from .services.tracing import make_tracer, new_trace_id, traced
    from .settings import get_settings
    agent, turns = _chat_agent(), []
    tracer = make_tracer(get_settings())
    conversation = new_trace_id()                     # an id for this conversation: a trace groups its turns by it
    console.print("[dim]Ask about the candidates, a job, or anything else. /new starts again, /quit ends.[/]")
    while True:
        try:
            question = console.input("[bold]you>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if question in ("/quit", "/exit"):
            return
        if question == "/new":
            turns, conversation = [], new_trace_id()
            console.print("[dim]A new conversation.[/]")
            continue
        if not question:
            continue
        try:
            r = traced(tracer, lambda: agent.ask(question, turns), session=conversation, trace_id=new_trace_id(), source="cli",
                       path="chat", fingerprint=agent.pipeline.fingerprint, index_version=agent.pipeline.version)
        except LLMUnavailable as e:                   # its line is written: a question that failed leaves one too
            console.print(f"[red]The chat needs its LLM, and it is not available ({escape(str(e))}).[/]")
            continue
        show_chat_answer(r)
        turns = [*turns, remembered(question, r)][-10:]


def cmd_ask(args):
    if args.chat:                                     # one question through the chat agent, with no earlier turns
        from .services.tracing import make_tracer, new_trace_id, traced
        from .settings import get_settings
        agent = _chat_agent()
        r = traced(make_tracer(get_settings()), lambda: agent.ask(args.question), trace_id=new_trace_id(), source="cli",
                   path="chat", fingerprint=agent.pipeline.fingerprint, index_version=agent.pipeline.version)
        if args.json:
            print(json.dumps(r.as_dict(), ensure_ascii=False, indent=1))
        else:
            show_chat_answer(r)
        return
    from .pipeline import PRESETS, Pipeline
    p = Pipeline(PRESETS[args.config])
    p.warm_up()                                       # loading time is not question time
    previous = []
    for earlier in args.history or []:                # replay the earlier questions so "the above" has a meaning
        previous = [h["doc_id"] for h in p.ask(earlier, [], generate=False).hits]
    asker = p
    if args.agent:                                    # the same question through the agent: it may route, retry or fetch a CV
        from .pipeline import INDEX_DIR
        from .services.agents import AgenticRAG
        from .services.database import open_database
        asker = AgenticRAG(p, open_database(p.home, must_exist=True))
    from .services.tracing import make_tracer, new_trace_id, traced
    from .settings import get_settings
    tracer = make_tracer(get_settings())                  # one line in traces/ and/or a trace in Langfuse, when tracing is on
    r = traced(tracer, lambda: asker.ask(args.question, args.history or [], generate=not args.no_answer, previous=previous),
               trace_id=new_trace_id(), source="cli", path="agent" if args.agent else "ask", fingerprint=p.fingerprint,
               index_version=p.version)                   # a question that failed leaves its line too
    if args.json:
        print(json.dumps(r.as_dict(), ensure_ascii=False, indent=1))
        return
    console.print(f"[dim]query:[/] {r.query}  [dim]({r.how}) · route: {r.route} · filters: {r.filters}[/]")
    t = Table(title=f"Retrieved (K={p.cfg.k})", show_lines=False)
    for col in ("#", "candidate", "source › section", "score", "via"):
        t.add_column(col)
    for h in r.hits:
        score = "—" if h["score"] is None else f"{h['score']:.3f}"         # a fetched CV has no score: nothing was ranked
        t.add_row(str(h["rank"]), h["meta"].get("name") or "—", f"{h['source']} › {h['section']}", score, h["via"])
    console.print(t)
    if r.relevance is not None:
        console.print(f"[dim]best cross-encoder relevance: {r.relevance}  (refuse below {p.cfg.refuse_below})[/]")
    if r.answer is not None:        # Text(): the answer is shown as it is, never read as terminal markup. "&lt;" is the
        shown = Text(r.answer.replace("&lt;", "<"))    # escaping a Markdown page needs; a terminal shows the plain "<"
        console.print(Panel(shown, title="Answer" + (" · refused" if r.refused else ""), border_style="red" if r.refused else "green"))
    for n, line in enumerate(r.steps, 1):             # only the agent fills these
        console.print(f"[dim]step {n}:[/] {escape(line)}")
    if r.steps:
        console.print(f"[dim]searches: {r.attempts} · LLM calls: {r.llm_calls} · fallbacks: {escape(', '.join(r.fallbacks)) or 'none'}[/]")
    console.print(f"[dim]{r.timings}[/]")


def cmd_agent_graph(args):
    from .services.agents.agentic_rag import compiled_graph
    print(compiled_graph().get_graph().draw_mermaid())


def cmd_eval_agent(args):
    """The agent next to the plain pipeline, on the 15 questions, the agent's own 14 and the 3 job posts.
    Rows 1 and 2 use no LLM and cost nothing. --answers adds rows 3 and 4, with the configured LLM."""
    from pydantic import BaseModel

    from .evaluate import QUESTIONS, evaluate, load_questions
    from .pipeline import INDEX_DIR, PRESETS, Pipeline
    from .services.agents import AgenticRAG
    from .services.agents.context import CountingLLM
    from .services.database import open_database

    class Ping(BaseModel):
        ok: bool

    p = Pipeline(PRESETS["full"])
    agent = AgenticRAG(p, open_database(p.home, must_exist=True))
    only = set(args.only.split(",")) if args.only else None
    files = [args.questions] if str(args.questions) != str(QUESTIONS) else \
        [QUESTIONS, QUESTIONS.with_name("questions_agent.json"), QUESTIONS.with_name("questions_jobs.json")]
    if args.answers:                                  # one small call first: no point in running 29 questions on a dead endpoint
        counter = p._llm = CountingLLM(p.llm)
        ping, reason = counter.structured("You are a connection test.", 'Reply with this JSON object: {"ok": true}', Ping, 20)
        if ping is None:
            console.print(f"[red]✗ The LLM ({escape(p.llm.name)}) did not return usable JSON ({reason}). Nothing was measured.[/]")
            sys.exit(1)
    for path in files:
        questions, seen = load_questions(path), []

        def by_agent(question, *, history, previous, generate):
            r = agent.ask(question, history, generate=generate, previous=previous)
            seen.append(r)
            return r

        runs = [("full", evaluate(p, questions, False, only, name="full"), None),
                ("agent, no LLM", evaluate(p, questions, False, only, by_agent, "agent, no LLM"), list(seen))]
        if args.answers:
            before = counter.calls
            runs.append((f"full + {p.llm.name}", evaluate(p, questions, True, only, name="full + LLM"), counter.calls - before))
            seen.clear()
            runs.append((f"agent + {p.llm.name}", evaluate(p, questions, True, only, by_agent, "agent + LLM"), list(seen)))
        t = Table(title=f"{pathlib.Path(path).name} · {len(runs[0][1]['rows'])} questions")
        for col in ("row", "hit@k", "recall@k", "mrr", "refusals", "stale", "passed", "avg ms", "LLM calls", "fallbacks"):
            t.add_column(col)
        for label, res, extra in runs:
            m = res["metrics"]
            calls = "0" if extra is None else str(extra) if isinstance(extra, int) else str(sum(r.llm_calls for r in extra))
            falls = "—" if not isinstance(extra, list) else str(sum(len(r.fallbacks) for r in extra))
            t.add_row(label, *[str(m[c]) for c in ("hit@k", "recall@k", "mrr", "refusals", "stale", "passed", "avg_ms")], calls, falls)
        console.print(t)
        ids = [x["id"] for x in runs[0][1]["rows"]]
        console.print("[dim]passed, question by question:[/]")
        for label, res, _ in runs:
            console.print(f"  {label:<28} " + " ".join(f"[green]{i}✓[/]" if x["pass"] else f"[red]{i}✗[/]" for i, x in zip(ids, res["rows"])))
        for label, res, extra in runs:
            for n, x in enumerate(res["rows"]):
                if not x["pass"] or (isinstance(extra, list) and extra[n].fallbacks):
                    detail = "" if not isinstance(extra, list) else f" · steps: {' → '.join(s.split(':')[0] for s in extra[n].steps)}" \
                        + (f" · fallbacks: {', '.join(extra[n].fallbacks)}" if extra[n].fallbacks else "")
                    console.print(f"  [dim]{label} · {x['id']}:[/] {escape(x['note'])}{escape(detail)}")
    if args.answers:
        console.print(f"[dim]LLM calls in this run, the test call included: {counter.calls}[/]")


def cmd_eval_chat(args):
    """The chat agent with the configured LLM: the conversations of eval/conversations.json and, with --regression,
    the two question files (the job-post file is the rule agent's). Every call is counted and capped (--max-llm-calls); --record keeps every reply, and
    --replay answers from such a recording instead of the LLM, for free."""
    from pydantic import BaseModel

    from .evaluate import QUESTIONS, load_questions
    from .models import Capped, CountingLLM, LLMUnavailable
    from .services.chat.evaluation import run_conversations, run_questions
    from .services.chat.recording import Recorder, Replayer

    class Ping(BaseModel):
        ok: bool

    agent = _chat_agent()
    p = agent.pipeline
    only = set(args.only.split(",")) if args.only else None
    path = pathlib.Path(args.questions) if args.questions and str(args.questions) != str(QUESTIONS) else \
        QUESTIONS.with_name("conversations.json")
    talks = load_questions(path)
    if args.replay:
        inner = Replayer(args.replay)
        cap = Capped(inner, 10 ** 6)
    else:
        if not p.llm.name.startswith("openai:"):
            console.print(f"[red]✗ The chat needs an OpenAI-compatible LLM; CV_RAG_LLM gives {escape(p.llm.name)}.[/]")
            sys.exit(1)
        cap = Capped(p.llm, args.max_llm_calls)
        ping, reason = cap.structured("You are a connection test.", 'Reply with this JSON object: {"ok": true}', Ping, 20)
        if ping is None:
            console.print(f"[red]✗ The LLM ({escape(p.llm.name)}) did not answer the test call ({reason}). Nothing was measured.[/]")
            sys.exit(1)
    llm = CountingLLM(Recorder(cap, args.record) if args.record and not args.replay else cap)   # the test call is not recorded
    from .services.tracing import make_tracer, new_trace_id
    from .settings import get_settings
    tracer, run = make_tracer(get_settings()), new_trace_id()[:8]     # with tracing on: a trace and a score for every turn

    def shown(row, r):
        mark = "[green]✓[/]" if row["pass"] else "[red]✗[/]"
        console.print(f"{mark} {row['id']:<8} {r.llm_calls} call(s) · {escape(' → '.join(row['steps']) or '-')} · "
                      f"{escape(row['note'])}")

    sets = []
    try:
        if args.regression:
            overrides = {k: v for k, v in talks.get("overrides", {}).items() if k != "about"}
            for name in ("questions.json", "questions_agent.json"):     # the job-post file is the rule agent's: the
                #                                                       chat never uses the saved posts
                console.print(f"[bold]{name}[/]")
                sets.append((name, []))                  # filled as it goes: a stop by the cap keeps what was measured
                run_questions(agent, load_questions(QUESTIONS.with_name(name))["questions"], overrides, llm, only, shown,
                              sets[-1][1], tracer, run)
        else:
            console.print(f"[bold]{path.name}[/]")
            sets.append((path.name, []))
            run_conversations(agent, talks["conversations"], llm, only, shown, sets[-1][1], tracer, run)
    except LLMUnavailable as e:
        console.print(f"[red]Stopped: {escape(str(e))}. What was measured before it is above.[/]")
    t = Table(title="the chat agent" + (" (replayed)" if args.replay else ""))
    for col in ("set", "passed", "stale", "LLM calls", "fallbacks"):
        t.add_column(col)
    for name, rows in sets:
        t.add_row(name, f"{sum(r['pass'] for r in rows)}/{len(rows)}", str(sum(bool(r.get('stale')) for r in rows)),
                  str(sum(r["llm_calls"] for r in rows)), str(sum(len(r["fallbacks"]) for r in rows)))
    console.print(t)
    console.print(f"[dim]LLM calls in this run{', replayed' if args.replay else ', the test call included'}: {cap.calls}[/]")
    if tracer.on:
        tracer.flush(15)                              # the last traces and scores, before the program ends
        console.print(f"[dim]Traced: every turn, with its pass or fail as a score. Sessions: eval-{run}-<conversation>.[/]")


def cmd_eval(args):
    if args.chat:
        return cmd_eval_chat(args)
    if args.cache:                                       # with or without --agent: twice through the API's cache
        return cmd_eval_cache(args)
    if args.agent:
        return cmd_eval_agent(args)
    if args.via_api:
        return cmd_eval_via_api(args)
    from .evaluate import evaluate, load_questions
    from .pipeline import PRESETS, Pipeline
    only = set(args.only.split(",")) if args.only else None
    res = evaluate(Pipeline(PRESETS[args.config]), load_questions(args.questions), generate=args.answers, only=only)
    t = Table(title=f"eval · {args.config}")
    for col in ("id", "type", "route", "hit", "recall", "rr", "relevance", "ms", "note"):
        t.add_column(col)
    for x in res["rows"]:
        f = lambda v: "" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
        t.add_row(x["id"], x["type"], x["route"], f(x["hit"]), f(x["recall"]), f(x["rr"]), f(x["relevance"]), str(x["ms"]),
                  ("[green]" if x["pass"] else "[red]") + x["note"])
    console.print(t)
    console.print(res["metrics"])


def cmd_compare(args):
    from .evaluate import COLUMNS, as_markdown, baseline_of, check_baseline, compare, load_questions
    from dataclasses import replace

    from .pipeline import LADDER
    questions = load_questions(args.questions)
    ladder = [replace(c, backend=args.backend) for c in LADDER] if args.backend else LADDER
    results = compare(configs=ladder, questions=questions, generate=args.answers)
    t = Table(title=f"Ablation on {ladder[0].backend}: each row adds one feature to the previous one")
    t.add_column("config")
    for c in COLUMNS:
        t.add_column(c, justify="right")
    for r in results:
        t.add_row(r["config"], *[str(r["metrics"][c]) for c in COLUMNS])
    console.print(t)
    if args.markdown:
        print(as_markdown(results))
    if args.save:                                     # pin today's quality columns, so a later change can be checked against them
        import pathlib
        about = "Quality columns of `python -m cv_rag compare` with the real models. Compare with: compare --check <this file>"
        pathlib.Path(args.save).write_text(json.dumps(
            {"about": about, "questions": len(questions["questions"]), "rows": baseline_of(results)}, indent=1) + "\n")
        console.print(f"[green]✓[/] baseline written to {args.save}")
    if args.check:
        diffs = check_baseline(results, args.check)
        for d in diffs:
            console.print(f"[red]✗ {d}[/]")
        if diffs:
            sys.exit(1)
        console.print(f"[green]✓[/] every quality column equals {args.check}")


def cmd_eval_via_api(args):
    """The same questions, asked over HTTP: an in-process client, the real app, the real pipeline. Retrieval only
    (POST /api/v1/search), so it is free. Every quality column and every question must equal the direct run."""
    import hashlib
    import secrets

    from fastapi.testclient import TestClient

    from .api.main import create_app
    from .evaluate import QUALITY, evaluate, load_questions
    from .pipeline import INDEX_DIR, PRESETS, Pipeline, Result
    from .services.database import open_database
    from .settings import Settings
    only = set(args.only.split(",")) if args.only else None
    questions, p = load_questions(args.questions), Pipeline(PRESETS[args.config])
    if args.api_url:                                     # a running API (the container), over real HTTP
        return _eval_remote(args, questions, p, only)
    database = open_database(p.home, must_exist=True)       # the database of the version this pipeline reads
    key = secrets.token_urlsafe(32)                      # a key that lives for this run only
    settings = Settings(api_key_hashes=hashlib.sha256(key.encode()).hexdigest(), api_rate_per_minute=1_000_000)
    direct = evaluate(p, questions, generate=False, only=only)
    with TestClient(create_app(pipeline=p, database=database, settings=settings)) as client:
        def ask(question, *, history, previous, generate):
            reply = client.post("/api/v1/search", headers={"X-API-Key": key},
                                json={"question": question, "history": history, "previous": previous})
            if reply.status_code != 200:
                raise RuntimeError(f"POST /api/v1/search answered {reply.status_code} for: {question}")
            return Result(**reply.json())
        via = evaluate(p, questions, generate=False, only=only, ask=ask, name=f"{args.config} over HTTP")
    database.close()
    t = Table(title=f"{pathlib.Path(args.questions).name} · in process and over HTTP")
    for col in ("row", "hit@k", "recall@k", "mrr", "refusals", "stale", "passed", "avg ms"):
        t.add_column(col)
    for res in (direct, via):
        m = res["metrics"]
        t.add_row(res["config"], *(str(m[c]) for c in QUALITY), str(m["avg_ms"]))
    console.print(t)
    same = ("id", "route", "refused", "relevance", "hit", "recall", "rr", "stale", "pass", "note")
    diffs = [f"{c}: {direct['metrics'][c]} in process, {via['metrics'][c]} over HTTP"
             for c in QUALITY if direct["metrics"][c] != via["metrics"][c]]
    diffs += [f"{a['id']}: {k} is {a[k]!r} in process, {b[k]!r} over HTTP"
              for a, b in zip(direct["rows"], via["rows"]) for k in same if a[k] != b[k]]
    if diffs:
        console.print("[red]✗ the API does not answer like the pipeline:[/]\n  " + "\n  ".join(escape(d) for d in diffs))
        sys.exit(1)
    console.print(f"[green]✓ {len(via['rows'])} questions: every quality column and every question is the same over HTTP[/]")


def cmd_eval_cache(args):
    """The questions through the API twice, in process: cold, then warm. The cache may change the time and nothing
    else, so the warm pass must give the same answers, from the cache, with no LLM call."""
    import hashlib
    import secrets
    import time

    from fastapi.testclient import TestClient

    from .api.main import create_app
    from .evaluate import QUALITY, load_questions, score, summarize
    from .models import Capped, LLMUnavailable
    from .pipeline import INDEX_DIR, PRESETS, Pipeline, Result
    from .services.database import open_database
    from .settings import Settings, get_settings

    only = set(args.only.split(",")) if args.only else None
    questions = [q for q in load_questions(args.questions)["questions"] if not only or q["id"] in only]
    p = Pipeline(PRESETS[args.config])
    p.warm_up()
    database = open_database(p.home, must_exist=True)       # the database of the version this pipeline reads
    llm = None
    if args.answers:                                     # the only place a paid call can come from: counted, and capped
        llm = p._llm = Capped(p.llm, args.max_llm_calls)
    agent = None
    if args.agent:
        from .services.agents import AgenticRAG
        agent = AgenticRAG(p, database)
    path = "/api/v1/ask-agentic" if args.agent else "/api/v1/ask" if args.answers else "/api/v1/search"
    bodies = []
    for item in questions:                               # the conversation memory of a follow-up, replayed as evaluate() does
        previous = []
        for earlier in item.get("history", []):
            previous = [h["doc_id"] for h in p.ask(earlier, [], generate=False).hits]
        body = {"question": item["question"], "history": item.get("history", []), "previous": previous}
        bodies.append(body if path.endswith("/search") else {**body, "generate": bool(args.answers)})
    key = secrets.token_urlsafe(32)
    chosen = get_settings()                              # Redis when that is the cache in use (CV_RAG_CACHE=redis), else memory
    where = {"cache": "redis", "redis_url": chosen.redis_url, "redis_password_file": chosen.redis_password_file} \
        if chosen.cache.lower() == "redis" else {"cache": "memory", "cache_size": 10_000}
    settings = Settings(api_key_hashes=hashlib.sha256(key.encode()).hexdigest(), api_rate_per_minute=1_000_000,
                        api_llm_calls_per_day=1_000_000, trace="off", **where)
    passes = []
    with TestClient(create_app(pipeline=p, agent=agent, database=database, settings=settings)) as client:
        for name in ("cold", "warm"):
            calls, started, replies = (llm.calls if llm else 0), time.perf_counter(), []
            for item, body in zip(questions, bodies):
                reply = client.post(path, json=body, headers={"X-API-Key": key})
                if reply.status_code != 200:
                    console.print(f"[red]✗ {item['id']}: {path} answered {reply.status_code} "
                                  f"({escape(reply.json()['error']['message'])})[/]")
                    sys.exit(1)
                replies.append((reply.headers.get("x-cache"), reply.json()))
            passes.append({"name": name, "seconds": time.perf_counter() - started, "calls": (llm.calls if llm else 0) - calls,
                           "hits": sum(state == "hit" for state, _ in replies), "replies": replies})
    database.close()
    t = Table(title=f"{pathlib.Path(args.questions).name} · {path} · cache in {where['cache']} · "
                    f"{'answers by ' + p.llm.name if args.answers else 'retrieval only'}")
    for col in ("pass", "questions", "from the cache", "LLM calls", "passed", "wall-clock s", "ms per question"):
        t.add_column(col)
    for run in passes:
        rows = [score(item, Result(**reply)) for item, (_, reply) in zip(questions, run["replies"])]
        run["metrics"] = summarize(rows)
        t.add_row(run["name"], str(len(rows)), str(run["hits"]), str(run["calls"]), run["metrics"]["passed"],
                  f"{run['seconds']:.2f}", str(round(run["seconds"] * 1000 / max(len(rows), 1))))
    console.print(t)
    cold, warm = passes
    if cold["hits"]:                                     # Redis kept answers of an earlier run: that is the point, but say it
        console.print(f"[dim]{cold['hits']} of the first pass's answers came from the cache already (an earlier run): "
                      f"they are compared with themselves. For a check of the answers, empty the cache first.[/]")
    untimed = lambda reply: {k: v for k, v in reply.items() if k != "timings"}  # noqa: E731
    problems = [f"{item['id']}: the warm answer differs from the cold one" for item, (_, a), (_, b)
                in zip(questions, cold["replies"], warm["replies"]) if untimed(a) != untimed(b)]
    problems += [f"{item['id']}: not served from the cache ({state})" + (" · it used a fallback, which is never stored" if reply["fallbacks"] else "")
                 for item, (state, reply) in zip(questions, warm["replies"]) if state != "hit"]
    problems += [f"{c}: {cold['metrics'][c]} cold, {warm['metrics'][c]} warm" for c in QUALITY if cold["metrics"][c] != warm["metrics"][c]]
    if warm["calls"]:
        problems.append(f"the warm pass made {warm['calls']} LLM call(s)")
    if problems:
        console.print("[red]✗ the cache changed more than the time:[/]\n  " + "\n  ".join(escape(x) for x in problems))
        sys.exit(1)
    console.print(f"[green]✓ {len(questions)} questions: the warm pass gave the same answers, all from the cache, with 0 LLM calls "
                  f"({cold['seconds'] / max(warm['seconds'], 1e-9):.0f}× faster)[/]")


def cmd_traces(args):
    """The last questions, from the trace files: what the system did for each.
    --forget: delete from Langfuse every trace with content (prompts, answers) that this machine sent."""
    from .services.tracing import TRACE_DIR, read_traces
    from .settings import get_settings
    settings = get_settings()
    folder = settings.trace_dir or TRACE_DIR
    if args.forget:
        from .services.langfuse import LangfuseFailed, LangfuseRefused, forget_all
        try:
            deleted = forget_all(settings)
        except (LangfuseFailed, LangfuseRefused) as e:
            console.print(f"[red]✗[/] {escape(str(e))}. Nothing was forgotten: the files in {folder}/langfuse are kept "
                          "for the next try. Is Langfuse up (make up-trace)?")
            sys.exit(1)
        console.print(f"Langfuse was asked to delete {deleted} trace(s) with content. It hides them at once and removes them "
                      "from its disk within a few minutes.\n[dim]A trace that was still on its way is caught by a second "
                      "request: at the next ingest, or run this again in a few minutes. Traces without content (ids and "
                      "numbers only) are kept. The API's container keeps its own list: run this inside it too "
                      "(docker compose --profile app exec api python -m cv_rag traces --forget). "
                      "To delete everything Langfuse holds: make trace-wipe.[/]")
        return
    lines = read_traces(folder, args.last)
    if args.json:
        for line in lines:
            print(json.dumps(line, ensure_ascii=False))
        return
    if not lines:
        console.print(f"No traces in {folder}.\n[dim]CV_RAG_TRACE is {escape(settings.trace)}. This list reads the trace "
                      "files: switch them on with CV_RAG_TRACE=jsonl in .env (jsonl,langfuse for both; "
                      "CV_RAG_TRACE_CONTENT=full to keep the question and the answer too).[/]")
        return
    full = any("question" in line for line in lines)
    # A question (kept with CV_RAG_TRACE_CONTENT=full) is text from outside. Rich markup is escaped below; control
    # characters are removed here, so that nothing in a trace can move the cursor or clear the screen of whoever reads it.
    clean = lambda text: re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", str(text))  # noqa: E731
    t = Table(title=f"the last {len(lines)} questions · {folder}", show_lines=False)
    for col in ("time (UTC)", "where", "route", "steps", "searches", "LLM calls", "outcome", "ms", "cache", "found") + (("question",) if full else ()):
        t.add_column(col)
    for x in lines:
        if x.get("status", "ok") != "ok":
            outcome = f"[red]{x['status']}[/]"
        else:
            outcome = f"refused ({x.get('refusal_reason')})" if x.get("refused") else "answered"
            if x.get("fallbacks"):                   # a rule stood in for the LLM: never silent
                outcome += f" [yellow]· fallback: {', '.join(x['fallbacks'])}[/]"
        found = ", ".join(dict.fromkeys(h["doc_id"] for h in x.get("hits", [])))
        row = [x["time"][11:19], f"{x['source']} {x['path']}", x.get("route", ""), " → ".join(x.get("steps", [])) or "—",
               str(x.get("attempts", "")) if x.get("steps") else "—", str(x.get("llm_calls", "")) if x.get("steps") else "—", outcome,
               str(x.get("timings", {}).get("total_ms", "")), x.get("cache", ""), found or "—"]
        t.add_row(*(clean(cell) for cell in row), *(([escape(clean(x.get("question", ""))[:60])]) if full else []))
    console.print(t)
    console.print(f"[dim]steps, searches and LLM calls are counted by the agent; the pipeline runs its fixed steps (—).\n"
                  f"trace ids and every field: python -m cv_rag traces --last {args.last} --json[/]")


def _eval_remote(args, questions, p, only):
    """`eval --via-api --api-url URL`: the same questions to a running API over real HTTP, with the key in
    CV_RAG_DEMO_API_KEY. Its index is its own (the container builds one from the same data/), so this checks that it
    answers like the pipeline here: every quality column, and route, refusal, hits and rank question by question.
    The relevance is a model's score: a difference in its second decimal is shown, not counted as a failure."""
    import json as _json
    import urllib.request

    from .evaluate import QUALITY, evaluate
    from .pipeline import Result
    from .settings import get_settings
    key = get_settings().demo_api_key
    if key is None:
        console.print("[red]✗[/] set CV_RAG_DEMO_API_KEY to a key of that API")
        sys.exit(2)

    def ask(question, *, history, previous, generate):
        body = _json.dumps({"question": question, "history": history, "previous": previous}).encode()
        request = urllib.request.Request(args.api_url.rstrip("/") + "/api/v1/search", data=body, method="POST",
                                         headers={"X-API-Key": key.get_secret_value(), "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as reply:          # noqa: S310  (a URL the user gave)
            return Result(**_json.load(reply))
    direct = evaluate(p, questions, generate=False, only=only)
    remote = evaluate(p, questions, generate=False, only=only, ask=ask, name=f"{args.config} at {args.api_url}")
    t = Table(title=f"{pathlib.Path(args.questions).name} · here and at {args.api_url}")
    for col in ("row", "hit@k", "recall@k", "mrr", "refusals", "stale", "passed", "avg ms"):
        t.add_column(col)
    for res in (direct, remote):
        t.add_row(res["config"], *(str(res["metrics"][c]) for c in QUALITY), str(res["metrics"]["avg_ms"]))
    console.print(t)
    same = ("id", "route", "refused", "hit", "recall", "rr", "stale", "pass", "note")
    diffs = [f"{c}: {direct['metrics'][c]} here, {remote['metrics'][c]} there" for c in QUALITY if direct["metrics"][c] != remote["metrics"][c]]
    diffs += [f"{a['id']}: {k} is {a[k]!r} here, {b[k]!r} there" for a, b in zip(direct["rows"], remote["rows"]) for k in same if a[k] != b[k]]
    near = [f"{a['id']}: relevance {a['relevance']} here, {b['relevance']} there" for a, b in zip(direct["rows"], remote["rows"])
            if a["relevance"] != b["relevance"]]
    if near:
        console.print("[dim]relevance (a model's score; not counted):[/] " + escape("; ".join(near)))
    if diffs:
        console.print("[red]✗ the API does not answer like the pipeline:[/]\n  " + "\n  ".join(escape(d) for d in diffs))
        sys.exit(1)
    console.print(f"[green]✓ {len(remote['rows'])} questions: every quality column and every question is the same at {escape(args.api_url)}[/]")


def cmd_outside_db(args):
    """The indexes that have rows in the outside database. Rows of an index that no longer exists (its folder deleted,
    a container volume removed, the database switched off before a CV was removed) stay until they are forgotten here."""
    if args.forget:
        from .services.opensearch.client import checked_id
        try:
            checked_id(args.forget)                     # an id, never a pattern such as "*"
        except ValueError as e:
            console.print(f"[red]✗[/] {escape(str(e))}")
            sys.exit(2)
    from .index import index_id
    from .pipeline import INDEX_DIR
    from .services.database import Database, outside_url
    url = outside_url()
    if url is None:                                      # the listing works on a SQLite file just as well
        console.print("[dim]No outside database is set (CV_RAG_DATABASE_URL): the CVs are in a SQLite file per index version.[/]")
        from .services.opensearch import client as opensearch
        if opensearch.configured():
            if args.forget:
                from .index import index_id
                from .pipeline import INDEX_DIR
                if args.forget == index_id(INDEX_DIR) and not args.force:
                    console.print("[red]✗[/] that is this index's own id: its OpenSearch indexes would be gone until the next `ingest`. Add --force to do it anyway.")
                    sys.exit(2)
                console.print(f"[green]✓[/] OpenSearch indexes deleted: {', '.join(opensearch.forget(args.forget)) or 'none'}")
            else:
                found = opensearch.indexes()
                console.print("OpenSearch: " + (", ".join(f"{name} ({n})" for name, n in sorted(found.items())) or "no cv_rag index"))
        return
    mine = index_id(INDEX_DIR)
    database = Database(url, (mine, 0))
    from .services.opensearch import client as opensearch
    try:
        if args.forget:
            if args.forget == mine and not args.force:
                console.print("[red]✗[/] that is this index's own id: its CVs would be gone until the next `index`. Add --force to do it anyway.")
                sys.exit(2)
            console.print(f"[green]✓[/] {database.forget_index(args.forget)} rows of index {escape(args.forget)} deleted")
            if opensearch.configured():
                console.print(f"[green]✓[/] OpenSearch indexes deleted: {', '.join(opensearch.forget(args.forget)) or 'none'}")
            return
        t = Table(title=f"indexes with rows in {url.render_as_string(hide_password=True)}")
        for col in ("index id", "versions", "rows", "last written", ""):
            t.add_column(col)
        for line in database.indexes():
            t.add_row(line["index_id"] or "(none)", line["versions"], str(line["rows"]), str(line["last_written"]),
                      "this index" if line["index_id"] == mine else "")
        console.print(t)
        if opensearch.configured():
            found = opensearch.indexes()
            console.print("OpenSearch: " + (", ".join(f"{name} ({n})" for name, n in sorted(found.items())) or "no cv_rag index"))
        console.print("[dim]Rows of an index that no longer exists: python -m cv_rag outside-db --forget <index id>[/]")
    finally:
        database.close()


def cmd_apikey(args):
    """A new key for the API. Only its SHA-256 goes into the settings, so the file that holds it cannot be used to call the API."""
    import hashlib
    import secrets
    key = secrets.token_urlsafe(32)                      # 32 random bytes
    digest = hashlib.sha256(key.encode()).hexdigest()
    print(f"""A new API key. It is shown once and stored nowhere: copy it now.

  key:    {key}

Put this line in .env (to allow several keys, separate their hashes with commas):

  CV_RAG_API_KEY_HASHES={digest}

Send the key in the X-API-Key header:

  curl -H "X-API-Key: {key}" http://127.0.0.1:8000/api/v1/candidates""")


def cmd_api(args):
    import uvicorn

    from .api.main import create_app
    from .pipeline import INDEX_DIR, PRESETS, Pipeline
    from .services.agents import AgenticRAG
    from .services.database import open_database
    from .settings import get_settings
    settings = get_settings()
    try:
        hashes = settings.key_hashes()
    except ValueError as e:
        console.print(f"[red]✗[/] {escape(str(e))}")
        sys.exit(2)
    host, port = settings.api_host, args.port or settings.api_port
    p = Pipeline(PRESETS["full"])                        # takes the index: from here on this server is its one reader
    p.warm_up()
    database = open_database(p.home, must_exist=True)       # the database of the version this pipeline reads
    app = create_app(pipeline=p, agent=AgenticRAG(p, database), database=database, settings=settings)
    console.print(f"CV RAG API · http://{host}:{port} · the request shapes: http://{host}:{port}/docs\n"
                  f"[dim]{len(p.chunks)} chunks · {database.count()} documents · LLM: {app.state.holder.llm_name()} · "
                  f"{len(hashes)} key(s) · at most {settings.api_llm_calls_per_day} LLM calls a day[/]")
    if not hashes:
        console.print("[yellow]No API key is configured, so every request will get 401. Make one with: python -m cv_rag apikey[/]")
    if os.getenv("CV_RAG_IN_CONTAINER"):
        console.print("[dim]Inside a container: reachable only through the ports compose publishes (127.0.0.1:8000).[/]")
    elif host not in ("127.0.0.1", "localhost", "::1"):
        console.print(f"[yellow]Listening on {host}: other machines can reach this server. Everyone who has a key can read every CV.[/]")
    console.print(f"[dim]cache: {app.state.holder.cache.state()} · database: {app.state.holder.database.engine.dialect.name} · "
                  f"index version {app.state.holder.pipeline.version}[/]")
    del p, database                                      # the server's holder is now the only one that holds them: when it moves
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")      # to a new version of the index, the old one can go


def cmd_bot(args):
    """The Telegram bot: answers the listed users by asking the HTTP API. Off unless started: what it answers passes
    through Telegram's servers."""
    import logging

    from .api.client import ApiFailed
    from .services.telegram import BotRefused, TelegramFailed, from_settings
    from .settings import get_settings
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("urllib3", "httpx", "httpcore"):      # never a library that logs request URLs: the URL holds the token
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = get_settings()
    try:
        bot, name = from_settings(settings)
    except (BotRefused, ValueError) as e:
        console.print(f"[red]✗[/] {escape(str(e))}")
        sys.exit(2)
    except TelegramFailed as e:
        console.print(f"[red]✗ Telegram did not accept the bot's token, or cannot be reached ({escape(str(e))}).[/]")
        sys.exit(2)
    try:
        bot.asker.health()
        state = "answers"
    except ApiFailed:
        state = "[yellow]does not answer yet: questions get a fixed sentence until it does[/]"
    console.print(f"Telegram bot @{escape(name or '?')} · answering {len(bot.allowed)} user(s), in private chats only · "
                  f"the API at {escape(settings.api_url)} {state}\n"
                  f"[dim]Every question and answer passes through Telegram's servers. Stop with Ctrl+C.[/]")
    try:
        bot.run()
    except KeyboardInterrupt:
        console.print(f"[dim]stopped · {bot.answered} answered, {bot.failed} not answered, {bot.unsent} replies not delivered, "
                      f"{bot.ignored} ignored[/]")


def cmd_serve(args):
    from .app import launch
    launch(port=args.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cv_rag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index"); s.add_argument("--data", default=None); s.set_defaults(fn=cmd_index)
    s = sub.add_parser("ingest"); s.add_argument("--data", default=None)
    s.add_argument("--force", action="store_true", help="build a new version although nothing changed"); s.set_defaults(fn=cmd_ingest)
    s = sub.add_parser("ask"); s.add_argument("question")
    s.add_argument("--history", action="append"); s.add_argument("--config", default="full")
    s.add_argument("--no-answer", action="store_true"); s.add_argument("--json", action="store_true")
    s.add_argument("--agent", action="store_true", help="answer through the agent: it may route, retry or fetch a whole CV")
    s.add_argument("--chat", action="store_true", help="answer through the chat agent (needs CV_RAG_LLM=openai)")
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("eval"); s.add_argument("--config", default="full"); s.add_argument("--answers", action="store_true")
    s.add_argument("--questions", default=None); s.add_argument("--only", default=None, help="comma-separated question ids")
    s.add_argument("--agent", action="store_true", help="the agent next to the pipeline, on the three question files")
    s.add_argument("--via-api", action="store_true", help="ask through the HTTP API (in process): must equal the direct run")
    s.add_argument("--api-url", default=None, help="with --via-api: a running API (e.g. the container), over real HTTP")
    s.add_argument("--cache", action="store_true", help="ask twice through the API's cache: the second pass must be identical and free")
    s.add_argument("--max-llm-calls", type=int, default=40, help="with --cache --answers or --chat: stop calling the LLM after this many calls")
    s.add_argument("--chat", action="store_true", help="the chat agent on eval/conversations.json (CALLS THE LLM)")
    s.add_argument("--regression", action="store_true", help="with --chat: the two question files instead of the conversations")
    s.add_argument("--record", default=None, metavar="FILE", help="with --chat: keep every LLM reply in FILE (it holds CV text)")
    s.add_argument("--replay", default=None, metavar="FILE", help="with --chat: answer from a recording, no LLM call")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("agent-graph"); s.set_defaults(fn=cmd_agent_graph)
    s = sub.add_parser("compare"); s.add_argument("--answers", action="store_true"); s.add_argument("--questions", default=None)
    s.add_argument("--markdown", action="store_true")
    s.add_argument("--save", default=None, metavar="FILE", help="write the quality columns as a baseline")
    s.add_argument("--check", default=None, metavar="FILE", help="exit 1 if any quality column differs from this baseline")
    s.add_argument("--backend", choices=("local", "opensearch"), default=None, help="the search engine (default: CV_RAG_SEARCH, else local)")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=7863); s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("api"); s.add_argument("--port", type=int, default=None, help="default: CV_RAG_API_PORT, else 8000")
    s.set_defaults(fn=cmd_api)
    s = sub.add_parser("apikey"); s.set_defaults(fn=cmd_apikey)
    s = sub.add_parser("outside-db", help="the indexes with rows in the outside database (PostgreSQL); --forget one")
    s.add_argument("--forget", default=None, metavar="INDEX_ID"); s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_outside_db)
    s = sub.add_parser("traces"); s.add_argument("--last", type=int, default=20); s.add_argument("--json", action="store_true")
    s.add_argument("--forget", action="store_true", help="delete from Langfuse every trace with content that this machine sent")
    s.set_defaults(fn=cmd_traces)
    s = sub.add_parser("cv"); s.add_argument("who", help="a candidate's name or id")
    s.add_argument("--version", default=None, help="an older CV: the year it was updated, or its doc id")
    s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_cv)
    s = sub.add_parser("candidates"); s.set_defaults(fn=cmd_candidates)
    s = sub.add_parser("match", help="who fits a job post, by the rules alone (no LLM)"); s.add_argument("job", help="a job id, e.g. JOB-ML-01")
    s.add_argument("--top", type=int, default=0, help="only the first N (default: everyone)")
    s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_match)
    s = sub.add_parser("bot", help="the Telegram bot (a client of the HTTP API); off unless started"); s.set_defaults(fn=cmd_bot)
    s = sub.add_parser("chat", help="a conversation in the terminal with the chat agent (CV_RAG_LLM=openai)"); s.set_defaults(fn=cmd_chat)
    args = ap.parse_args(argv)
    if getattr(args, "data", None) is None and args.cmd in ("index", "ingest"):
        from .pipeline import DATA_DIR
        args.data = DATA_DIR
    if getattr(args, "questions", None) is None and args.cmd in ("eval", "compare"):
        from .evaluate import QUESTIONS
        args.questions = QUESTIONS
    from .documents import DataError
    from .index import IndexInUse
    from .models import LLMUnavailable
    from .services.database import DatabaseMissing
    from .services.opensearch.client import OpenSearchUnavailable
    from .settings import SecretMissing
    try:
        args.fn(args)
    except (IndexInUse, DatabaseMissing, DataError, FileNotFoundError, SecretMissing, OpenSearchUnavailable) as e:        # the index is held by another program, or was never built: one line
        console.print(f"[red]✗[/] {escape(str(e))}")
        sys.exit(2)
    except LLMUnavailable as e:
        console.print(f"[red]✗ The LLM is not available:[/] {escape(str(e))}\n"
                      "[dim]Retrieval still works: add --no-answer to `ask`, or set CV_RAG_LLM=none.[/]")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        from sqlalchemy.exc import SQLAlchemyError
        if not isinstance(e, SQLAlchemyError):
            raise
        # The database's own message, first line only: never the query and never its values (they are CV text).
        reason = str(getattr(e, "orig", None) or type(e).__name__).splitlines()[0][:200]
        console.print(f"[red]✗ The CV database failed:[/] {type(e).__name__}: {escape(reason)}")
        sys.exit(2)


if __name__ == "__main__":
    sys.exit(main())
