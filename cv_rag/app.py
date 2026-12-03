"""The demo: a chat on the left; on the right, what actually happened for the last answer.

Every feature is a checkbox, so the person watching can switch one off, ask the same question
again, and see the retrieved passages change. The "Agent" switch puts the agent on top of the pipeline:
the Steps tab then shows the path it took, and a fetched CV comes with a button to download its file. The "Chat"
switch (on by default with an OpenAI-compatible LLM) hands the question to the chat agent instead (services/chat): the
LLM uses checked tools, remembers its own earlier answers, matches any job you describe, and answers general questions,
marked as not from the CVs. The page keeps the conversation (`turns`) and sends it back with every question.

It runs in one of two ways:
  on its own   it opens the index itself (so no other program can), and every checkbox works;
  API mode     with CV_RAG_API_URL set it is a client of the HTTP API (cv_rag/api). It opens neither the index nor a
               model, the answer appears while it is being written, and the feature checkboxes and the ladder are
               gone: the API accepts no feature flags.
"""
from __future__ import annotations

import atexit
import gc
import json
import os
import pathlib
import re
import shutil
import signal
import sys
import tempfile
from collections import OrderedDict

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")      # no usage reports: this app shows personal data

import gradio as gr  # noqa: E402

from .evaluate import COLUMNS, compare, load_questions  # noqa: E402
from .index import current_version, prune, stale  # noqa: E402
from .models import LLMUnavailable  # noqa: E402
from .pipeline import DATA_DIR, INDEX_DIR, Config, Pipeline, Result  # noqa: E402
from .services.tracing import make_tracer, new_trace_id, traced  # noqa: E402
from .settings import get_settings  # noqa: E402

# The agent passed its gate with a hosted LLM (docs/walkthrough/phase-3.md), and with no LLM it only adds rules. With
# the small local model its routing was not measured, and every question would wait for one more slow call: off there.
AGENT_BY_DEFAULT = os.getenv("CV_RAG_LLM", "hf").lower() != "hf"
TABS = 200                          # open tabs whose conversation id and answers' trace ids are remembered
CHAT_BY_DEFAULT = os.getenv("CV_RAG_LLM", "hf").lower() == "openai" or bool(os.getenv("CV_RAG_API_URL"))

EXAMPLES = ["Which candidates know Kubernetes?", "Who made a website much faster to load?",
            "Who in Haifa has at least 5 years of experience?", "What does Tamar Klein mainly program in?",
            "What did Fadi Khalil build at Cedar Payments?", "Which candidate has a pilot licence?",
            "Show me Lina Haddad's CV", "who knows k8s?",
            "I need a Python developer in Haifa with at least 5 years of experience. Docker is a plus. Who fits?"]


def as_text(content) -> str:
    """A chat message's content may be a string, a dict, or a list of parts (Gradio 6). We need plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    if isinstance(content, (list, tuple)):
        return " ".join(t for t in (as_text(part) for part in content) if t)
    return str(content or "")


def plain(text: str) -> str:
    """Text that Markdown shows as it is written. An answer that is still arriving is shown this way: half a link or
    half a table must not be rendered. The finished answer is rendered as Markdown, as always.
    This is for the eye, not a safety rule: what arrives has already been cleaned by policy.sanitize_answer."""
    lines = (line.lstrip(" \t") for line in text.replace("&", "&amp;").replace("&amp;lt;", "&lt;").split("\n"))   # no entity but the "<" the API escaped; no indented code
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~=$])", r"\\\1", "\n".join(lines))


def private_folder() -> str:
    """A folder that belongs to this run, for every copy of a CV this page makes. Gradio copies a file into its cache
    before it offers it for download, and by default that cache is a shared folder that is never emptied. So the
    cache is moved in here, and the folder is removed when the demo ends: on Ctrl+C, on `kill`, on a closed terminal.
    A run that was killed too hard to clean up is cleaned by the next one (the folder's name holds its process id)."""
    for old in pathlib.Path(tempfile.gettempdir()).glob("cv_rag_demo_*"):
        owner = old.name.split("_")[3] if old.name.count("_") >= 4 else ""
        try:
            if owner.isdigit():
                os.kill(int(owner), 0)                      # signal 0 sends nothing: it only asks whether that process exists
        except ProcessLookupError:
            shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass                                            # it exists and is not ours: leave its folder alone
    folder = tempfile.mkdtemp(prefix=f"cv_rag_demo_{os.getpid()}_")
    os.environ["GRADIO_TEMP_DIR"] = folder                  # read when the page's components are created, below
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    for sig in (signal.SIGTERM, signal.SIGHUP):             # atexit runs on a normal end only: make these two a normal end
        signal.signal(sig, lambda *_: sys.exit(0))
    return folder


def rewrite_note(r) -> str:
    """One line under the chat saying what was actually searched when the question was changed or scoped.
    Empty when the question was used as written, so the line only appears when there is something to show."""
    if r.query != r.question:
        return f"🔁 **Follow-up rewritten ({r.how}):** “{r.question}” → **“{r.query}”**"
    if r.scope:
        return f"🧠 **Follow-up resolved by memory:** “{r.question}” searched within the previous results ({', '.join(r.scope)})"
    return ""


def remembered(turns, message: str, r: Result | None) -> list:
    """The conversation the chat agent gets next time: one turn per ANSWERED question (the answer shown, and the ids of
    the passages behind it). A question that got no answer (an error, the LLM down) is not a turn."""
    if r is None or r.answer is None:
        return turns or []
    return (turns or []) + [{"question": message, "answer": r.answer, "cited": [h["id"] for h in r.hits if h.get("id")]}]


def view(r: Result, chat, previous, message, down: str = "", download=None) -> tuple:
    """Everything the page shows for one result, in the order of the outputs: the chat, the memory for the next
    question, the emptied question box, the note under the chat, the five panels on the right, the download button."""
    previous = list(dict.fromkeys(h["doc_id"] for h in r.hits)) or previous   # what "the above" will mean next time:
    #                                   each CV once, so a shortlist of five whole CVs (30 passages) stays five people
    answer = down or (r.answer if r.answer is not None else "(answers off: see the Retrieved tab)")
    chat = chat + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
    searched = (f"**Searched for:** {r.query}  \n*query: {r.how} · route: {r.route} · filters: {r.filters}"
                + (f" · best relevance: {r.relevance}" if r.relevance is not None else "") + "*")
    rows = ["| # | candidate | source › section | score | found by | passage |", "|---|---|---|---|---|---|"]
    rows += [f"| {h['rank']} | {h['meta'].get('name') or '—'} | {h['source']} › {h['section']} | "
             f"{'—' if h['score'] is None else format(h['score'], '.3f')} | {h['via']} | "
             f"{h['text'][:160].replace('|', '/').replace(chr(10), ' ')}… |" for h in r.hits]
    empty = ("*(not searched: the question selects people by a protected attribute)*" if r.refusal_reason == "policy"
             else "*(refused: nothing relevant enough)*" if r.refused else "*(nothing retrieved)*")
    hits_md = "\n".join(rows) if r.hits else empty
    if r.steps:
        steps_md = "\n".join(f"{n}. {line}" for n, line in enumerate(r.steps, 1)) + (
            f"\n\n*{'tool calls' if r.how == 'chat' else 'searches'}: {r.attempts} · LLM calls: {r.llm_calls} · "
            f"fallbacks: {', '.join(r.fallbacks) or 'none'}*")
    else:
        steps_md = "*(the agent is off: the pipeline ran its fixed steps)*"
    return (chat, previous, "", rewrite_note(r), searched, hits_md, r.prompt or "(no prompt: nothing was sent to an LLM)",
            json.dumps(r.timings), steps_md, download or gr.update(visible=False))


def remote_file(remote, downloads, r: Result):
    """In API mode the file is on the server: fetch it through the API when exactly one CV was shown."""
    from .api.client import ApiFailed
    shown = {(h["meta"].get("candidate_id"), h["doc_id"]) for h in r.hits} if r.route == "cv" else set()
    if len(shown) != 1:
        return None
    candidate_id, doc_id = shown.pop()
    try:
        return gr.update(value=str(remote.cv_file(candidate_id, doc_id, downloads)), visible=True) if candidate_id else None
    except (ApiFailed, OSError):
        return None


def respond_remote(remote, downloads, message, chat, previous, generate, agent, talk, turns, conversation=None, answered=None):
    """The page in API mode: the same outputs as on its own, from the API's answers. The pipeline's answer is shown
    while it is written; the agent's when it is finished (it may search twice before it writes).
    Whatever the API refuses is said in the chat, and the chat goes on: the client trims the history it sends.
    `conversation`: this conversation's id, for the trace. `answered(trace id)`: called with the id the API gave the
    answer, so that a thumb on it can name it."""
    from .api.client import ApiFailed
    if not (message or "").strip():                     # Enter in an empty box: nothing was asked
        yield (gr.update(),) * 11
        return
    history = [as_text(m["content"]) for m in chat if m["role"] == "user"]
    previous, asked = previous or [], chat + [{"role": "user", "content": message}]
    unchanged = (gr.update(),) * 7                      # the note, the five panels and the button: as they are, for now

    def so_far(text):
        return (asked + [{"role": "assistant", "content": text}], previous, "", *unchanged, turns)
    try:
        yield so_far("…")
        seen = {}
        if talk:
            r = Result(**remote.chat(message, turns or [], conversation, seen))
        elif agent:
            r = Result(**remote.ask_agentic(message, history, previous, generate, seen))
        else:
            r = None
            for name, data in remote.stream(message, history, previous, generate, seen):
                if name == "text":
                    yield so_far(plain(data["answer"]))
                elif name == "done":
                    r = Result(**data)
                elif name == "error":
                    raise ApiFailed(data.get("message") or "The API could not finish the answer.")
            if r is None:
                raise ApiFailed("The API ended the answer early.")
    except ApiFailed as e:
        yield so_far(str(e))
        return
    if answered and seen.get("trace_id"):
        answered(seen["trace_id"])
    yield (*view(r, chat, previous, message, download=remote_file(remote, downloads, r)), remembered(turns, message, r))


def launch(port: int = 7863):
    settings = get_settings()
    downloads = private_folder()                        # every copy of a CV this page makes lives here, and goes with it
    tracer = make_tracer(settings)                      # on its own the page writes the trace line; in API mode the API does
    remote = None
    if settings.api_url:                                # API mode: a client. Nothing below opens the index.
        from .api.client import ApiClient
        remote = ApiClient(settings.api_url, settings.demo_api_key.get_secret_value() if settings.demo_api_key else "")

    # What the page remembers about each open tab (Gradio's session), for the traces: the id of its conversation, and
    # which trace belongs to which answer in the chat, so that a thumb can name it. Ids only, and only the last tabs.
    talks: OrderedDict = OrderedDict()                  # tab → {"conversation": id, "answers": {place in the chat: trace id}}

    def talk_of(request) -> dict:
        tab = getattr(request, "session_hash", None) or "one"
        talks.setdefault(tab, {"conversation": new_trace_id(), "answers": {}})
        talks.move_to_end(tab)
        while len(talks) > TABS:
            talks.popitem(last=False)
        return talks[tab]

    def forget_talk(request) -> None:                   # "New chat": the next question starts a new conversation
        talks.pop(getattr(request, "session_hash", None) or "one", None)

    def mark(data: gr.LikeData, request: gr.Request):
        """A thumb on an answer: a mark on its trace (a score in Langfuse, a line in traces/feedback.jsonl)."""
        place = data.index if isinstance(data.index, int) else (data.index or [None])[0]
        trace_id = talk_of(request)["answers"].get(place)
        if not trace_id or not isinstance(data.liked, bool):
            return
        if not remote and not tracer.may_mark(trace_id):    # a few marks per answer, as the API allows: not a place to store data
            return
        try:
            done = remote.feedback(trace_id, 1 if data.liked else -1) if remote else tracer.feedback(trace_id, None, 1 if data.liked else -1)
        except Exception:  # noqa: BLE001  (the API said no, or is away: a thumb must never break the page)
            done = False
        if done:
            gr.Info("Noted.", duration=2)

    cache: dict = {}

    def pipeline_for(hybrid, rerank, filters, graph, refuse, rewrite) -> Pipeline:
        key = (hybrid, rerank, filters, graph, refuse, rewrite)
        if key not in cache:
            shared = next(iter(cache.values()), None)
            cache[key] = Pipeline(Config(name="app", hybrid=hybrid, rerank=rerank, filters=filters, graph=graph, refuse=refuse, rewrite=rewrite),
                                  embedder=shared.embedder if shared else None, reranker=shared._reranker if shared else None,
                                  llm=shared._llm if shared else None)
        return cache[key]

    agents: dict = {}
    chats: dict = {}
    database = None

    def agent_for(*flags):
        """The agent on top of the pipeline with these flags. Built on first use: LangGraph takes a few seconds to import."""
        nonlocal database
        if flags not in agents:
            from .services.agents import AgenticRAG
            from .services.database import open_database
            database = database or open_database(pipeline_for(*flags).home, must_exist=True)
            agents[flags] = AgenticRAG(pipeline_for(*flags), database)
        return agents[flags]

    def chat_for(*flags):
        """The chat agent over the pipeline with these flags, built on first use."""
        nonlocal database
        if flags not in chats:
            from .services.chat import ChatAgent
            from .services.database import open_database
            database = database or open_database(pipeline_for(*flags).home, must_exist=True)
            chats[flags] = ChatAgent(pipeline_for(*flags), database)
        return chats[flags]

    def newest_index():
        """`ingest` may have published a new version of the index since the last question: let go of the old one.
        The models stay loaded, so the next question only pays for opening the new index."""
        nonlocal database
        loaded = next(iter(cache.values()), None)
        if loaded is not None and current_version(INDEX_DIR) not in (None, loaded.version):
            cache.clear()
            agents.clear()
            chats.clear()
            if database is not None:
                database.close()
            database = None
            del loaded
            gc.collect()                                    # let go of the old version now …
        if stale(INDEX_DIR):
            prune(INDEX_DIR)                                # … so that the text of a removed CV is gone from the disk

    def respond(message, chat, previous, generate, agent, talk, turns, hybrid, rerank, filters, graph, refuse, rewrite,
                request: gr.Request = None):
        """The page on its own. The chat agent may take a few steps: "…" is shown at once, then the answer.
        `request` is Gradio's (it is handed to a parameter of that type that comes before any *args): which tab asks."""
        flags = (hybrid, rerank, filters, graph, refuse, rewrite)
        if talk and (message or "").strip():
            yield (chat + [{"role": "user", "content": message}, {"role": "assistant", "content": "…"}], previous, "",
                   *(gr.update(),) * 7, turns)
        try:
            yield answer_once(message, chat, previous, generate, agent, talk, turns, *flags, request=request)
        except Exception as e:  # noqa: BLE001  (the "…" must not stay, and the question must not be lost: say what failed)
            said = chat + [{"role": "user", "content": message},
                           {"role": "assistant", "content": f"Something went wrong ({type(e).__name__}): the question was "
                                                            "not answered. Please try again."}]
            yield (said, previous, message, *(gr.update(),) * 7, turns)

    def answer_once(message, chat, previous, generate, agent, talk, turns, hybrid, rerank, filters, graph, refuse, rewrite,
                    request=None):
        """One question, answered and traced. Each answer runs under a timeline of its own, made active inside
        traced(), a plain call: never around this page's `yield`s, which Gradio runs in other contexts (timeline.py)."""
        if not (message or "").strip():                     # Enter in an empty box: nothing was asked
            return (gr.update(),) * 11
        newest_index()
        history = [as_text(m["content"]) for m in chat if m["role"] == "user"]
        flags = (hybrid, rerank, filters, graph, refuse, rewrite)
        mine, trace_id = talk_of(request), new_trace_id()
        about = dict(source="demo", fingerprint=pipeline_for(*flags).fingerprint, index_version=pipeline_for(*flags).version)
        if talk:                                            # the chat agent: it needs its LLM, there is no answer without it
            try:
                r = traced(tracer, lambda: chat_for(*flags).ask(message, turns or []), session=mine["conversation"],
                           trace_id=trace_id, path="chat", **about)
            except LLMUnavailable as e:                     # its trace is written: a question that failed leaves one too
                said = chat + [{"role": "user", "content": message},
                               {"role": "assistant", "content": f"The chat needs its LLM, and it is not available ({e}). "
                                                                "Switch Chat off to ask the pipeline or the agent."}]
                return (said, previous, "", *(gr.update(),) * 7, turns)
            mine["answers"][len(chat) + 1] = trace_id        # the place of this answer in the chat: what a thumb names
            files = {h["meta"]["file_path"] for h in r.hits if h["meta"].get("file_path")} if r.route == "cv" else set()
            download = gr.update(value=str(DATA_DIR / files.pop()), visible=True) if len(files) == 1 else None
            return (*view(r, chat, previous, message, "", download), remembered(turns, message, r))
        p, down, path = (agent_for(*flags) if agent else pipeline_for(*flags)), "", "agent" if agent else "ask"
        try:
            r = traced(tracer, lambda: p.ask(message, history, generate=generate, previous=previous or []),
                       session=mine["conversation"], trace_id=trace_id, path=path, **about)
        except LLMUnavailable as e:        # say so plainly, and still show what was found: a second answer, a second trace
            trace_id = new_trace_id()
            r = traced(tracer, lambda: p.ask(message, history, generate=False, previous=previous or []),
                       session=mine["conversation"], trace_id=trace_id, path=path, **about)
            down = f"The LLM is not available ({e}). The passages that were found are in the Retrieved tab."
        mine["answers"][len(chat) + 1] = trace_id
        files = {h["meta"]["file_path"] for h in r.hits if h["meta"].get("file_path")} if r.route == "cv" else set()
        download = None
        if len(files) == 1:                                 # one fetched document: offer its file (its title line carries the path)
            download = gr.update(value=str(DATA_DIR / files.pop()), visible=True)
        return (*view(r, chat, previous, message, down, download), remembered(turns, message, None if down else r))

    def respond_api(message, chat, previous, generate, agent, talk, turns, request: gr.Request = None):
        mine = talk_of(request)
        yield from respond_remote(remote, downloads, message, chat, previous, generate, agent, talk, turns,
                                  conversation=mine["conversation"],
                                  answered=lambda trace_id: mine["answers"].__setitem__(len(chat) + 1, trace_id))

    def run_eval():
        results = compare(questions=load_questions())
        head = "| config | " + " | ".join(COLUMNS) + " |\n|---|" + "---|" * len(COLUMNS)
        body = "\n".join(f"| {x['config']} | " + " | ".join(str(x["metrics"][c]) for c in COLUMNS) + " |" for x in results)
        return f"{head}\n{body}\n\n*Each row adds one feature to the previous one. Retrieval only (no answers generated).*"

    if not remote:
        pipeline_for(True, True, True, True, True, True)     # open the index now: if another program holds it, fail here, clearly

    with gr.Blocks(title="CV RAG") as demo:
        gr.Markdown("## CV RAG · ask questions about 20 (invented) candidates\n"
                    + (f"**API mode.** The answers come from the API at `{remote.url}`. This page has not opened the index."
                       if remote else "Switch a feature off, ask the same question again, and watch the retrieved passages change."))
        with gr.Row():
            with gr.Column(scale=5):
                chat = gr.Chatbot(label="Chat", height=420)
                previous = gr.State([])                              # doc_ids behind the last answer: conversation memory
                turns = gr.State([])                                 # the whole conversation, for the chat agent
                rewritten = gr.Markdown()                            # the rewritten follow-up (or the memory scope), when there is one
                msg = gr.Textbox(label="Question", placeholder="Which candidates know Kafka?", submit_btn=True)
                gr.Examples(EXAMPLES, inputs=msg)
                download = gr.DownloadButton("Download this CV's file", visible=False)
                with gr.Row():
                    generate = gr.Checkbox(True, label="Generate answer (slow on CPU)")
                    talk = gr.Checkbox(CHAT_BY_DEFAULT, label="Chat (the LLM uses tools · any job · general answers marked)")
                    agent = gr.Checkbox(AGENT_BY_DEFAULT, label="Agent (routes · retries once · fetches whole CVs)")
                    clear = gr.Button("New chat")
                if not remote:                                       # the API takes no feature flags: these exist only on its own
                    gr.Markdown("**Features** (switch one off and ask again)")
                    with gr.Row():
                        hybrid = gr.Checkbox(True, label="Hybrid search (BM25 + vector)")
                        rerank = gr.Checkbox(True, label="Rerank (cross-encoder)")
                        filters = gr.Checkbox(True, label="Filters (version · city · years)")
                    with gr.Row():
                        graph = gr.Checkbox(True, label="Graph for list questions")
                        refuse = gr.Checkbox(True, label="Refuse when nothing fits")
                        rewrite = gr.Checkbox(True, label="Rewrite follow-ups")
            with gr.Column(scale=6):
                with gr.Tabs():
                    with gr.Tab("Retrieved"):
                        searched = gr.Markdown()
                        hits = gr.Markdown()
                    with gr.Tab("Steps"):
                        steps = gr.Markdown("*(ask a question with the agent on to see the path it takes)*")
                    with gr.Tab("Prompt sent"):
                        prompt = gr.Textbox(lines=22, show_label=False)
                    with gr.Tab("Timings (ms)"):
                        timings = gr.Textbox(show_label=False)
                    if not remote:                                   # the ladder needs the index, which this page has not opened
                        with gr.Tab("Evaluation"):
                            gr.Markdown("Runs `eval/questions.json` through every preset of the ablation ladder (about 1 minute).")
                            eval_btn = gr.Button("Run the ablation", variant="primary")
                            eval_out = gr.Markdown()
        outputs = [chat, previous, msg, rewritten, searched, hits, prompt, timings, steps, download, turns]
        if remote:
            msg.submit(respond_api, [msg, chat, previous, generate, agent, talk, turns], outputs)
        else:
            msg.submit(respond, [msg, chat, previous, generate, agent, talk, turns, hybrid, rerank, filters, graph, refuse,
                                 rewrite], outputs)
            eval_btn.click(run_eval, None, eval_out)
        def new_chat(request: gr.Request = None):
            forget_talk(request)
            return [], [], "", "", "", "", "", "", gr.update(visible=False), []

        clear.click(new_chat, None, [chat, previous, rewritten, searched, hits, prompt, timings, steps, download, turns])
        if tracer.on or remote:                              # a thumb needs a trace to name: none while tracing is off
            chat.like(mark, None, None)
    demo.launch(server_name="127.0.0.1", server_port=port, show_error=True, allowed_paths=[downloads, str(DATA_DIR)])


if __name__ == "__main__":
    launch()
