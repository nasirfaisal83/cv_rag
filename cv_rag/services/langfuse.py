"""Traces to Langfuse, on this machine: every question as a timeline, with what each LLM call cost.

Langfuse (compose.yml, profile trace; `make up-trace`) draws what tracing.record() and the question's timeline
(timeline.py) hold: the steps, the tool calls and the LLM calls in the order they ran, nested, each with its time;
the model and the tokens of every LLM call, from which Langfuse works out dollars; the turns of one conversation as
one session; a mark on an answer as a score.

It is sent as OpenTelemetry JSON over plain HTTP, built here by hand: Langfuse v4 takes traces no other way, and
no SDK or LangChain callback is used, because those record on their own (whole prompts, by default). The rules:

  ONE FUNCTION builds everything that is sent: payload(), from the line the JSONL file gets (tracing.record) and the
    events of the timeline. By default (ids) neither holds text that a person wrote: the line by its fixed list of
    fields, the events because a timeline that was not made for full content never kept any text.
  FULL CONTENT ONLY TO THIS MACHINE. With CV_RAG_TRACE_CONTENT=full the prompts, the tools' results and the answers
    are sent too, CV passages among them. The tracer then refuses to start unless Langfuse's address is this
    machine (or, inside the API's container, the Langfuse container beside it).
  NEVER IN THE WAY OF A QUESTION. A trace is put on a short queue and sent from a thread of its own: 3 s at most,
    no second try, and after a failure nothing is sent for 30 s (the Redis rule). What could not be sent is counted
    and logged once per outage, by the name of the error only.
  THE KEY is read from a file, kept in one private field, and is in no error and no log line: errors are raised
    outside the `except` block (so they carry no request), and name the call and the HTTP status only. No proxy and
    no redirect is followed: the request, with its key and perhaps CV text, goes to the address given and no further.
  DELETED WITH ITS INDEX VERSION. Langfuse keeps what it gets for ever (its own "delete after N days" is in the
    paid edition). A trace with content is therefore written down by id, in traces/langfuse/<index folder>-v<n>.ids,
    BEFORE it is sent; when version n of the index is pruned, index.forget_rows asks Langfuse to delete every trace
    in that file (forget_versions). The CV of a removed candidate does not live on in a trace. A file is taken away
    (renamed) before it is read, so an id written while it is being deleted goes to a new file; and its traces are
    asked to be deleted a SECOND time at a later pass, because a trace can still be on its way when the first
    request is made (in this program's queue, or inside Langfuse). Langfuse itself only hides deleted rows and
    keeps the raw upload; the two loops in docker/langfuse-sweep-*.sh make the delete real.
"""
from __future__ import annotations

import atexit
import base64
import hashlib
import ipaddress
import json
import logging
import os
import pathlib
import queue
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from ..timeline import Event, Timeline
from .tracing import TRACE_DIR, Remembering, record

log = logging.getLogger("cv_rag.langfuse")
THIS_MACHINE = {"127.0.0.1", "::1", "localhost"}
BESIDE = "langfuse-web"             # the name of the Langfuse container, as the API's container sees it
TIMEOUT = 3.0                       # seconds for one request
PAUSE = 30.0                        # seconds without a request after one failed
QUEUE = 100                         # traces waiting to be sent, at most
CUT = 200_000                       # characters of one text field (full content), at most
BATCH = 500                         # trace ids in one delete request
AGAIN = 120.0                       # seconds before a file's traces are asked to be deleted a second time, and the file goes
PRUNE_SECONDS = 3.0                 # what deleting may cost whoever prunes (it can be a request): the rest waits for the next pass
LEDGER = re.compile(r"(?P<index>[0-9a-f]{16})-v(?P<version>\d+)(?:\.\d+)?\.(?P<state>ids|deleting|asked)")
OTEL = "/api/public/otel/v1/traces"
SCORES = "/api/public/scores"
TRACES = "/api/public/traces"
V4 = {"x-langfuse-ingestion-version": "4"}      # without it Langfuse holds a trace back for up to ten minutes
HEX32 = re.compile(r"[0-9a-f]{32}")
SESSION = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
SOURCES = {"api", "cli", "demo", "eval"}        # where a question came from: Langfuse's "environment"
KINDS = {"step": "span", "tool": "tool", "llm": "generation"}
NOT_ABOUT = {"trace_id", "time", "question", "query", "answer", "steps_full", "hits", "timings", "filters", "tokens"}


class LangfuseFailed(RuntimeError):
    """A request to Langfuse failed. The message names the call and the HTTP status or the kind of error: never the
    address's secret part, the key, or anything that was sent."""


class LangfuseRefused(ValueError):
    """Langfuse tracing was asked for in a way that is not allowed (full content to another machine, a bad address)."""


# ---------------------------------------------------------------- what is sent
def cut(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= CUT else text[:CUT] + " … (cut)"


def attribute(key: str, value) -> dict:
    if isinstance(value, bool):
        kind = {"boolValue": value}
    elif isinstance(value, int):
        kind = {"intValue": str(value)}
    elif isinstance(value, float):
        kind = {"doubleValue": value}
    elif isinstance(value, (list, tuple)):
        kind = {"arrayValue": {"values": [{"stringValue": str(v)} for v in value]}}
    elif isinstance(value, dict):
        kind = {"stringValue": json.dumps(value, ensure_ascii=False, default=str)}
    else:
        kind = {"stringValue": str(value)}
    return {"key": key, "value": kind}


def span_id(trace_id: str, n: int) -> str:
    """The id of the n-th span of a trace (0 is the question itself). Always the same for the same trace and place:
    a trace that is sent twice does not become two."""
    return hashlib.sha256(f"{trace_id}:{n}".encode()).hexdigest()[:16]


def parents(events: list[Event]) -> list[int | None]:
    """For each event (in the order they started), the position of the event it ran inside, or None: the question
    itself. One question runs one thing at a time, so an event lies inside another exactly when its time does."""
    inside, open_ones = [], []
    for n, event in enumerate(events):
        while open_ones and not (events[open_ones[-1]].start <= event.start and event.end <= events[open_ones[-1]].end):
            open_ones.pop()
        inside.append(open_ones[-1] if open_ones else None)
        open_ones.append(n)
    return inside


def about(line: dict) -> dict:
    """The fields of a trace line as flat facts about the question: everything but its id, its time and its text."""
    facts = {name: value for name, value in line.items() if name not in NOT_ABOUT and value is not None}
    for group in ("timings", "filters", "tokens"):
        for name, value in (line.get(group) or {}).items():
            if value is not None:
                facts[f"{group}.{name}"] = value
    if line.get("hits"):
        facts["hits"] = [f"{h.get('rank')}. {h.get('doc_id')} › {h.get('section')}"
                         + (f" ({h['score']:.3f})" if isinstance(h.get("score"), (int, float)) else "") for h in line["hits"]]
    return facts


def usage_details(facts: dict) -> dict | None:
    """Token counts as Langfuse prices them: separate buckets, so the tokens the server read from its cache (cheaper)
    are not also counted as input."""
    if "tokens_in" not in facts:
        return None
    cached = facts.get("tokens_cached", 0)
    usage = {"input": facts["tokens_in"] - cached, "output": facts.get("tokens_out", 0)}
    if cached:
        usage["input_cached_tokens"] = cached
    return usage


def payload(line: dict, events: list[Event], began: int, ended: int, session: str | None = None) -> dict:
    """Everything Langfuse gets for one question, as an OpenTelemetry trace: the question as the outermost span, built
    from `line` (what tracing.record made), and one span inside it for each event of the timeline.
    `began`, `ended`: the question's wall-clock time in nanoseconds; an event's times count from `began`.
    Text is sent only where it exists: `question`/`answer` in a line of full content, `text` on an event of a
    timeline made for full content."""
    trace_id = line["trace_id"] if HEX32.fullmatch(str(line.get("trace_id") or "")) else hashlib.sha256(
        str(line.get("trace_id")).encode()).hexdigest()[:32]
    path, status, source = str(line.get("path") or "question"), str(line.get("status") or "ok"), str(line.get("source") or "")
    shared = {"langfuse.trace.name": path, "langfuse.environment": source if source in SOURCES else "other",
              "langfuse.user.id": f"key:{line['key']}" if line.get("key") else (source or "unknown"),
              "langfuse.trace.tags": [tag for tag in (path, line.get("route"), status if status != "ok" else None,
                                                      "refused" if line.get("refused") else None,
                                                      "cache hit" if line.get("cache") == "hit" else None) if tag]}
    if session and SESSION.fullmatch(session):
        shared["langfuse.session.id"] = session
    for name in ("route", "status", "cache", "index_version"):
        if line.get(name) is not None:
            shared[f"langfuse.trace.metadata.{name}"] = line[name]

    root = {**shared, "langfuse.observation.type": "span",
            **{f"langfuse.observation.metadata.{name}": value for name, value in about(line).items()}}
    if status != "ok":
        root.update({"langfuse.observation.level": "ERROR", "langfuse.observation.status_message": status})
    if line.get("question") is not None:                    # a line of full content
        asked = {"question": line["question"]}
        if line.get("query") and line["query"] != line["question"]:
            asked["searched as"] = line["query"]
        root["langfuse.observation.input"] = cut(asked)
        root["langfuse.observation.output"] = cut(line.get("answer") or "")
    spans = [_span(trace_id, 0, None, path, began, max(ended, began), root)]

    inside = parents(events)
    for n, event in enumerate(events):
        facts = {**shared, "langfuse.observation.type": KINDS.get(event.kind, "span")}
        if event.kind == "llm":
            facts["langfuse.observation.model.name"] = str(event.facts.get("model") or "")
            usage = usage_details(event.facts)
            if usage:
                facts["langfuse.observation.usage_details"] = json.dumps(usage)
            how = event.facts.get("status")
            if how in ("unavailable", "unreadable"):
                facts.update({"langfuse.observation.level": "ERROR", "langfuse.observation.status_message": str(how)})
            elif how == "closed":
                facts.update({"langfuse.observation.level": "WARNING", "langfuse.observation.status_message": "closed"})
        for name, value in event.facts.items():
            if name != "model" and value is not None:
                facts[f"langfuse.observation.metadata.{name}"] = value
        if event.text:
            if event.text.get("input") is not None:
                facts["langfuse.observation.input"] = cut(event.text["input"])
            if event.text.get("output") is not None:
                facts["langfuse.observation.output"] = cut(event.text["output"])
        name = f"llm.{event.name}" if event.kind == "llm" else event.name
        parent = span_id(trace_id, 0 if inside[n] is None else inside[n] + 1)
        spans.append(_span(trace_id, n + 1, parent, name, began + event.start, began + max(event.end, event.start), facts))
    return {"resourceSpans": [{"resource": {"attributes": [attribute("service.name", "cv_rag")]},
                               "scopeSpans": [{"scope": {"name": "cv_rag"}, "spans": spans}]}]}


def _span(trace_id: str, n: int, parent: str | None, name: str, start: int, end: int, facts: dict) -> dict:
    span = {"traceId": trace_id, "spanId": span_id(trace_id, n), "name": name, "kind": 1,
            "startTimeUnixNano": str(start), "endTimeUnixNano": str(end),
            "attributes": [attribute(key, value) for key, value in facts.items()], "status": {}}
    if parent:
        span["parentSpanId"] = parent
    return span


# ---------------------------------------------------------------- how it is sent
class _Straight(urllib.request.HTTPRedirectHandler):
    """No redirect is followed: a request carries the key, and perhaps CV text, to the address given and no further."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def beside(host: str | None) -> bool:
    """Whether the host is the Langfuse container next to the API's container (and this is that container)."""
    return host == BESIDE and os.environ.get("CV_RAG_IN_CONTAINER") == "1"


def checked_address(url: str, content: str) -> str:
    try:
        parts = urllib.parse.urlsplit(url.strip())
        host = parts.hostname
    except ValueError:                              # "http://[::1": not an address at all
        parts = host = None
    if parts is None or parts.scheme not in ("http", "https") or not host or parts.username or parts.password:
        raise LangfuseRefused("CV_RAG_LANGFUSE_URL must be an http(s) address with no name or password in it.")
    here = host in THIS_MACHINE or beside(host)
    if content == "full" and not here:
        raise LangfuseRefused("CV_RAG_TRACE_CONTENT=full sends prompts, answers and CV passages: Langfuse must then be on "
                              "this machine (CV_RAG_LANGFUSE_URL=http://127.0.0.1:3000). Use ids, or a local Langfuse.")
    if parts.scheme == "http" and not here:         # every request carries the key: to another machine only encrypted
        raise LangfuseRefused("CV_RAG_LANGFUSE_URL: a Langfuse on another machine must be reached with https "
                              "(each request carries its key).")
    return url.strip().rstrip("/")


class LangfuseAPI:
    """Langfuse's HTTP API, the three calls used here. `opener` stands in for the network in tests."""

    def __init__(self, url: str, public_key: str, secret_key: str, opener=None, timeout: float = TIMEOUT,
                 resolve=socket.gethostbyname):
        self.url, self.timeout, self.resolve = url, timeout, resolve
        self.__auth = "Basic " + base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        # no proxy from the environment either: a trace of full content must not pass through one
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), _Straight()).open
        # Inside the API's container Langfuse is a NAME (langfuse-web). While that container is down, the name is asked
        # of the resolvers outside, and whatever answered would get the key and the prompts. So before each request
        # the name must lead to a private address, as a container beside this one has.
        self.name_to_check = urllib.parse.urlsplit(url).hostname if beside(urllib.parse.urlsplit(url).hostname) else None

    def _beside_is_private(self) -> bool:
        try:
            return ipaddress.ip_address(self.resolve(self.name_to_check)).is_private
        except (OSError, ValueError):
            return False

    def call(self, method: str, path: str, body=None, headers: dict | None = None):
        if self.name_to_check and not self._beside_is_private():
            raise LangfuseFailed(f"Langfuse {method} {path.split('?')[0]}: {BESIDE} is not a container beside this one")
        data = json.dumps(body, ensure_ascii=False, default=str).encode() if body is not None else None
        request = urllib.request.Request(self.url + path, data=data, method=method,
                                         headers={"Authorization": self.__auth, "Content-Type": "application/json", **(headers or {})})
        failed, raw = None, b""
        try:
            with self.opener(request, timeout=self.timeout) as reply:
                raw = reply.read()
        except urllib.error.HTTPError as e:
            failed = f"HTTP {e.code}"
        except Exception as e:  # noqa: BLE001  (URLError, a timeout, a refused connection, a reply cut short)
            failed = type(e).__name__
        if failed:                                  # raised out here: no __context__ holding the request and its key
            raise LangfuseFailed(f"Langfuse {method} {path.split('?')[0]}: {failed}")
        try:
            return json.loads(raw) if raw.strip() else {}
        except ValueError:
            return {}

    def send(self, body: dict) -> None:
        self.call("POST", OTEL, body, V4)

    def score(self, trace_id: str, name: str, value, kind: str = "NUMERIC", comment: str | None = None) -> None:
        body = {"id": hashlib.sha256(f"{trace_id}:{name}:{time.time_ns()}".encode()).hexdigest()[:32], "traceId": trace_id,
                "name": name, "value": value, "dataType": kind}
        if comment:
            body["comment"] = comment
        self.call("POST", SCORES, body)

    def delete(self, trace_ids: list[str]) -> None:
        for at in range(0, len(trace_ids), BATCH):
            self.call("DELETE", TRACES, {"traceIds": trace_ids[at:at + BATCH]})


class Sender:
    """A short queue and one thread that empties it. put() never waits and never raises."""

    def __init__(self, size: int = QUEUE, pause: float = PAUSE, clock=time.monotonic, sleep=time.sleep):
        self.jobs: queue.Queue = queue.Queue(maxsize=size)
        self.pause, self.clock, self.sleep = pause, clock, sleep
        self.sent = self.failed = self.dropped = 0
        self.down_until = 0.0
        self.outage = False                         # from a failure until the next request that works: logged once
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.idle = threading.Event()
        self.idle.set()

    def put(self, job) -> bool:
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name="cv_rag-langfuse", daemon=True)
                self.thread.start()
            try:
                self.jobs.put_nowait(job)
            except queue.Full:                      # Langfuse has been down for a while: the newest trace is the one lost
                self.dropped += 1
                if self.dropped == 1:
                    log.warning("traces are not reaching Langfuse: the queue is full, new ones are dropped")
                return False
            self.idle.clear()
            return True

    def _run(self) -> None:
        while True:
            job = self.jobs.get()
            wait = self.down_until - self.clock()
            if wait > 0:
                self.sleep(wait)
            try:
                job()
                self.sent += 1
                self.outage = False
            except Exception as e:  # noqa: BLE001  (whatever went wrong: the question was answered long ago)
                first, self.outage = not self.outage, True
                self.failed += 1
                self.down_until = self.clock() + self.pause
                if first:                           # once per outage, by the kind of error only
                    log.warning("a trace could not be sent to Langfuse (%s): nothing is sent for %s s; questions are "
                                "still answered", str(e) if isinstance(e, LangfuseFailed) else type(e).__name__, self.pause)
            finally:
                self.jobs.task_done()
                with self.lock:
                    if self.jobs.empty():
                        self.idle.set()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until everything queued was tried, for `timeout` seconds at most. Whether it all was."""
        return self.idle.wait(timeout)


# ---------------------------------------------------------------- the tracer
class LangfuseTracer(Remembering):
    """The same four things as JsonlTracer (trace, owner, may_mark, feedback), to Langfuse."""
    on = True

    def __init__(self, api: LangfuseAPI, content: str = "ids", folder=TRACE_DIR, index_dir="", sender: Sender | None = None):
        super().__init__()
        self.api, self.content, self.index_dir = api, content, index_dir     # index_dir: the index the questions are answered from
        self.ledgers = pathlib.Path(folder).expanduser() / "langfuse"
        self.sender = sender or Sender()
        self.failed = self.forgotten = 0
        self.asked_again = time.monotonic()         # when the second requests were last looked after
        atexit.register(self.flush)

    def timeline(self) -> Timeline:
        return Timeline(full=self.content == "full")

    def trace(self, result, timeline: Timeline | None = None, session: str | None = None, **about_it) -> None:
        try:
            line = record(result, content=self.content, timeline=timeline, **about_it)
            if timeline is not None:
                events, began = timeline.seal(), timeline.began
                ended = began + timeline.now()
            else:
                ended = time.time_ns()
                events, began = [], ended - int((line.get("timings") or {}).get("total_ms", 0) * 1_000_000)
            body = payload(line, events, began, ended, session)
            self.remember(line["trace_id"], about_it.get("key"))
            if self.content != "full":
                self.sender.put(lambda: self.api.send(body))
                return
            trace_id = body["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
            written = self.note(trace_id, line.get("index_version"))     # BEFORE it is sent: a trace that arrived can always be deleted
            self.sender.put(lambda: self.send_noted(body, trace_id, written))
            if time.monotonic() - self.asked_again >= AGAIN:             # now and then, from the sender's thread: the second
                self.asked_again = time.monotonic()                      # request for what was deleted a while ago
                self.sender.put(self.ask_again)
        except Exception as e:  # noqa: BLE001  (a trace must never fail the question itself)
            self.failed += 1
            if self.failed == 1:
                log.warning("a trace could not be made for Langfuse (%s); questions are still answered", type(e).__name__)

    def note(self, trace_id: str, version) -> pathlib.Path:
        """Add the id of a trace with content to the file of its index version (owner-only, ids only). The file."""
        path = self.ledgers / ledger_name(self.index_dir, version)
        self.ledgers.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.ledgers, 0o700)
        handle = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.fchmod(handle, 0o600)
        with os.fdopen(handle, "a", encoding="ascii") as file:
            file.write(trace_id + "\n")
        return path

    def send_noted(self, body: dict, trace_id: str, written: pathlib.Path) -> None:
        """Send a trace with content, unless its id was taken away to be deleted while the trace waited in the queue
        (Langfuse was down, then somebody pruned or ran `traces --forget`): it must not arrive after its delete."""
        try:
            still = trace_id in written.read_text(encoding="ascii", errors="ignore").split()
        except OSError:
            still = False
        if not still:
            self.forgotten += 1
            return
        self.api.send(body)

    def ask_again(self) -> None:
        """The second request for the traces that were deleted a while ago (delete_ledgers), without waiting for the
        next ingest: a trace that was still on its way inside Langfuse when the first request came is deleted now."""
        due = [path for path, _, _, state in ledgers(self.ledgers) if state == "asked"]
        if due:
            delete_ledgers(self.api, due)

    def feedback(self, trace_id: str, key: str | None, score: int, comment: str = "") -> bool:
        """A mark on an answer, as a score on its trace. Whether Langfuse took it. The comment is text a person wrote:
        it is sent with full content only."""
        self.count_mark(trace_id)
        try:
            self.api.score(trace_id, "user_feedback", score, comment=comment if self.content == "full" else None)
            return True
        except LangfuseFailed as e:
            log.warning("a mark could not be sent to Langfuse (%s)", e)
            return False

    def score(self, trace_id: str, name: str, value, kind: str = "NUMERIC") -> bool:
        """A score that a program gives (an evaluation's pass or fail): queued, as a trace is."""
        return self.sender.put(lambda: self.api.score(trace_id, name, value, kind))

    def flush(self, timeout: float = 5.0) -> bool:
        return self.sender.flush(timeout)

    def state(self) -> str:
        """ok, or degraded while nothing is sent because the last request failed (what /api/v1/health shows)."""
        return "degraded" if self.sender.clock() < self.sender.down_until else "ok"


# ---------------------------------------------------------------- deleting
def ledger_prefix(index_dir) -> str:
    """Which index a file of trace ids belongs to: a short hash of its folder. The folder, not the index's id: a
    copied index folder has no id until its first build, and its traces must be found again all the same."""
    return hashlib.sha256(str(pathlib.Path(index_dir or ".").expanduser().resolve()).encode()).hexdigest()[:16]


def ledger_name(index_dir, version) -> str:
    return f"{ledger_prefix(index_dir)}-v{int(version) if version is not None else 0}.ids"


def ledger_folder(settings) -> pathlib.Path:
    return pathlib.Path(settings.trace_dir or TRACE_DIR).expanduser() / "langfuse"


def ledgers(folder: pathlib.Path) -> list[tuple[pathlib.Path, str, int, str]]:
    """Every file of trace ids in the folder: (path, the index it belongs to, the version, its state).
    States: ids (being written), deleting (taken away to be deleted), asked (deleted once; once more, later)."""
    found = []
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        name = LEDGER.fullmatch(path.name)
        if name and path.is_file():
            found.append((path, name["index"], int(name["version"]), name["state"]))
    return found


def _ids(path: pathlib.Path) -> list[str]:
    lines = path.read_text(encoding="ascii", errors="ignore").splitlines()
    return list(dict.fromkeys(line.strip() for line in lines if HEX32.fullmatch(line.strip())))


def delete_ledgers(api: LangfuseAPI, files: list[pathlib.Path], seconds: float | None = None, clock=time.time) -> int:
    """Ask Langfuse to delete every trace written down in these files. How many were asked for the first time.
      a file being written  is renamed first (…deleting): an id that is written down meanwhile goes to a new file;
      once asked            it is kept (…asked) and its traces are asked for again at a pass at least AGAIN seconds
                            later: a trace that was still on its way the first time is deleted then. Then it goes.
    When Langfuse cannot be asked this raises, and every file stays as it is for the next pass. `seconds`: stop when
    that much time has passed (the rest waits for the next pass too)."""
    deleted, until = 0, (time.monotonic() + seconds if seconds is not None else None)
    for n, path in enumerate(files):
        if n and until is not None and time.monotonic() > until:      # the first file always: a pass must get somewhere
            break
        if path.suffix == ".asked":
            if clock() - path.stat().st_mtime >= AGAIN:
                ids = _ids(path)
                if ids:
                    api.delete(ids)
                path.unlink()
            continue
        if path.suffix == ".ids":
            taken = path.with_name(f"{path.stem}.{time.time_ns()}.deleting")
            os.replace(path, taken)
            path = taken
        ids = _ids(path)
        if ids:
            api.delete(ids)
        asked = path.with_suffix(".asked")
        os.replace(path, asked)
        os.utime(asked, (clock(), clock()))         # the second request counts from now
        deleted += len(ids)
    return deleted


def forget_versions(index_dir, settings=None, api: LangfuseAPI | None = None, seconds: float | None = PRUNE_SECONDS) -> int:
    """Delete the traces with content of every version of this index whose folder is gone (index.forget_rows calls
    this after a prune, and at the end of every ingest), and finish what an earlier pass began. How many were asked
    to be deleted. It raises when Langfuse cannot be asked: the files stay, and the next pass tries again. It may
    run inside a request (the one that notices a new index version), so it takes `seconds` at most."""
    from ..index import all_versions
    from ..settings import get_settings
    settings = settings or get_settings()
    mine, kept = ledger_prefix(index_dir), set(all_versions(index_dir))
    files = [path for path, index, version, state in ledgers(ledger_folder(settings))
             if index == mine and (state != "ids" or version not in kept)]
    return delete_ledgers(api or api_from(settings), files, seconds) if files else 0


def forget_all(settings=None, api: LangfuseAPI | None = None) -> int:
    """Delete every trace with content that was written down in this trace folder, of every index and version
    (`traces --forget`). Run it again a few minutes later to ask a second time (see delete_ledgers)."""
    from ..settings import get_settings
    settings = settings or get_settings()
    files = [path for path, *_ in ledgers(ledger_folder(settings))]
    return delete_ledgers(api or api_from(settings), files) if files else 0


# ---------------------------------------------------------------- from the settings
def api_from(settings, opener=None, content: str | None = None) -> LangfuseAPI:
    from ..settings import SecretMissing
    content = content or ("full" if settings.trace_content.lower() == "full" else "ids")
    url = checked_address(settings.langfuse_url, content)
    for name in ("langfuse_public_key_file", "langfuse_secret_key_file"):
        if getattr(settings, name).strip().startswith(("sk-lf-", "pk-lf-")):      # a key pasted where a file is named:
            raise SecretMissing(f"CV_RAG_{name.upper()} holds a key, not the name of a file. Put the key in a file "
                                "(make secrets writes secrets/langfuse/) and name the file here.")     # never shown
    public, secret = settings.secret("langfuse_public_key_file"), settings.secret("langfuse_secret_key_file")
    if not public or not secret:
        raise SecretMissing("Langfuse needs CV_RAG_LANGFUSE_PUBLIC_KEY_FILE and CV_RAG_LANGFUSE_SECRET_KEY_FILE "
                            "(secrets/langfuse/public_key and secret_key). Make them with: make secrets.")
    return LangfuseAPI(url, public, secret, opener)


def tracer_from(settings, opener=None) -> LangfuseTracer:
    from ..pipeline import INDEX_DIR
    content = "full" if settings.trace_content.lower() == "full" else "ids"
    return LangfuseTracer(api_from(settings, opener, content), content, settings.trace_dir or TRACE_DIR, index_dir=INDEX_DIR)
