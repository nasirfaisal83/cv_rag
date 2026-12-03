# Phase 11 · Langfuse on this machine

Course week it mirrors: 6 (monitoring with Langfuse). Phase 5 built the trace line and said the Langfuse adapter
would come with Docker; phase 7 left it out, because its documents ask for 16 GB of memory and Docker here has
7.6 GB. This phase adds it, made small, and with the project's privacy rules kept.

## Why

A question left one line with durations. It did not show the order of the steps, what each LLM call cost, or what
the chat agent saw when it chose: why it added SQL to a job that asked for Python, or read "earlier jobs" as an
older CV (phase 10b). Langfuse shows a question as it ran, and with full content it shows every prompt and every
tool result.

## What was built

| What | Where |
|---|---|
| **A timeline per question**: every step, tool call and LLM call with its start and end, collected while the question runs. Held in a context variable; four rules, each with a test. With tracing off there is none. | `cv_rag/timeline.py` (new) |
| **The reporters**: the pipeline's three steps, the graph nodes of both agents (through the stopwatch that was there), the chat's tools, and the OpenAI client, which now reads the token counts of every reply (they were dropped before) and reports every call, also one that failed. | `cv_rag/pipeline.py`, `services/agents/agentic_rag.py`, `services/chat/tools.py`, `cv_rag/models.py` |
| **The Langfuse tracer**: one function builds the OpenTelemetry JSON from the trace line and the timeline; sent with plain `urllib` from a thread of its own (3 s, no second try, 30 s pause after a failure); full content only to this machine; the key in no error. | `cv_rag/services/langfuse.py` (new) |
| **Tracers together**: `CV_RAG_TRACE` is `off`, `jsonl`, `langfuse` or `jsonl,langfuse`. The trace line gains two numbers: `index_version` and `tokens`. | `cv_rag/services/tracing.py`, `cv_rag/settings.py` |
| **Where a question is traced**: the API's four answer paths and the chat (the stream carries its timeline from its first half to its second), `ask`, `chat`, `eval --chat`, the demo. | `cv_rag/api/answering.py`, `api/routers/ask.py`, `api/routers/chat.py`, `cv_rag/__main__.py`, `cv_rag/app.py`, `services/chat/evaluation.py` |
| **Sessions**: `POST /api/v1/chat` takes an optional `conversation` (32 hex characters). The demo, the bot, `cv_rag chat` and `eval --chat` each make one per conversation. | `api/schemas.py`, `api/client.py`, `services/telegram.py` |
| **Scores**: a thumb on an answer in the demo (both of its modes) and `POST /api/v1/feedback` become a score on the trace; `eval --chat` scores every turn with its pass or fail. | `cv_rag/app.py`, `services/langfuse.py`, `services/chat/evaluation.py` |
| **Deleting**: the id of every trace with content is written down per index version before it is sent; a prune deletes the traces of the versions that are gone; `python -m cv_rag traces --forget` deletes them all. | `services/langfuse.py`, `cv_rag/index.py`, `cv_rag/__main__.py` |
| **The stack**: profile `trace` in `compose.yml`, six containers, one port (127.0.0.1:3000), memory limits, passwords from files, a network with no way out for the stores, and two loops that make Langfuse's delete real. | `compose.yml`, `docker/make_secrets.py`, `docker/clickhouse-small.xml`, `docker/langfuse-sweep-rows.sh`, `docker/langfuse-sweep-files.sh`, `Makefile` |
| **Health**: `/api/v1/health` says "degraded" for tracing while Langfuse cannot be reached. | `api/routers/health.py` |
| No new Python package. Four Docker images. | `constraints.txt` is unchanged |

## How to run it

```bash
make secrets && make up-trace            # http://127.0.0.1:3000 ; the login is printed by make secrets
# .env:  CV_RAG_TRACE=langfuse  (or jsonl,langfuse)  and the two CV_RAG_LANGFUSE_*_KEY_FILE lines make secrets prints
python -m cv_rag ask --agent "What does Tamar Klein mainly program in?"
python -m cv_rag traces --forget         # delete every trace with content from Langfuse
make trace-wipe                          # stop Langfuse and delete everything it holds
```

## Measured numbers

**The stack** (this machine: Docker has 7.6 GB and 12 cores)

| What | Result |
|---|---|
| Six containers healthy | 2 min 2 s the first time, 2 min 10 s after a stop (the worker waits for the page's container) |
| Memory in use at rest | 1.7 to 1.8 GB: page 910 MB, worker 330 to 350 MB, ClickHouse 310 to 360 MB, PostgreSQL 33 to 91 MB, MinIO 90 MB, Redis 11 MB |
| Memory limits | 5.4 GB in all: page 1536 MB, worker 1 GB, ClickHouse 2 GB, MinIO 512 MB, PostgreSQL 256 MB, Redis 128 MB |
| Memory in use after the 27 traced chat turns | 3.0 GB: ClickHouse 1.26 GB, page 878 MB, worker 489 MB, MinIO 215 MB (its limit was 256 MB then, and was raised), PostgreSQL 95 MB, Redis 21 MB |
| Disk | three new images, 3.1 GB; its volumes 74 MB after a day of tests |
| Ports on this machine | one: 127.0.0.1:3000 |

**What Langfuse holds for a question** (read back over its API)

| What | Result |
|---|---|
| A hand-built trace with one LLM call (1200 tokens in, 80 out, gpt-4o-mini) | 3 observations, nested; cost $0.000228, worked out by Langfuse |
| `ask` through the rule agent, no LLM | `agent` 927 ms with `prepare`, `guardrail`, `retrieve` (and `search` inside it), `grade_documents`, `generate_answer` (and `answer` inside it) |
| A question through the real client code (the model's server replaced) | 5 observations; `llm.chat` inside `answer`; model, 101 tokens in (3 of them from the cache, as their own bucket), 7 out, a cost; the session; the question and the answer (full content) |
| A thumb in the demo, in a real browser | a score `user_feedback` = 1 on that answer's trace, in the tab's session |

**Privacy**

| What | Result |
|---|---|
| Everything sent in ids mode: 32 questions through 5 API paths (160 requests) | no question, no name of the 20, none of 200+ CV sentences, no key; every LLM call made was reported (more than 100) |
| A deleted trace, on a quiet stack | hidden from Langfuse 9 s after the delete; its rows out of ClickHouse's files in use after 29 s; no replaced file with rows left after 118 s |
| The same, with the machine busy | hidden after 102 s, rows out after 155 s |
| The raw copy of an upload in MinIO | gone from its disk 13 min 25 s after it arrived (the loop takes it at ten minutes; MinIO empties its own bin after that) |
| PostgreSQL | never held the sentence |

**Checks**

| Check | Result |
|---|---|
| Offline tests | 406 pass (367 before; 35 in `test_langfuse.py`, 3 in `test_demo.py`, 1 more in `test_backends.py`) |
| Against the real Langfuse (`make integration`) | 2 pass: a question arrives nested, with tokens, a cost, its session and a score; a deleted trace is gone from the disks (this one takes up to nine minutes). The 14 older ones need Redis, PostgreSQL and OpenSearch, which were not running |
| Langfuse's page stopped, two real questions | both real questions answered as before, their lines written to the trace file, one line logged each ("a trace could not be sent to Langfuse (… URLError): nothing is sent for 30 s; questions are still answered") |
| `make check` | every quality column equals the baseline |
| `eval` and `eval --via-api` | 14/15 both, every question the same |
| The rule agent with no LLM | as before |
| Paid calls | 88 of 120 (11 for the real check, 77 for the conversations), after the key in `.env` was renewed |

**With the real model** (gpt-4o-mini, full content, read back from Langfuse)

| What | Result |
|---|---|
| A streamed answer, and a plain one | 1 call each: 175 tokens in, 10 out, $0.00003. The real server takes the request for a stream's token counts |
| The rule agent, a fact about a named candidate | 2 calls (the proposal inside `guardrail`, the answer inside `generate_answer`): $0.00018 |
| A chat of two turns ("i have a backend engineer role …", "why is the first one a good fit?") | 4 and 3 calls; `think`, `act` with the tool inside, `finish`; $0.0016 and $0.0011; both turns in one session; the tokens the server read from its cache as their own bucket (3,968 of 4,207 in the last call) |
| The 27 conversation turns (`eval --chat`), traced and scored | **23 of 27 pass** (22 before the review fixes of phase 10b); your conversation 5 of 5; 27 traces in 10 sessions; 76 calls; 220,113 tokens in (159,488 from the cache), 8,743 out; $0.026 in all; 27 scores, 23 passed and 4 failed |
| The four that fail | c02.1 and c02.2 (SQL added to a stated Python job), c06.1 (a marker on a cited comparison), c09.2 ("her earlier jobs" read as her older CV; 8 calls, the dearest turn: $0.0022). Each can be opened in Langfuse |

## What went wrong on the way

1. **The page's container died at its start.** With a 1 GB limit, Node stopped at about 500 MB of heap ("heap out
   of memory"), again and again. It needs 1536 MB and a larger heap limit. The other five fit as planned.
2. **The health checks failed on a healthy stack.** The two Langfuse containers listen on their container's name,
   not on 127.0.0.1, unless `HOSTNAME=0.0.0.0` is set.
3. **Langfuse's delete is not a delete on its disk.** After a delete through its API, the trace was gone from every
   query within 10 seconds. But the planted sentence was still in ClickHouse's files (the rows are only marked as
   deleted; Langfuse's own cleaner for that is off by default and skips the current month), and the raw copy of the
   upload was still in MinIO, with no end date (Langfuse's code has a "TODO" at that place). Two loops now run in
   those two containers: one asks ClickHouse to rewrite a table that has hidden rows, one removes each raw upload ten
   minutes after it arrived.
4. **ClickHouse kept the replaced files for up to ten minutes.** An idle table is looked at less and less often.
   Two settings: replaced files go after one minute, and an idle table is looked at every 30 seconds at most.
5. **ClickHouse's query log would have kept searches typed into Langfuse's page**, which can be a candidate's name.
   It is off. A Langfuse job that reads it then failed every minute; that job is off too.
6. **My first check of MinIO said "no file holds the sentence" when one did.** The small `grep` in that image stops
   at the binary header of MinIO's files. The check now compares bytes.
7. **On a fresh start no LLM call had a cost.** The worker started while the page's container was still making the
   tables, could not store its price list, and never tried again. The worker now starts after the page's container
   is healthy. Only the test against the real Langfuse found this: it expects a cost above zero.
8. **Langfuse v4 refuses traces on the address I had planned for.** Found in the research, before any code: traces
   go in as OpenTelemetry only. The JSON is built by hand.
9. **The fake LLMs of the tests replace the OpenAI client**, which is where an LLM call is reported. A privacy test
   with them would have passed while checking nothing. A new fake keeps the real client and replaces only its HTTP
   call; the privacy test also counts that every call that was made was reported (more than 100).
10. **Gradio hands its request object only to a parameter that comes before any `*args`.** The demo's functions
    had `*flags`; they now name each flag.
11. **The OpenAI key in `.env` had expired** (OpenAI: "Your API key has expired"). The paid runs waited for a new
    one, and were made the same day.

## What the review found, and what changed

Two independent reviews, each asked to break the promises of the code and to prove what it found by running it.
Neither found a high-severity bug. Everything below is fixed unless it says otherwise, and each fix has a test.

**Privacy and secrets** (3 medium, 6 low)

| Found | Changed |
|---|---|
| An id written down while its file was being deleted was lost with the file; and a trace still waiting to be sent arrived after its delete | The file is renamed before it is read, so a new id goes to a new file. The traces are asked for a second time, two minutes or more later. A waiting trace whose id is gone is not sent |
| The request that notices a new index version waited for Langfuse (3 s per 500 ids) | Deleting during a prune takes 3 s at most; the rest waits for the next pass |
| The traces of a copied index folder were never deleted by a prune (it has no index id) | The file of ids is named after the index folder, not after the index id |
| In ids mode a doc id that is a person's name ("lina-haddad", a file with no id in its header) was sent | An id is kept only if it has a digit in it; anything else is hashed. "lina-haddad-2023" still passes: name files by id |
| A server that refuses the request for a stream's token counts with 422, not 400, lost every streamed answer while tracing was on | Any refusal but a wrong key or a rate limit is asked again without it |
| With ids, the key went unencrypted to a Langfuse on another machine over http | Another machine must be reached with https |
| A key pasted where a file is named was printed in the error | The error says "holds a key", without the value |
| In the API's container, "langfuse-web" is a name: with that container down, the name is asked of the resolvers outside | Every request first checks that the name leads to a private address |
| The two clean-up loops failed silently | A pass that fails says so in the container's log |

Not changed: a mark is sent while the request waits (3 s at most; it is a mark, not a question). The PostgreSQL
and Redis images are named by version line, as before, not by one exact build.

**Correctness** (2 medium, 4 low)

| Found | Changed |
|---|---|
| A stream whose client was gone before the first event left no trace (older than this phase) | The first event is inside the same block as the rest: one trace for every stream |
| Nine changes to the code that no test noticed (the pause removed, the timeline not handed over on a failure, not sealed, the queue not emptied at exit, "/new" keeping its conversation, …), and nothing in the demo or the commands was reached by a test | The reviewer's probes are tests now: every failure path of the API, the demo driven through Gradio's own machinery (answers, sessions, thumbs, "New chat"), the `chat` command, a recorded and replayed evaluation. The pause is asserted |
| A trace that waited in the queue while its ids were forgotten arrived after the delete | It is not sent; and the tracer brings the second request itself, now and then |
| "Logged once per outage" was really once per two pauses | One flag: set by a failure, cleared by the next request that works |
| With tracing off, one thing was different: a malformed piece of a stream was skipped where it used to be an error | Exactly as before again |
| When an answer failed or its reader left, the trace had no "answer" step, and the failed LLM call hung off the question | The step is reported in every case, with the call inside it |

## Different from the plan

- **Memory**: limits of 5.4 GB in all, not 4.6: the page's container needs 1536 MB, not 1 GB, and MinIO 512 MB, not 256.
  In use: 1.8 GB at rest, 3.0 GB after the 27 traced chat turns.
- **Disk**: the three new images take 3.1 GB, not 2.5 (Langfuse's page 1.06 GB, its worker 820 MB, ClickHouse 1.19 GB).
  The download was as planned. MinIO's image was already on this machine and is used pinned; the one I had pulled
  for it was removed again.
- **Two loops and four ClickHouse settings** that the plan did not have: without them a deleted trace stays on
  Langfuse's disks (item 3 above). The raw copy of every upload now goes after ten minutes, deleted or not.
- **The paid runs came last**, after the reviews, because the key had expired: 88 of the 120 approved calls. Until
  then everything was measured with the real client code against a stand-in for the model's server, and against
  the real Langfuse.
- **The test of the delete** runs MinIO's clean-up line once with a one-second age instead of waiting ten minutes
  for the loop; the ten minutes were measured by hand.
- **A mark's comment** is sent to Langfuse with full content only: it is text a person wrote.
- **Added**: the API's health says "degraded" for tracing while Langfuse cannot be reached; `tracing.traced()`,
  one helper for every program that asks a question itself.
- **A conversation id** from an API client must be 32 hex characters; the evaluation names its sessions
  `eval-<run>-<conversation>`.

## Not done in this phase, on purpose

- Thumbs in the Telegram bot: it would need a new kind of message handling.
- Langfuse's prompt management and datasets: the prompts stay in code, and the measuring stays in `eval`.
- The local model's calls and a replayed run's calls on the timeline: their steps and tools are there, the calls
  are not (only the OpenAI client reports).
- The API container sending to Langfuse was set up in `compose.yml` and tested as settings, not run.

## Gate

| Gate | Result |
|---|---|
| The stack is healthy inside its memory limits, measured | yes, with limits of 5.4 GB, not 4.6 |
| Ids mode: no text of a person in anything sent | yes, on every question set and every path |
| A real chat turn in Langfuse as a nested timeline with tokens and dollars; a conversation as one session | yes: 4 calls, $0.0016, and its follow-up in the same session |
| Deleting works against the real Langfuse: the planted sentence is found nowhere | yes: ClickHouse asked for its rows, hidden ones included; MinIO's and PostgreSQL's files searched |
| Langfuse off or down changes no answer; 0 failed questions | yes |
| The free checks equal; at most 120 paid calls; every existing test passes | yes; 88 paid calls |

Every gate is met.

## What this means for the CV entry

"Added LLM observability with self-hosted Langfuse over OpenTelemetry: a per-step timeline, token cost, sessions
and scores, with no personal data by default and trace deletion tied to index versions." Built, tested and measured
against the real Langfuse, with real calls: 27 chat turns cost 2.6 cents.
