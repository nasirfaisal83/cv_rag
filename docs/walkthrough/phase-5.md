# Phase 5 · Tracing and the cache

Course week it mirrors: 6 (monitoring with Langfuse, caching with Redis). Here both start without a server:
a trace file and a cache in memory. The Langfuse and Redis adapters come with Docker, in phase 7.

## Why

Two questions had no answer before this phase:

- **"What did the system do for that question?"** The demo's Steps tab shows it, but only while the answer is
  on the screen. Nothing was kept.
- **"Why pay twice for the same answer?"** Every repeat of a question searched again and called the LLM again.

## What was built

| What | Where |
|---|---|
| **A trace line per question**, in `traces/<date>.jsonl`. One function, `record()`, builds it from a fixed list of fields. | `cv_rag/services/tracing.py` |
| **Written on every path**: the API (search, ask, stream, agent), `python -m cv_rag ask`, and the demo on its own. A question that fails gets a line too. | `cv_rag/api/answering.py`, `cv_rag/__main__.py`, `cv_rag/app.py` |
| **`python -m cv_rag traces`**: the last questions as a table, or as JSON. | `cv_rag/__main__.py` |
| **The time of each step of the agent.** A stopwatch around each step, added from outside: no step was changed. | `cv_rag/services/agents/agentic_rag.py` |
| **Feedback**: `POST /api/v1/feedback` marks an answer right or wrong. Only the key that asked may do it. | `cv_rag/api/routers/feedback.py` |
| **The cache**: a size limit, a time limit, safe for threads, and it hands out copies. | `cv_rag/services/cache.py` |
| **The cache key**: everything that can change an answer. | `cv_rag/services/cache.py`, `Holder.key_for` |
| **A fingerprint of the database**, for the key. | `cv_rag/services/database.py` |
| **One helper for every answer endpoint**: look in the cache, else do the work, keep the answer, write the trace. | `cv_rag/api/answering.py` |
| **`python -m cv_rag eval --cache`**: the questions through the API twice, cold then warm. | `cv_rag/__main__.py` |
| **36 new tests.** | `tests/test_tracing.py`, `tests/test_cache.py` |
| No new package. | |

### What a trace line holds

By default, nothing that a person wrote:

| Kind | Fields |
|---|---|
| ids and numbers | the trace id, the time, a short hash of the API key, the index fingerprint, the relevance, the times, the number of searches and LLM calls, the length of the question and of the answer |
| fixed words | where it came from (api, cli, demo), the path, the route, how the query was produced, refused and why, the names of the agent's steps, the fallbacks, cache hit or miss, the status |
| the filters, one by one | current only, city, years, size of the memory scope |
| per hit | doc id (only when it looks like an id), section name (only a usual heading), rank, score |

The agent's full step lines are not kept, because some of them repeat the question: "rewrite: search again
with …". Only the name of each step is kept.

With `CV_RAG_TRACE_CONTENT=full` a line also holds the question, the searched query, the answer and the full
step lines, and doc ids and section names as they are. The passages are not copied into a line; an answer can
of course quote them.

### What the cache key covers

| Part | Why |
|---|---|
| the question, the earlier questions, the previous doc ids, `generate` | what was asked |
| pipeline or agent, every field of `Config`, the agent's two settings | how it is answered |
| the LLM's name and address, every prompt | who writes it |
| the fingerprint of the index and of the database | from what |
| a hash of the package's source files | by which code: any change in a rule empties the cache |

`/search`, `/ask` and `/stream` give the same result for the same request, so they share one entry. The agent
has its own. Never stored: an error, an answer for which anything stood in for the LLM (a counted fallback, or
the passages shown because the LLM wrote nothing), a follow-up rewritten by the rules because the LLM's rewrite
was unusable.

## How to run it

In `.env`:

```bash
CV_RAG_TRACE=jsonl            # write a line per question
CV_RAG_TRACE_CONTENT=full     # optional: keep the question and the answer too
CV_RAG_CACHE=memory           # the API answers a repeated question from memory
```

```bash
python -m cv_rag ask --agent "who knows k8s?"     # leaves one line in traces/
python -m cv_rag traces                           # the last 20 questions
python -m cv_rag traces --last 5 --json           # every field, with the trace ids

python -m cv_rag api                              # the header X-Cache says hit or miss
python -m cv_rag eval --cache                     # free: twice through the cache, with no answers written
python -m cv_rag eval --cache --answers --max-llm-calls 12     # CALLS THE LLM, at most 12 times
pytest tests/test_cache.py tests/test_tracing.py  # the 36 new tests
```

## Measured numbers

| | Before | After |
|---|---|---|
| Offline tests | 117 | 153, in 25 s |
| What is kept about a question | nothing | one line, with no question and no CV text in it |
| A repeated question in the API | searched and answered again | answered from memory |

**The cache, with the real LLM** (gpt-4o-mini, the 15 questions through the API twice):

| | pass | from the cache | LLM calls | passed | wall-clock | per question |
|---|---|---|---|---|---|---|
| pipeline (`/ask`) | cold | 0 | 9 | 14/15 | 14.6 s | 972 ms |
| | warm | 15 | 0 | 14/15 | 0.04 s | 3 ms |
| agent (`/ask-agentic`) | cold | 0 | 27 | 14/15 | 32.2 s | 2146 ms |
| | warm | 15 | 0 | 14/15 | 0.06 s | 4 ms |

Every warm answer equals the cold one in every field but the times. The LLM was capped by the program at
12 and 28 calls; it used 9 and 27.

**The cache, with no LLM** (free): the same check passes on both question files, for the pipeline and for the
agent. Each time every warm answer came from the cache and equalled the cold one.

**On the real server** (tracing and the cache on, no LLM):

- The first `/ask` took 592 ms and said `X-Cache: miss`. The same request again took 3 ms and said `hit`.
  The stream of the same question was a hit too.
- The trace folder can be read by its owner only (`drwx------`, files `-rw-------`).
- A search of the trace file for the names and words of the questions that were asked found nothing.
- Feedback for an answer was recorded. Feedback for an unknown trace id was refused (404).
- A question the fairness rule refuses left a line that says `refused (policy)`.

**In the tests**: all 29 questions of both sets go through four endpoints with tracing on. Then the test reads
the file and looks for every question, every one of the 20 candidate names, and every sentence of every CV.
None is there.

## What the review found, and what changed

As in phase 4, a second reviewer attacked the new code before this report. Every gate check had passed, and it
still found ten defects. Each is fixed and has a test, and every check was run again afterwards.

| What was wrong | What it is now |
|---|---|
| **An answer of a bad moment was stored.** When the LLM wrote nothing, the passages were shown in its place, and that stand-in was kept and served for an hour. | It is now a counted fallback (`answer: empty_reply`), shown in the result, and never stored. A follow-up whose LLM rewrite was rejected is not stored either. |
| **A finished stream asked for a slot once more.** Under load the client got `error` after `done`, and the trace had two lines. | Nothing comes after `done`. |
| **A stream whose client left had no trace line**, although the LLM call was made and paid for. Nor had a command-line question that failed. | Every stream leaves exactly one line; a client that leaves is `client_left`. A failed question from the command line or the demo leaves its line too. |
| **A name or CV text could still reach a default trace line**: a file with no header is named after its file, and a section heading can be a sentence. | A doc id is written only when it looks like an id, a section only when it is a usual heading. Otherwise a short hash, or "(other)". |
| **`traces` passed control characters from a question to the terminal** (with `CV_RAG_TRACE_CONTENT=full`). | They are removed before anything is printed. |
| **Owner-only permissions were set only when the folder and file were new.** | They are set on every write. `~` in `CV_RAG_TRACE_DIR` now means the home folder. |
| **A cache key that could not be computed was an error**, not a miss. An editor's lock file in the package was enough. | It is a miss, and such files are not counted as source. |
| **`traces` crashed on a damaged line.** | A damaged line is skipped. |
| **Feedback said "recorded" when nothing was written**, and one answer could be marked without limit. | It answers 503 when the mark was not written, and an answer can be marked five times. |
| **A cache hit was reported with the LLM calls of the first answer**, so adding up the trace over-counted. | A hit's line says 0 LLM calls and 0 searches. |

Left as it is, on purpose: a request without a valid key, over the rate limit, or with an invalid body is not
a question, and leaves no trace line.

## Different from the plan

- **A fingerprint of the database is part of the cache key.** The plan named the index fingerprint only. That
  one covers the chunks, and the agent's CV route answers from the database.
- **The code version is a hash of the source files**, taken when the server starts, not a number someone has
  to remember to raise.
- **`/search`, `/ask` and `/stream` share cache entries.** The plan kept them apart. They give the same result
  for the same request, which a test proves, so an answer written by one serves the others.
- **`python -m cv_rag traces` is new.** The plan only wrote the file.
- **The LLM is capped inside `eval --cache`** (`--max-llm-calls`), so a measurement cannot cost more than was
  agreed.
- **Paid calls: 37**, of the 40 you allowed: 9 and 27 for the two measurements, and 1 for a real stream after the fixes
  (2.4 s written by the LLM, then 5 ms from the cache).

## Not done in this phase, on purpose

- **The cache lives in memory**, in the API only. It is empty after a restart. Redis comes in phase 7.
- **It matches a repeated request exactly.** The same question in other words is a new question.
- **No Langfuse.** The adapter comes in phase 7 and will send the same line.
- **No feedback buttons in the demo.** The endpoint exists; the page does not call it yet.
- **A stream whose client leaves gets its line when Python cleans up the abandoned answer**, not at once.

## Gate

| Check | Result |
|---|---|
| The cache changes nothing but the time (free) | `eval --cache` on both question files, pipeline and agent: warm equals cold, every warm answer from the cache |
| The saving, measured (paid) | 9 and 27 calls cold, 0 warm; 972 ms against 3 ms, and 2146 ms against 4 ms per question |
| A trace holds no personal data by default | no question, no name and no CV sentence in any trace of both question sets (a test); `traces` shows the lines |
| Nothing else changed | 153 tests pass with the snapshot untouched; `make check`; `eval --via-api` equal with the cache off and on |
| The review | ten defects found, fixed and tested; every check above run again |

## What this means for the CV entry

Now true: "an answer cache and tracing that stores no personal data". "Redis" becomes true in phase 7.
Numbers to use: a repeated question is answered in 3 ms instead of 972 ms, with no LLM call.
