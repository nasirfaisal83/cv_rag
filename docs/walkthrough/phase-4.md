# Phase 4 · The HTTP API

Course weeks it mirrors: 1 (the FastAPI skeleton) and 5 (the ask and stream endpoints, the demo as a client).

## Why

Until now the only ways in were the command line and the demo, and each of them opens the index itself. Only
one program may do that. So a second tool, a script or a bot could not ask anything while the demo was up.

The API is the one long-running program that has the index open. Everything else asks it over HTTP.

## What was built

| What | Where |
|---|---|
| **The app**: `create_app(pipeline, agent, database, settings, data_dir)`. What is heavy is built once and handed to every request through one `Holder`. | `cv_rag/api/main.py`, `dependencies.py` |
| **Ten endpoints**: `/health`; under `/api/v1`: `health`, `search`, `ask`, `stream`, `ask-agentic`, `candidates`, `cvs/{id}`, `cvs/{id}/file`, `jobs/{id}`. | `cv_rag/api/routers/` |
| **A key on every data endpoint.** `python -m cv_rag apikey` makes one: 32 random bytes, shown once. Only its SHA-256 goes into the settings. | `dependencies.py`, `cv_rag/__main__.py` |
| **Requests that cannot carry a flag.** A body holds `question`, `history`, `previous`, `generate`. Any other field is refused. | `schemas.py` |
| **Limits**: 120 requests a minute per key, 500 LLM calls a day, two pipeline calls at a time, a 32 KB body. | `limits.py`, `dependencies.py` |
| **Streamed answers**: `meta`, then `text` (the whole answer so far, already sanitized), then `done`. | `routers/ask.py`, `cv_rag/pipeline.py` |
| **Errors as fixed sentences** with a request id. The text of an exception stays on the server. | `errors.py`, `limits.py` |
| **A CV's file as a download**, served only from inside `data/`, from a path that comes from the database. | `routers/cvs.py` |
| **The demo's API mode**: with `CV_RAG_API_URL` set it is a client. It opens no index and no model. | `cv_rag/app.py`, `cv_rag/api/client.py` |
| **Commands**: `api`, `apikey`, `eval --via-api`, and `make api`, `make api-eval`. | `cv_rag/__main__.py`, `Makefile` |
| **40 tests** with FastAPI's in-process client: no socket is opened, so the network guard stays on. | `tests/test_api.py` |
| No new package. `fastapi`, `uvicorn` and `httpx2` were installed and pinned in phase 1. | |

The API code is 893 lines in 13 files.

### Three changes in the engine, with no change in results

| Change | Why | Where |
|---|---|---|
| `Pipeline.ask(..., llm=None)` takes an LLM in place of the pipeline's own. | The API hands in one that counts its calls, to pay for them from the daily budget. | `cv_rag/pipeline.py` |
| `answer()` is now the last event of `answer_events()`, which can also read the LLM piece by piece. | Streaming needs the answer while it is written. The rules for an answer still exist once. | `cv_rag/pipeline.py` |
| A lock around the three model builders, and `CountingLLM` moved next to the other LLM classes. | Two requests that arrive together must not load a model twice. | `cv_rag/models.py` |

The snapshot test passes untouched, and `make check` equals the baseline.

### How one request is handled

1. **The envelope** gives the request an id and marks the response "do not store".
2. **The key**, before one byte of the body is read: hashed, compared with every stored hash in constant time.
   Then the rate limit of that key.
3. **The size of the body**: over 32 KB, or with no stated length, it is refused before it is read.
4. **The fields of the body**: any unknown field is refused.
5. **The LLM budget**: the most calls this path can make are reserved (2 for the pipeline, 6 for the agent).
   If today's budget cannot cover them, the request is refused before anything runs.
6. **A slot**: two pipeline calls run at a time. Up to eight more wait, for 30 seconds at most. A ninth gets
   503 at once.
7. **The work**: `Pipeline.ask`, `answer_events` or `AgenticRAG.ask`. Nothing is decided in the API.
8. **Settling**: the calls that were not used go back to the budget. A request that only waited costs nothing.

For a stream, steps 1 to 6 and the search run before the first byte. So a wrong key or a spent budget is an
ordinary HTTP error. The call for the answer is paid for at that point, so a stream that nobody reads cannot
hold a reservation. While the answer is sent, a slot is held only to produce the next piece, never to send it.

## How to run it

```bash
python -m cv_rag apikey                 # prints a key once, and the line CV_RAG_API_KEY_HASHES=… for .env
python -m cv_rag api                    # http://127.0.0.1:8000 · the request shapes: http://127.0.0.1:8000/docs

export KEY=<the key that was printed>
curl -H "X-API-Key: $KEY" http://127.0.0.1:8000/api/v1/candidates
curl -H "X-API-Key: $KEY" http://127.0.0.1:8000/api/v1/cvs/CAND-009
curl -H "X-API-Key: $KEY" "http://127.0.0.1:8000/api/v1/cvs/CAND-009?version=2023"       # the older CV
curl -H "X-API-Key: $KEY" -O -J http://127.0.0.1:8000/api/v1/cvs/CAND-009/file           # the original file
curl -H "X-API-Key: $KEY" -H "content-type: application/json" \
     -d '{"question": "What does Tamar Klein mainly program in?"}' http://127.0.0.1:8000/api/v1/ask
curl -N -H "X-API-Key: $KEY" -H "content-type: application/json" \
     -d '{"question": "Who made a website much faster to load?"}' http://127.0.0.1:8000/api/v1/stream
curl -H "X-API-Key: $KEY" -H "content-type: application/json" \
     -d '{"question": "who knows k8s?"}' http://127.0.0.1:8000/api/v1/ask-agentic

python -m cv_rag eval --via-api         # the 15 questions over HTTP, in process: must equal `eval` (free)
pytest tests/test_api.py                # the 29 API tests
```

The demo next to the API, in a second terminal:

```bash
CV_RAG_API_URL=http://127.0.0.1:8000 CV_RAG_DEMO_API_KEY=$KEY python -m cv_rag serve
```

## Measured numbers

| | Before | After |
|---|---|---|
| Offline tests | 76 | 117, in 18 s |
| Programs that can ask questions at the same time | one (whoever holds the index) | any number, through the API |
| `eval --via-api`, the 15 questions | no such command | every quality column and every question equal to `eval`: 14/15 |
| `eval --via-api`, the agent's 14 questions | | equal to the pipeline's row as well |
| `make check` | passes | passes: the engine's quality did not move |

On the real server (started with `CV_RAG_LLM=none`, so free):

- Without a key, every endpoint under `/api/v1` answers 401. `/health` answers `{"status": "ok"}`.
- With the key: a question, the 20 candidates, a CV, the older CV with `?version=2023`, and the file. The
  downloaded file is byte for byte `data/candidates/cand-009.md`.
- `{"question": …, "filters": false}` answers 422. `CAND-999` answers 404. `cand-009.md` in the path answers 422.
- **While the server runs**, `python -m cv_rag ask` is refused in one line that names the server's process.
  `cv` and `candidates` still work.
- **The demo in API mode** started next to the server, showed a fetched CV with a working download button,
  and showed an answer from the stream. The index lock stayed with the server the whole time.

With the real LLM (gpt-4o-mini), 4 paid calls in total:

| Call | Result |
|---|---|
| One question on `/api/v1/stream` | `meta`, 10 `text` events, `done`. First byte after 1.8 s, finished after 3.9 s. The answer: "Tamar Klein mainly programs in Go [1]." |
| "who knows k8s?" on `/api/v1/ask-agentic` | the 4 Kubernetes candidates through the graph, 1 LLM call, no fallback, 2.7 s |
| One question in the demo, in API mode | the answer grew on the page in 30 visible steps, then was shown as Markdown |
| One more question on `/api/v1/stream`, after the review's fixes | `meta`, 15 `text` events, `done`. First byte after 0.7 s, finished after 2.4 s. |

The server's own count after the first three: 3 LLM calls. It had reserved 2, 6 and 2, and gave back what was
not used. For the fourth the server ran with a budget of 2 calls a day, and counted 1.

## What the review found, and what changed

Before reporting, a second reviewer read the new code and attacked it with a real server and fake models. All
the gate checks above had passed, and it still found ten defects. Each one is fixed and has a test, and every
check above was run again afterwards.

| What was wrong | What it is now |
|---|---|
| **A stream kept its slot while it was sending.** Two clients that left in the middle of an answer, or simply did not read, took both slots, and every later question got 503. | A slot is held only while the next piece is produced. The reviewer's own probes now show both slots free and the next request answered at once. |
| **Waiting for a slot used up the server's threads.** 60 waiting requests made even `/health` take 8.5 s. | At most eight requests wait. A ninth is turned away at once. With 60 waiting requests `/health` answers in 0.01 s. |
| **A busy server charged the budget.** A 503 on the agent cost 6 calls that were never made. | A request that only waited costs nothing, and a stream that paid for a call it never made gets it back. |
| **The demo left copies of downloaded CVs behind.** Gradio copies a file into a shared cache before it offers it, and never empties it. | The cache now lives in a folder of that one run, removed when the demo ends, also on `kill` and on a closed terminal. I removed the three copies of sample CVs that earlier runs had left in the shared cache. |
| **In API mode, one refused question broke the chat.** An empty or too long question stayed in the history, and every later request was refused. | The client trims the history it sends, and says plainly when a question is empty or too long. A stream that is cut is reported, not shown as a raw error. |
| **The 32 KB limit trusted the stated length** when a `Transfer-Encoding` was sent too. | Such a request is refused, and what is really read is counted. |
| **Broken JSON without a key got 422, not 401.** | The key is checked before the body is read. |
| **An LLM that wrote nothing** gave an empty answer on `/ask` and the passages on `/stream`. | Both show the passages. |
| **A 422 repeated a field name the caller made up**, in full. | It says "(unknown field)". |
| **A test whose name promised more than it checked.** | It now really writes files and looks where they landed. Eleven tests were added for the paths above. |

Two things the review noted that stay as they are, on purpose:

- **The page `/docs` needs no key.** It shows the shape of the requests and no data.
- **When a client leaves in the middle of a stream**, the call to the LLM was already made and paid for. Its
  connection is closed when Python cleans up the abandoned answer, not at once.

**One fix outside this phase.** The reviewer also found a gap in the fairness rule of phase 1. After a
refused "Which candidates are women?", the follow-up "and the youngest?" was searched as "and the youngest
(women)". The refusal gate turned it away on the real index (relevance -10.46), so nothing was answered, but
the rule promises that such a question is never searched. Now a follow-up takes nothing from a refused
question, and a follow-up that is rewritten into such a question is refused. The 15 questions and the
ladder are unchanged.

## Different from the plan

- **A body with no stated length is refused (411).** The plan only said "at most 32 KB". The size is decided
  from the declared length before the body is read, so a body that does not declare one cannot be measured
  without reading it.
- **The stream pays for its answer call before it starts**, not when it ends. So nothing is held while the
  answer travels, and a client that disappears cannot leave a reservation behind.
- **The demo cleans up after a plain `kill` too.** In API mode a downloaded CV waits in a temporary folder.
  My first version left that folder behind when the demo was killed. Now it is removed.
- **`eval --via-api` also compares every question**, not only the totals: route, refusal, relevance, hit,
  recall, rank and the note.
- **The key is checked in the envelope**, before the body is read, not in a step after it.
- **A queue of eight** for the two slots. The plan only said that a third request waits.
- **Paid calls: 4**, of the 5 you allowed.

## Not done in this phase, on purpose

- **No HTTPS and no accounts.** The server listens on this machine only. A key says "may use the API"; it
  does not say who. Everyone with a key sees every CV, like the one HR user.
- **The limits live in memory**: they start again when the server restarts, and there is one worker.
- **The agent's answer is not streamed.** It may search twice before it writes.
- **No cache and no trace file** (phase 5). **No swap to a new index while running** (phase 6). **No
  container** (phase 7).
- **The `avg ms` column of `eval --via-api`** is the pipeline's own time inside the request, not the time of
  the HTTP round trip. It is lower over HTTP only because the direct run goes first, on cold caches.

## Gate

| Check | Result |
|---|---|
| The API gives the same results as the pipeline | `eval --via-api` equals `eval` on both question files, in every quality column and question by question |
| Nothing in the engine changed | 117 tests pass with the snapshot untouched; `make check` equals the baseline |
| The real server | 401 without a key; a question, a CV and its file with one; a second program on the index is refused; `cv` and `candidates` still work |
| The demo in API mode, in a real browser | an answer appears, the CV download works, the demo did not open the index |
| One real stream | 10 pieces, then `done`; one agent question through the API; 4 paid calls |

## What this means for the CV entry

Now true: "Served it as a FastAPI service with API-key authentication, rate limiting and streamed answers
(SSE)". Still to come in that bullet: PostgreSQL (phase 7), the Redis cache and tracing (phases 5 and 7).
