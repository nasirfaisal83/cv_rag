# CV RAG · retrieval-augmented answers over candidate CVs, measured step by step

A recruiting assistant that answers questions about a folder of CVs: "Which candidates know
Kubernetes?", "What did Fadi Khalil build at Cedar Payments?", "Who in Haifa has at least 5 years?"
It is small on purpose (eleven modules, each one idea) and **every feature is measured**: an ablation
ladder starts from naive RAG and adds one technique at a time, so the table below shows what each
one buys and what it costs.

Everything runs locally and for free (MiniLM embeddings, a MiniLM cross-encoder, Qwen2.5-1.5B).
The 20 candidates are invented teaching data; see [data/README.md](data/README.md).

![The demo app](docs/screenshot.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # Intel Mac: see the note at the bottom of requirements.txt
# or with uv, at the exact versions this was measured with:
#   uv venv --python 3.12 && uv pip install -r requirements.txt -c constraints.txt

python -m cv_rag index                     # 25 documents → 119 chunks in Chroma + a BM25 index + a graph + the CV database (~20 s)
python -m cv_rag ingest                    # later: after a file in data/ changed, embed only what changed (also while the API runs)
python -m cv_rag ask "Which candidates know Kubernetes?"
python -m cv_rag ask "What did Fadi Khalil build at Cedar Payments?"
python -m cv_rag ask "And where did he study?" --history "Who made a website much faster to load?"
python -m cv_rag serve                     # the demo at http://127.0.0.1:7863
python -m cv_rag cv "Tamar Klein"          # one whole CV from the database, by name or id (--version 2023: the older one)
python -m cv_rag candidates                # everyone in the database
python -m cv_rag ask --agent "Show me Lina Haddad's CV"   # through the agent: it routes, retries once, fetches whole CVs
python -m cv_rag ask --agent "Who fits JOB-ML-01?"        # a ranked shortlist for a job post
python -m cv_rag chat                      # a conversation: any question, any job you describe (needs CV_RAG_LLM=openai)
python -m cv_rag eval --chat               # the chat measured on eval/conversations.json (CALLS THE LLM; capped by --max-llm-calls)
python -m cv_rag match JOB-ML-01           # the rules behind that shortlist, for every candidate (no LLM; works beside the API)
python -m cv_rag eval --agent              # the agent next to the pipeline (free; --answers adds the rows with an LLM)
python -m cv_rag apikey                    # a key for the HTTP API: printed once, with the line to put in .env
python -m cv_rag api                       # the HTTP API at http://127.0.0.1:8000 (the request shapes: /docs)
python -m cv_rag eval --via-api            # the same questions over HTTP: must equal `eval` (free)
python -m cv_rag eval --cache              # the questions twice through the API's cache: same answers, 0 LLM calls the second time
python -m cv_rag traces                    # what the system did for the last questions (needs CV_RAG_TRACE=jsonl in .env)
python -m cv_rag compare                   # the ablation table (retrieval only, ~1 min)
python -m cv_rag eval --answers            # also generate answers with the LLM (~3 min on CPU)
pytest                                     # 406 offline tests: no models, no network, no .env
make secrets && make up-cache up-db up-app # optional: Redis, PostgreSQL and the API in containers (see below)
python -m cv_rag compare --backend opensearch   # optional: the ladder on OpenSearch (make up-search first)
python -m cv_rag bot                       # optional: a Telegram bot that answers you through the API (see below)
make check                                 # the ladder must still equal eval/baseline.json (`make help` lists the rest)
```

The first run downloads the models once (~3.2 GB, mostly the LLM). `CV_RAG_LLM=none` skips the
LLM (answers become the cited passages); `CV_RAG_LLM=openai` with `OPENAI_BASE_URL`, `OPENAI_API_KEY`
and `OPENAI_MODEL` uses any OpenAI-compatible API (OpenAI, Groq, Ollama…) for fast answers. Put
these in a `.env` file (`cp .env.example .env`; it is git-ignored and loaded automatically) or export
them in the shell; the shell wins. Only the answer-writing step changes: embeddings, reranking and
the indexes stay local either way.

Two things to know when running it:

- **One program per index.** While the demo is open, `ask`, `eval`, `compare` or `index` in another terminal
  stops at once and says which program holds the index. See "Why can only one program open the index?" below.
  `cv` and `candidates` only read the database, so they work beside the demo.
- **The tests cannot cost money or send anything out.** They use fake models, never read `.env`, and a guard
  fails any test that tries to reach the network.

## The pipeline

```
question ─► follow-up? ──┬─ "he / them / the above": MEMORY ─► search only the CVs behind the last answer
                         ├─ "anyone else / other candidates": MEMORY ─► search everyone BUT them, rewritten as below
                         └─ otherwise: REWRITE with the earlier question (LLM, checked; rule fallback)
         ─► read filters from the question (city from the data's own vocabulary, "N+ years")
         ─► route ─┬─ "which candidates …" ─► GRAPH: every candidate linked to the skill / city
                   └─ otherwise ─► HYBRID search (vector ∪ BM25, merged by RRF)
                                   ─► cross-encoder RERANK, keep 3
                                   ─► REFUSE if the best score < −7.5 (not after graph / memory: the people are known)
         ─► grounded prompt (cite [n]) ─► LLM ─► answer   (list questions: the answer is built from the graph hits)

         current-version / city / years filters apply INSIDE both searches, before ranking
```

| Module | One idea |
|---|---|
| `documents.py` | read `.md` (+ front-matter header), `.pdf`, `.docx`, `.txt` |
| `chunking.py` | one chunk per CV section; the embedded text gets a `Name (ID) · headline › section` prefix |
| `index.py` | Chroma (cosine) for meaning, a 40-line BM25 for exact tokens; both carry the chunk's metadata |
| `filters.py` | one `Filters` object → a Chroma `where` clause *and* a Python predicate (same rule, two engines); also the memory scope |
| `query.py` | follow-up rewriting with sanity checks; back-reference detection ("he" vs "them"); city / years extraction |
| `graph.py` | candidate —has_skill→ skill, —lives_in→ city; the router for list questions |
| `retrieval.py` | RRF, cross-encoder reranking, the refusal signal, graph hits |
| `pipeline.py` | `Config` flags + `Pipeline.ask()` = `prepare` → `search` → `answer`; the presets of the ablation ladder |
| `policy.py` | two rules on every path: no selecting people by a protected attribute; no image, hidden link or HTML in an answer |
| `evaluate.py` | Hit@3, Recall@3, MRR, refusal accuracy, stale versions, ms; a saved baseline to compare against |
| `app.py` / `__main__.py` | the Gradio demo and the CLI |
| `services/database.py` | every CV and job post stored whole in one table; strict name lookup; an old version only on request |
| `services/agents/` | the agent: a small graph over `prepare` / `search` / `answer` and the database; the LLM proposes, rules decide |
| `api/` | the HTTP API: a key on every data endpoint, no feature flags in a request, limits, streamed answers, CV files |
| `services/ingestion.py` | the index follows the data folder: only changed text is embedded, the newest CV of a candidate is the current one, and a version is replaced, never changed |
| `services/opensearch/` | OpenSearch as a second engine for finding passages: the same data, the same rules, our own users and certificates |
| `services/tracing.py` | one line per question: route, steps, times, counts, ids; no question and no CV text unless asked for |
| `services/cache.py` | an answer given again only when nothing that could change it has changed; in front of the pipeline, never inside it |

`models.py` loads the three models (and gives every LLM `chat`, `structured` and `stream`), and `settings.py`
is the typed, secret-safe view of the environment.

## Results

`python -m cv_rag compare` on `eval/questions.json` (15 questions: exact, paraphrase, follow-up,
list, version, filter, refuse). K = 3. Each row adds one feature to the row above.
Retrieval only; times are per question on an Intel MacBook (CPU, no GPU).

| config | hit@3 | recall@3 | MRR | refusals | stale | passed | avg ms |
|---|---|---|---|---|---|---|---|
| naive (800-char windows, vector only) | 0.67 | 0.62 | 0.53 | 0/3 | 2 | 6/15 | 100 |
| +sections (chunk per section, name prefix) | 0.83 | 0.69 | 0.58 | 0/3 | 2 | 5/15 | 36 |
| +follow-ups (rewrite + conversation memory) | 0.75 | 0.6 | 0.56 | 0/3 | 2 | 4/15 | 35 |
| +hybrid (BM25 + vector, RRF) | 0.83 | 0.62 | 0.62 | 0/3 | 2 | 4/15 | 34 |
| +rerank (cross-encoder, pool 20 → 3) | 0.92 | 0.78 | 0.79 | 0/3 | 2 | 5/15 | 246 |
| +filters (version, city, years) | 0.92 | 0.81 | 0.88 | 0/3 | **0** | 8/15 | 156 |
| +graph (list questions) | **1.0** | **1.0** | **1.0** | 0/3 | 0 | 12/15 | 124 |
| full (+refusal) | 1.0 | 1.0 | 1.0 | 2/3 | 0 | **14/15** | 237 |

With answers generated by the local Qwen2.5-1.5B (`eval --answers`): **14/15**, refusals **3/3**
(the LLM refuses the in-scope "pilot licence" question on its own), stale 0. Seven of the eight
checked answers contain the expected fact; the exception is "And where did he study?". Only the right
CV is searched, but its Education passage ("Bootcamp graduate, full-stack web development") is hit #2,
a hair behind the Profile line that names his city (−11.06 against −11.00), and the 1.5B model answered
"Jerusalem", which the CV never connects to his studies. All three passages are in the prompt, so a
larger model via `CV_RAG_LLM=openai` is the expected fix for that class of error. The check is a keyword match, so it is lenient: reading the answers
shows the small model also blending two bullet points into one sentence ("Who made a website much faster
to load?"). About 15 s per generated answer on CPU; nine of the 15 questions need one, and the whole run
takes about 3 minutes.

Reading the table:

- **Chunking is the cheapest big win** (+0.16 hit@3, almost 3× faster). Fixed windows cut a job in two and
  separate a skills list from the name it belongs to; one chunk per section with a name prefix fixes both.
  It still passes one question fewer than naive, and that is luck running out, not a regression: an
  800-character window is almost a whole CV here, so three windows happened to cover all three Kafka
  candidates, while three section chunks cover two. A top-3 cannot list a set (see the graph rung).
- **Follow-ups look like a step back here, and that is the honest reading.** Memory restricts "which of
  them knows Kafka?" to the CVs the *previous* answer showed. At this rung the previous answer (vector only,
  K = 3) had missed Tamar Klein, so the follow-up correctly found nobody; the eval counts it as a miss
  because its expected answer assumes the first answer was complete. Memory inherits the first answer's
  mistakes, and only pays off once that answer is right (the graph rung: both follow-ups pass).
- **Hybrid search finds the exact tokens** ("CAND-014", "Kafka") that an embedding blurs, while vectors
  still catch "suggest products to online shoppers" ≈ recommender.
- **Reranking buys precision** (MRR 0.62 → 0.79) and costs ~200 ms: the cross-encoder reads question and
  passage together, which embeddings can't.
- **Filters are the freshness story**: stale 2 → 0 comes from metadata, not from a better model. No
  amount of similarity would have hidden the outdated 2024 CV. The city filter does the same for
  "based in Nazareth": an exact match on the header instead of a similarity guess (all three found
  at this rung).
- **The graph fixes a structural limit**: four people know Kubernetes, and a top-3 can never list four.
  Every retrieval metric reaches 1.0 at this rung.
- **Refusal: 2 of 3.** The two stand-alone unanswerable questions are refused by the cross-encoder gate.
  The third ("which of them has a pilot licence?") is asked *inside* a memory scope, where the gate is
  off by design (the people are known); there, refusing is left to the grounded LLM, which does it
  when answers are generated (the paragraph under the table), but a retrieval-only run can't show that.

## The agent

`python -m cv_rag ask --agent "…"`, or the "Agent" switch in the demo (on by default, except with the local
model, where its routing was not measured). A small LangGraph graph on top of the
pipeline. Every step calls the pipeline's own `prepare`, `search` and `answer`, or the database, so each rule
exists once, and the agent can be compared with the pipeline question by question.

```
question ─► GUARDRAIL ─┬─ a CV is asked for, or a summary / comparison of named candidates
                       │     ─► FETCH the whole CV(s) from the database ─► answer   ("show me": the CV itself, no LLM)
                       ├─ "who fits JOB-…" ─► MATCH: rules rank, the LLM writes the reasons (see "Job matching")
                       └─ everything else ─► RETRIEVE (the pipeline's search; list questions go to the graph)
                                             ─► GRADE ─┬─ good enough ─► answer
                                                       ├─ not good enough, first try ─► REWRITE the words ─► RETRIEVE again
                                                       ├─ still not good enough ─► "I don't know based on the CVs."
                                                       └─ the LLM AND the search say "not about the CVs" ─► out of scope
```

**The LLM proposes, rules decide.** The LLM returns only text or a small JSON object, which is validated.

- A follow-up the word rules miss ("where did that engineer go to university?") may be named by the LLM, which then
  writes it in full; it is used only if it passes the checks of every rewrite (no pronoun left, the earlier topic
  kept, the fairness rule), and it is then never "out of scope".

- A skill it names must exist in the graph, and the word it stands for must be in the question ("k8s" → kubernetes).
- A candidate must be found in the database by id or by name. The LLM never supplies a person or a city.
- A question that names a candidate is never turned into a list.
- A retry fetches with other words, but it is judged against the question that was asked, under the same filters.
- "Out of scope" needs two signs: the LLM's low score and a search that finds nothing relevant.
- When the LLM is missing or its reply is unusable, a rule takes over and the result says so (`fallbacks`).

Measured with `python -m cv_rag eval --agent --answers` (LLM: gpt-4o-mini). Rows 1 and 2 use no LLM.

The 15 questions of the ladder, where the agent must not do worse:

| row | hit@3 | recall@3 | MRR | refusals | stale | passed | avg ms | LLM calls | fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| pipeline, no LLM | 1.0 | 1.0 | 1.0 | 2/3 | 0 | 14/15 | 382 | 0 | |
| agent, no LLM | 1.0 | 1.0 | 1.0 | 2/3 | 0 | 14/15 | 150 | 0 | 0 |
| pipeline + LLM | 1.0 | 1.0 | 1.0 | 3/3 | 0 | 14/15 | 728 | 9 | |
| agent + LLM | 1.0 | 1.0 | 1.0 | 3/3 | 0 | 14/15 | 2131 | 27 | 0 |

The 14 questions of `eval/questions_agent.json`, written before the agent existed, for what the rules miss:

| row | hit@3 | recall@3 | MRR | refusals | stale | passed | avg ms | LLM calls | fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| pipeline, no LLM | 0.91 | 0.63 | 0.86 | 0/3 | 0 | 0/14 | 274 | 0 | |
| agent, no LLM | 0.91 | 0.68 | 0.86 | 0/3 | 0 | 6/14 | 114 | 0 | 0 |
| pipeline + LLM | 0.91 | 0.63 | 0.86 | 2/3 | 0 | 2/14 | 1008 | 11 | |
| **agent + LLM** | **1.0** | 0.95 | 0.95 | **3/3** | 0 | **13/14** | 1733 | 17 | 0 |

Reading the two tables:

- **With no LLM the agent is the pipeline**: the same row on the 15 questions, which is the safety property.
  On the new questions it already passes 6 by rules alone: the three "show me the CV" requests, the summary,
  the comparison (whole CVs from the database, where a top-3 search returned 3 of 5 sections), and a fact
  question about a named candidate that the old router turned into a list.
- **With an LLM it passes 13 of 14, the pipeline 2.** On top of the 6 it passes by rules, the LLM adds the
  four list questions in other words ("who knows k8s?", "Postgres", "People based in Haifa, please", "Give me
  everyone who…") and the out-of-scope question. The two questions the CVs cannot answer (a phone number, and
  a follow-up about Japanese) are refused in both rows with an LLM: they are the pipeline's 2.
- **It costs calls and time**: 1.8 LLM calls per question against 0.6 on the 15 (27 against 9), and about
  2 s per question against 0.7 s. A list or a fetched CV costs one call or none.
- **What still fails.** "Who else worked at Cedar Payments besides Tamar Klein?" finds one of the two people:
  a company is not in the graph, and a top-3 cannot list a set. "And where did he study?" fails for the
  pipeline too: the CV says "bootcamp graduate" and not where, and the model answers "I don't know".
- **What the first measured run changed.** The LLM gave "Who made a website much faster to load?" a scope
  score of 10 out of 100, and the agent turned an answerable question away. So a score alone no longer
  decides: "out of scope" now needs the search to find nothing relevant too. After that fix the two tables
  above were measured again. Where each refusal comes from: the gate for the two stand-alone unanswerable
  questions, the LLM's judgement of the passages for the two follow-ups, the grounded prompt for the phone
  number of a named candidate, and both signs together for the capital of France.

## The chat

A conversation with an agent: `python -m cv_rag chat` in the terminal, the "Chat" switch in the demo (on by default
with an OpenAI-compatible LLM), `POST /api/v1/chat` in the API, and the Telegram bot. It needs `CV_RAG_LLM=openai`
(any OpenAI-compatible server with function calling); with any other LLM the rule agent above still works.

**The agent decides.** It plans, calls its tools as many times as it needs, makes reasonable assumptions and says
them, and asks only when it is stuck. Ask anything: about the candidates, about a job you are hiring for (paste the ad
or describe the role in your own words; the job posts saved in `data/` are never used here), or about anything else.

```
message ─► FAIRNESS RULE (before any LLM call) ─► the agent ─┬─ list_candidates   everyone with a skill / city / years
           (a pasted ad keeps its other lines)                ├─ search_cvs        the CVs (current ones; no job post)
                                                              ├─ read_cv           one whole CV (an older one if asked)
                                                              ├─ match_job         counts every current CV against the
                                                              │                    requirements the agent read from you
                                                              ├─ show_cv           the CV itself ends the turn
                                                              └─ final_answer ─► GUARDS ─► the answer
```

Only harm is guarded against, never the agent's judgment:

| Guard | Why |
|---|---|
| The fairness rule: no choosing or ranking people by age, gender, religion, origin, family status or health, before any call and in every search, list and job requirement (never quoted back) | the CVs do not state these things, and a hiring decision must not rest on them |
| Every candidate an answer names is cited with one of their own passages, whatever the kind of answer; one more round if not, then a visible warning | otherwise the LLM can invent experience |
| Answers sanitized: no images, no live links that no CV holds | a CV can hide an instruction to send data out |
| Outdated CVs never in a search, a list or a ranking | an old CV's facts are not today's |
| At most 9 LLM calls a turn (8 rounds, 1 retry); one tool call at a time | cost; the API reserves and settles them |
| General-knowledge answers marked on the first line ("Not from the CVs: general knowledge." or "Partly general knowledge…") | you asked for it |

A ranking always ends with one cited line of what was counted ("Counted from the CVs for Backend Engineer (in Tel
Aviv, Haifa; 3+ years; must have go, postgresql; …)"), so the agent's assumptions are visible even when it does not
spell them out. The conversation is remembered: your questions, its answers, and the passages behind the last one
("say that shorter", "the second one", "why is Ahmad third?").

Measured with gpt-4o-mini on `eval/conversations.json` (10 conversations, 27 turns, the demo conversation first):
**23 of 27**, your demo conversation 5 of 5 (76 LLM calls, 2.6 cents; measured again in phase 11, after the review
fixes: 22 of 27 before them). Phase 10's version, which had rules on the agent's judgment, passed 25 of 26: the freer
agent still adds requirements you did not state (SQL to a Python job), reads "her earlier jobs" as her older CV, and
once labelled a cited answer "partly general". Each failed turn can be opened in Langfuse (below) to read what the
agent saw. Details and options: `docs/walkthrough/phase-10.md`.

## The HTTP API

`python -m cv_rag api` serves the same pipeline and the same agent to other programs, on this machine only.
The page `/docs` shows the shape of every request.

| Endpoint | What it gives |
|---|---|
| `GET /health` | `{"status": "ok"}`. The only endpoint without a key. |
| `GET /api/v1/health` | chunks, graph size, documents, the LLM's name, the index fingerprint, LLM calls used today |
| `POST /api/v1/search` | the passages for a question. No LLM call, so it is free and works when the LLM is down. |
| `POST /api/v1/ask` | the answer and its passages: the `Result` of `Pipeline.ask`, as JSON |
| `POST /api/v1/stream` | the same answer while it is being written (server-sent events) |
| `POST /api/v1/ask-agentic` | the agent's answer, with the steps it took |
| `POST /api/v1/chat` | one turn of the chat: `{question (up to 8,000 characters), turns: [{question, answer, cited}]}`; never cached; up to 9 LLM calls reserved; 503 unless the LLM is OpenAI-compatible |
| `GET /api/v1/candidates` | everyone in the database |
| `GET /api/v1/cvs/{id}` and `…/file` | one whole CV as data (`?version=2023` for the older one), and its original file |
| `GET /api/v1/jobs/{id}` | one job post |

```bash
python -m cv_rag apikey          # prints a key once, and the line CV_RAG_API_KEY_HASHES=… to put in .env
python -m cv_rag api             # http://127.0.0.1:8000
curl -H "X-API-Key: <the key>" -H "content-type: application/json" \
     -d '{"question": "What does Tamar Klein mainly program in?"}' http://127.0.0.1:8000/api/v1/ask
```

The rules it keeps:

- **A key for everything but `/health`.** Only the SHA-256 of a key is stored, so the settings file cannot be
  used to call the API. A request's key is hashed and compared with every stored hash in constant time.
  It is checked before one byte of the body is read, so a caller without a key learns nothing, not even
  whether its JSON was well formed.
- **No feature flags in a request.** A body may hold `question`, `history`, `previous` and `generate`. Any
  other field is refused (422), so a caller cannot switch off the version filter, the fairness rule or the
  refusal gate.
- **Nothing is decided in the API.** Every answer comes from `Pipeline.ask` or `AgenticRAG.ask`.
  `python -m cv_rag eval --via-api` asks the question sets over HTTP and fails if anything differs from the
  direct run.
- **Limits.** 120 requests a minute per key. 500 LLM calls a day for the whole API: a request reserves the
  most calls its path can make (2 for the pipeline, 6 for the agent) before it starts, and what it did not
  use goes back. Two pipeline calls at a time; up to eight more wait, for 30 seconds at most, and a ninth
  gets 503 at once. A body of at most 32 KB, whose length must be stated.
- **The stream** sends `meta` (what was searched and found), then `text`, then `done` (the full result).
  Every `text` is the whole answer so far, already cleaned by the same rule as every other answer, so a
  reader replaces what it shows and never sees a piece the rule has not seen. The key, the limits and the
  search run before the first byte, so their failures are ordinary HTTP errors. A slot is held only while
  the next piece is produced, never while it is sent: a client that reads slowly, or leaves, holds nothing.
- **Errors say little.** Every error is one of a few fixed sentences with a request id. The text of an
  exception stays on the server. Every response says `Cache-Control: no-store`.
- **The API is the one program that has the index open.** While it runs, `ask`, `eval` and the demo are
  refused; `cv` and `candidates` still work. With `CV_RAG_API_URL` (and `CV_RAG_DEMO_API_KEY`) set, the demo
  becomes a client of the API: it opens no index and no model, and the answer appears while it is written.

Measured:

| Check | Result |
|---|---|
| `eval --via-api` on the 15 questions | every quality column and every question equal to `eval`: 14/15 |
| `eval --via-api` on the agent's 14 questions | equal to the pipeline's row as well |
| One real streamed answer (gpt-4o-mini) | 10 `text` events; first byte after 1.8 s, finished after 3.9 s; 1 LLM call |
| "who knows k8s?" through `/api/v1/ask-agentic` | the 4 people, 1 LLM call, no fallback |
| A second program on the index while the API runs | refused at once, with the name of the process that holds it |

## Keeping the index up to date

```bash
python -m cv_rag ingest          # after adding, changing or removing a file in data/
```

```
✓ version 4 · 26 documents: 1 added, 0 changed, 0 removed, 25 unchanged
  2 chunks embedded, 152 reused · graph: 102 nodes · 26 documents in the database
  added: candidates/cand-777.md
  deleted the old version(s) 3: nobody reads them any more
```

- **Only what changed is embedded.** A chunk whose text is the same as before, made by the same model, gets
  its old vector. Everything else about it, its metadata included, is written fresh.
- **An index is never changed, it is replaced.** Each run builds `index/versions/<n>/` beside the old one,
  marks it complete as the last step, and only then names it in `index/CURRENT`. A reader sees the old index
  or the new one, never half of each. `index` is the same build with nothing reused.
- **It works while the API runs.** Each version has its own folder and so its own lock. The API moves to the
  new version between two questions; a question that is running finishes on the version it started with.
- **A removed CV is really gone.** An old version is deleted as soon as no program reads it, because it
  still holds the text of everything that was removed since. Only older versions are ever deleted, so a
  version that is being built is safe.
- **The newest CV wins by itself.** Of several CVs of one candidate, the one with the newest `updated` date
  is current and the others are hidden. A CV marked `status: superseded` by hand stays so. If the dates
  cannot rank them, the run stops and says which files: a guess would put an outdated CV in front of HR.
- **Nothing is loaded silently.** A document is a `.md`, `.txt`, `.pdf` or `.docx` file under
  `data/candidates/` or `data/jobs/`. A file anywhere else, a link, a file that cannot be read, a CV with no
  `candidate_id`, a status that is not `current` or `superseded`, or two documents with the same id stop the
  run with a message that names the file. An empty or missing folder never replaces a good index. A PDF or DOCX gets its header
  from a small `.meta` file beside it, never from its own text.

Measured on a copy of the data, with the real embedding model:

| | chunks embedded | chunks reused | time |
|---|---|---|---|
| the first build | 152 | 0 | 10.4 s |
| a second run, nothing changed | 0 | nothing built | 0.01 s |
| one CV edited | 3 | 149 | 0.8 s |
| one CV added, while a server was answering | 2 | 152 | the server answered from the new version at its next question |
| both hand-written `status: superseded` lines deleted | 0 | 152 | the ladder still equals the baseline, with no outdated CV |

## Tracing and the cache

Both are off until you switch them on in `.env`, and neither changes an answer.

**Tracing** (`CV_RAG_TRACE=jsonl`) writes one line per question to `traces/<date>.jsonl`: which route it
took, the agent's steps and how long each took, how many searches and LLM calls, every fallback, what was
found, and whether the answer came from the cache. The API, `python -m cv_rag ask` and the demo all write it.

```bash
python -m cv_rag traces          # the last 20 questions, as a table
```

```
time (UTC)  where      route   steps                                              LLM calls  outcome                  ms   cache  found
20:23:29    cli agent  graph   guardrail → retrieve #1 → grade → generate_answer  0          answered                 284  off    cand-003, cand-004, cand-009, cand-011
20:23:41    cli agent  cv      guardrail → fetch_cv                               0          answered                 37   off    cand-004
20:23:54    cli agent  hybrid  guardrail → retrieve #1 → grade → refuse           0          refused (low_relevance)  600  off    —
```

What HR asks about a candidate is personal data, like the CV itself. So a line is built by one function from
a fixed list of fields, and by default none of them is text a person wrote: ids, section names, scores,
times, counts and fixed words. The agent's full step lines are left out, because "search again with …"
repeats the question in other words. `CV_RAG_TRACE_CONTENT=full` adds the question, the searched query and
the answer: a choice for a machine whose traces only you read. A doc id is written only when it looks like an
id, and a section name only when it is a usual heading. The files can be read by their owner only. `POST /api/v1/feedback` marks an answer right or wrong, by the id every answer
carries in its `X-Request-ID` header.

**The cache** (`CV_RAG_CACHE=memory`) lives in the API. A question that was answered before is answered again
with no search and no LLM call. Two requests share an answer only if everything that can change it is the
same: the question, the earlier questions, the previous doc ids, pipeline or agent, every `Config` field, the
LLM and its address, every prompt, the fingerprints of the index and of the database, and a hash of this
package's own code. An error is never stored, nor an answer for which anything had to stand in for the LLM.

Measured with `python -m cv_rag eval --cache`: the 15 questions through the API twice (LLM: gpt-4o-mini).

| | pass | from the cache | LLM calls | passed | wall-clock | per question |
|---|---|---|---|---|---|---|
| pipeline (`/ask`) | cold | 0 | 9 | 14/15 | 14.6 s | 972 ms |
| | warm | 15 | 0 | 14/15 | 0.04 s | 3 ms |
| agent (`/ask-agentic`) | cold | 0 | 27 | 14/15 | 32.2 s | 2146 ms |
| | warm | 15 | 0 | 14/15 | 0.06 s | 4 ms |

The warm answers are identical to the cold ones in every field but the times. With no LLM the same check
passes on both question files, for the pipeline and for the agent. The cache helps only when the same
question comes again, word for word, with the same conversation before it: it is a saving for a dashboard or
a script that repeats itself, not for a person who asks something new each time.

## Langfuse: every question as a timeline

The trace file says how long each step took. [Langfuse](https://langfuse.com) shows the question as it ran:
every step, tool call and LLM call in order, nested, each with its time, and each LLM call with its model, its
tokens and its cost. It runs on this machine, in containers.

```bash
make secrets && make up-trace      # six containers, about two minutes; the page: http://127.0.0.1:3000 (login in the output of make secrets)
# in .env:
CV_RAG_TRACE=langfuse              # or jsonl,langfuse for both
CV_RAG_LANGFUSE_PUBLIC_KEY_FILE=secrets/langfuse/public_key
CV_RAG_LANGFUSE_SECRET_KEY_FILE=secrets/langfuse/secret_key
```

One question through the agent, as Langfuse holds it (read back over its API):

```
agent                  927 ms      route hybrid · 3 hits · index version 4
  prepare                1 ms
  guardrail             55 ms
  retrieve             860 ms
    search             860 ms
  grade_documents        0 ms
  generate_answer        0 ms
    answer               0 ms
```

With an LLM, each call is one more line inside the step that made it. One real chat turn with gpt-4o-mini
("i have a backend engineer role and i want you to help me find best candidates for it"):

```
chat                 13470 ms     4 LLM calls · $0.0016 · session 49486bc9…
  think               1790 ms
    llm.chat_tools    1790 ms     1,721 tokens in · 35 out
  act                  551 ms
    search_cvs         551 ms     (prepare and search inside it)
  think               2432 ms
    llm.chat_tools    2432 ms     1,889 in (1,664 from the cache) · 124 out
  act                    8 ms
    match_job            8 ms
  think               4212 ms
    llm.chat_tools    4212 ms     3,826 in (1,920 from the cache) · 243 out
  act, finish            1 ms     the answer named a candidate without a citation: sent back once
  think               4465 ms
    llm.chat_tools    4465 ms     4,207 in (3,968 from the cache) · 249 out
  act, finish            1 ms
```

The turns of one conversation are one session. A thumb on an answer in the demo, or `POST /api/v1/feedback`,
is a score on that answer's trace. `eval --chat` with tracing on leaves a trace for every turn, with its pass
or fail as a score, so a turn that failed can be opened and read.

How it is built, and why:

- **A timeline per question** (`cv_rag/timeline.py`). The pipeline's steps, the graph nodes, the chat's tools
  and the OpenAI client each report what they did, with a start and an end, to the timeline of the running
  question. It is held in a context variable, so no function between them needs a new argument. With tracing
  off there is no timeline, and nothing is reported or different.
- **No SDK and no callback.** Langfuse v4 takes traces as OpenTelemetry. The JSON is built here by one
  function and sent with plain `urllib`, as the OpenAI and Telegram clients are. A LangChain or Langfuse
  callback records whole prompts on its own; this sends what that one function was given, and nothing else.
- **By default no text of a person.** The trace holds what the trace line holds (ids, section names, scores,
  times, counts, fixed words) plus step names, the model's name and token counts. A test sends every question
  of every question file through all five API paths and looks for a question, a name, a CV sentence or a key
  in everything that left: none.
- **Full content only to this machine.** `CV_RAG_TRACE_CONTENT=full` also sends the question, every prompt,
  each tool's arguments and result, and the answer: what you need to see why the chat agent chose what it
  chose. The tracer then refuses to start unless Langfuse's address is this machine. It follows no redirect
  and uses no proxy.
- **Never in the way.** A trace goes on a short queue and is sent from a thread of its own: 3 s at most, no
  second try, and nothing for 30 s after a failure. With Langfuse stopped, every question is answered as
  before, the API's health says "degraded" for tracing, and one line is logged.
- **A trace with content is deleted with its index version.** Langfuse keeps what it gets for ever (its own
  "delete after N days" is in the paid edition). So the id of every trace with content is written down, per
  index version, before the trace is sent, and when that version is pruned its traces are deleted from
  Langfuse, as its rows are from PostgreSQL. They are asked for a second time at a later pass: a trace can
  still be on its way when the first request is made. `python -m cv_rag traces --forget` deletes them all now;
  `make trace-wipe` deletes everything Langfuse holds.
- **A delete in Langfuse is not a delete on its disk.** Measured: after its own delete, the text of a trace
  was hidden from every query but still in ClickHouse's files, and the raw copy of the upload was still in
  its file store, with no end date. Two small loops in the containers fix that
  (`docker/langfuse-sweep-rows.sh`, `docker/langfuse-sweep-files.sh`): one has ClickHouse rewrite a table
  without its hidden rows, one removes each raw upload once it is ten minutes old. The check asks ClickHouse
  itself for the rows it still has, the hidden ones included: its columns are compressed, so looking for a
  sentence in its files can miss a sentence that is there.
- **The stack, made small.** Langfuse's own compose file opens three ports to the whole network and asks for
  16 GB. Here only the page has a port, on 127.0.0.1; the four stores and the worker are on a network with no
  way out. The page's container needs the ordinary network for its port: its usage statistics are off, and
  the addresses it would call point at nothing (a list of names, not a wall).
  Passwords are in files, read by each container at its start: none is in `compose.yml` or in a `docker
  inspect`. The worker starts after the page's container, which makes the tables: started first, it could
  not store its price list, and no call had a cost.

Measured:

| Check | Result |
|---|---|
| The stack on this machine (Docker has 7.6 GB) | six containers healthy in about 2 minutes (2 min 2 s the first time, 2 min 10 s after a stop); 1.7 to 1.8 GB in use at rest, 3.0 GB after the 27 traced chat turns, limits of 5.4 GB in all |
| A question through the real client code to the real Langfuse | 5 nested observations; the LLM call with its model, 101 tokens in (3 from the cache), 7 out, and a cost; the session; a score |
| Everything sent, ids mode, 32 questions × 5 paths | no question, no name, no CV sentence, no key; every LLM call that was made was reported |
| A deleted trace, on Langfuse's disks | hidden from its page 9 s after the delete; its rows out of ClickHouse's files in use after 29 s, and no replaced file with rows left after 2 min (once, with the machine busy: 102 s and 155 s); the raw upload gone from MinIO 13 min after it arrived; never in PostgreSQL |
| Langfuse's page stopped, two real questions | both real questions answered as before, their lines written to the trace file, one line logged each ("a trace could not be sent to Langfuse (… URLError): nothing is sent for 30 s; questions are still answered") |
| `make check`, `eval --via-api`, the rule agent with no LLM | equal to before |
| Real calls to gpt-4o-mini, as Langfuse counted them | a streamed answer and a plain one: 175 tokens in, 10 out, $0.00003 each; the rule agent, 2 calls: $0.00018; a chat of two turns, 7 calls, one session: $0.0027 |
| The 27 conversation turns, traced with content and scored | 27 traces in 10 sessions, 76 LLM calls, 220,113 tokens in (159,488 from the cache), 8,743 out: $0.026 in all; 27 scores (23 passed, 4 failed); the dearest turn $0.0022 with 8 calls |

## OpenSearch as a second search engine

One setting changes where the first step of a search happens, finding the 20 candidate passages:

| Part | `CV_RAG_SEARCH=local` (the default) | `CV_RAG_SEARCH=opensearch` |
|---|---|---|
| Search by meaning | Chroma, in this program | OpenSearch (Lucene HNSW, cosine) |
| Search by keywords | BM25 in memory | OpenSearch's BM25, same k1 and b, same word cutting |
| Everything after: merging, reranking, refusal, graph, agent | Python | the same Python |

```bash
make secrets && make up-search                      # OpenSearch on https://127.0.0.1:9200, about 1.1 GB of memory
python -m cv_rag ingest                             # with CV_RAG_OPENSEARCH_URL set, it fills OpenSearch as well
python -m cv_rag compare --backend opensearch       # the whole ladder on OpenSearch
```

- **The same data.** OpenSearch gets the same chunks, metadata and the very vectors Chroma has: nothing is
  embedded twice. One OpenSearch index per chunking and per index version, so a reader always searches its own
  version.
- **The same rules.** The version, city and years filters are written a third way (`Filters.to_opensearch`)
  and applied inside both of OpenSearch's searches. Every hit is checked once more against the rule before it
  is used, so an outdated CV cannot come back. A test checks that the three forms agree on every chunk.
- **Security on, nothing from the demo.** The image's demo set-up is switched off: it ships users whose
  passwords equal their names. `make secrets` makes our own certificate authority (its key is deleted once it
  has signed), the node's certificate, and two users: `admin` and `cv_rag`, who may touch only its own indexes.
  TLS is checked against our authority.
- **No silent fallback.** If OpenSearch is down, a question fails with a clear message (503 in the API): it is
  never quietly answered by the other engine. `ingest` still works: it builds the new version, says that
  OpenSearch was not filled, and fills it at the next run, so removing a CV never waits for OpenSearch.
- **Only indexes cv_rag built are used**: each carries a mark of its layout, and OpenSearch may not create a
  `cv_rag-*` index by itself. An error never carries a passage or a question.

Measured on the 15 questions:

| Check | Result |
|---|---|
| The ladder on OpenSearch | equal to the saved baseline in every quality column, on every rung |
| Search by meaning, top 20, 30 searches | equal to an exact search, as Chroma is |
| Search by keywords, top 20, 60 searches | the same passages in 56; in 4, two passages at ranks 20 and 21 swap |
| Word cutting, all 152 passages | identical to `tokenize` |
| The agent's rows, both question sets | identical on both engines; 209 against 154 ms a question |
| The API container on OpenSearch | equal to the pipeline here on both question sets |

Two things the measurements taught:

- **OpenSearch first missed passages that an exact search finds**: for 6 of 30 searches its top 20 differed,
  and four rungs of the ladder scored differently. Lucene's HNSW keeps only as many candidates as it is asked
  for (20). With 50 or more it is exact here; it now keeps 100.
- **The keyword swaps are near-ties**: Lucene stores a passage's length in one byte, which rounds it, and the
  swapped passages score within 0.5 to 1.5% of each other here. No rung changes because of it.

## Job matching

"Who fits JOB-ML-01?" (or "match", "shortlist", "best candidates for", with one job id) is a route of its own in
the agent. The rules read the job post, count and rank; the LLM, when there is one, only reads what the rules
cannot and writes one reason per candidate.

```bash
python -m cv_rag ask --agent "Who fits JOB-ML-01?"     # the shortlist: five candidates, a reason each, with citations
python -m cv_rag match JOB-ML-01                       # the counting behind it, for all 20 (no LLM, no index lock)
```

| Step | Who does it | How |
|---|---|---|
| Read the post | rules | "Location:" gives the place, the cities of it that are in the CVs, and whether remote work is allowed (a place where no candidate lives is met by nobody); "5+ years" or "at least 5 years" the minimum, never an age; each line under a requirements heading becomes groups: a line that says "or" is one group ("Power BI or Tableau"), any other is cut at commas and "and" ("Python and PyTorch" is two). A skill must be one of the graph's (from the CVs' Skills sections); "go", "react" or "excel" counts only when written as a name. A line that names age, gender or another protected attribute is not used |
| A line the rules cannot read ("MLOps", "Payments domain") | the LLM proposes, rules decide | one call per post; a skill is kept only if the CVs name it and the word it stands for is in that line. Without an LLM the answer says "not checkable", never guesses |
| Count and rank | rules, no LLM | first everyone who meets the place, the years and every must-have the rules read; then more must-haves, more nice-to-haves, living in the named city (for a post that allows remote work), candidate id |
| Write | the LLM, checked by rules | one call reads the whole CVs of the five best and writes a reason each. The order is never the LLM's; a reason is kept only if every passage it cites is that candidate's own. Otherwise the rules' line stands in, and the fallback is counted |

A post can also be named by its title, followed by a word such as "role" or "position": "who is best fit for the
backend engineer role?" is JOB-BE-02 ("back-end" and "ML" are read too), when exactly one post fits and the question
asks who fits it ("What does the backend engineer role require?" is not a match, and neither is "Which backend
engineer would fit a startup?"). "Is there anyone else?" after a shortlist gives ranks 6 to 10, then 11 to 15;
"anyone besides Tamar Klein" leaves her out.

Without an LLM the answer is the coverage itself: what each candidate has, with the passage that names it, and
what they lack. The question can narrow it: "Does Tamar Klein fit JOB-DA-03?" ranks her alone, "Who in Tel Aviv
fits JOB-ML-01?" only the people there, and "Which of them fits JOB-BE-02?" after a list only those people. "Show me
her CV" after a shortlist fetches the first one's CV. A question that names no job id is never a match, whatever
was asked before.

Measured on `eval/questions_jobs.json`, one question per post, whose expected first three, in order, were
decided by hand from the CVs before the code existed:

| Row | Passed | LLM calls | Fallbacks | ms a question |
|---|---|---|---|---|
| the plain pipeline (it has no match route) | 0/3 | 0 | — | 385 |
| the agent, no LLM | 3/3 | 0 | 0 | 9 |
| the agent with gpt-4o-mini | 3/3, all 15 reasons kept, with citations | 5 for the 3 | 0 | 5,100 to 8,300 |

Two things the paid runs taught, both fixed before the last run:

- **gpt-4o-mini often wrote its reasons with no citation** when asked for `[n]` in the text: in two of the
  first three runs the rules turned away all ten reasons for two of the posts (in the run that recorded why:
  none had a citation). Citations are now a field of the JSON reply (`"cites": [3, 4]`), checked the same way.
- **One reason said a candidate "lacks Python"** although her CV has it. The model had been given the
  requirement groups, not what each person has. It now gets exactly what the rules found ("Has: …", "Lacks: …"),
  and the reason came out right.

Limits, stated plainly: the years are the CV's total years ("3+ years of backend experience" is checked as 3+
years); the LLM read "MLOps" as MLflow only, which does not take anyone off the list but shows in the reasons.

**Changed in phase 10**: a skill a CV names only as being learned ("Go (learning)", "started learning Go",
"basic SQL") no longer counts (`matching.only_learning`). Lior Peretz was third for JOB-BE-02; now only Tamar Klein
and Fadi Khalil meet it, and Ahmad Nasser is third ("missing: lives in Nazareth"). The expected order in
`eval/questions_jobs.json` was changed on purpose. List questions still show such a CV, with the words it uses. In
the chat (above), a job can also be any job you describe, not only a saved post.

## A Telegram bot

```bash
python -m cv_rag api                       # the bot asks the API: it never opens the index
python -m cv_rag bot                       # then this, in a second terminal
```

It needs four lines in `.env`: `CV_RAG_TELEGRAM_TOKEN_FILE` (a file that holds the token @BotFather gives you,
never the token itself), `CV_RAG_TELEGRAM_USERS` (your Telegram user id; several, separated by commas),
`CV_RAG_API_URL`, and `CV_RAG_TELEGRAM_API_KEY` (a key of its own from `python -m cv_rag apikey`, whose hash goes
into `CV_RAG_API_KEY_HASHES`).

- **It answers only the listed users, only in a private chat.** Anyone else, a group, a channel or an edited
  message gets nothing at all, not even "not allowed": that would tell a stranger the bot answers somebody.
  With the list empty it does not start.
- **Plain text**: nothing in an answer is read as formatting, link previews are off, and the passages an answer
  cites are listed under it. At most one Telegram message (4,000 characters), cut at a line.
- **It is the chat** (phase 10): it asks `/api/v1/chat`, so any question works, and it keeps each chat's turns
  (the question, the API's answer, the passages behind it) in memory, so follow-ups work. `/new` starts again. The
  API needs an OpenAI-compatible LLM for it; a message can be up to 4,000 characters (a pasted job ad).
- **The token** is in every address Telegram is called at, so no address is ever logged or put in an error:
  a failure is named by its type and Telegram's error code. A user only ever gets one of a few fixed sentences.
- **No new package**: Telegram's Bot API is called with Python's own HTTP client, by long polling, so no server
  of ours is reachable from outside.
- **Off unless you start it.** Every question and every answer passes through Telegram's servers.

It was built and tested offline, with a fake Telegram: 15 tests, among them a stranger, a group and a bot
getting no reply, no token in any log or error, a follow-up keeping its memory, and an address hidden in an
answer staying dead. Telegram links even a bare domain ("evil.com/x"), so the bot defangs any address or domain
that no retrieved passage contains. A reply Telegram refuses for a moment is sent again. It has not yet talked to
the real Telegram: that needs your bot's token.

## Running it in containers

Optional, and each piece on its own. Every port is published on this machine only (127.0.0.1).

```bash
make secrets       # the passwords, once: secrets/ (git-ignored, a folder only you can open)
make up-cache      # Redis: the answer cache survives a restart of the API      (CV_RAG_CACHE=redis)
make up-db         # PostgreSQL: the CV database                                 (CV_RAG_DATABASE_URL=…)
make up-app        # the API in its own container, at http://127.0.0.1:8000
make up-trace      # Langfuse: every question as a timeline, at http://127.0.0.1:3000  (CV_RAG_TRACE=langfuse; see above)
make integration   # the tests against the real Redis and PostgreSQL
make down          # stop them; their data stays          (make down-all: and delete it)
python -m cv_rag outside-db                 # the indexes with rows in PostgreSQL (--forget <id>: one that no longer exists)
```

`make secrets` prints the lines to put in `.env` so that the programs on this machine use Redis and
PostgreSQL. The API container gets its own settings from `compose.yml`.

| Container | Image | Memory, measured | Limit |
|---|---|---|---|
| the API | `cv_rag-api:local`, built here, 2.79 GB | 689 MB | 2 GB |
| Redis | `redis:7.4-alpine` | 8.5 MB | 128 MB |
| PostgreSQL | `postgres:16-alpine` | 62 MB | 256 MB |
| OpenSearch | `opensearchproject/opensearch:2.19.3` | 1.1 GB | 1.5 GB |

- **No password is written anywhere it could be read back.** Redis reads its password from a config file and
  PostgreSQL from a file, both mounted as compose secrets. cv_rag reads them through
  `CV_RAG_REDIS_PASSWORD_FILE` and `CV_RAG_DATABASE_PASSWORD_FILE`. They are in no image, no `compose.yml`, no
  command line. One thing is stated plainly: the API container gets `.env` as its environment, so whoever can
  run `docker inspect` on this machine can read the keys in it.
- **The image holds no CV and no secret**: `.dockerignore` lets in only the package and the requirement files.
  It has the same pinned versions as this machine (CPU torch 2.2.2), the two small models inside, no Gradio,
  and runs as a user without root rights. It never runs the local 3 GB model: the LLM is a hosted one or none.
- **The container builds its own index** from `data/` (mounted read-only) into a volume when it starts; nothing
  is embedded when nothing changed. `make ingest-app` picks up new files while it runs. It never opens the
  index on this machine, so it and your demo never lock each other out.
- **Redis is an extra.** A call waits at most 0.25 s and is never retried; a failure, or an answer slower than
  that, leaves Redis alone for 30 s.
  Measured in the container: with Redis up, a repeated question took 7 to 11 ms; with Redis stopped, the API
  started, said "degraded" in its health, and answered in 0.24 to 0.74 s, as fast as with no cache.
- **PostgreSQL holds versions, like the index.** Each row carries the id of its index folder and its version,
  so search and "show me her CV" always answer from the same set of CVs, and the API's index and this
  machine's can share one PostgreSQL. The rows of an old version go with its folder, and PostgreSQL then
  rewrites the table so that the removed text is not left in its files. PostgreSQL does not sample the
  personal columns for its planner: in a first test its samples still held the name of a removed CV. A copied
  index folder is a new index, with rows of its own. Rows of an index that no longer exists stay until
  `python -m cv_rag outside-db --forget <id>`. The role in `CV_RAG_DATABASE_URL` should own the table.

Measured:

| Check | Result |
|---|---|
| `make check` and `eval --via-api` with the CVs in PostgreSQL | equal to the baseline, and to SQLite, on both question files |
| PostgreSQL against SQLite, all 25 documents | the same rows, field by field (an integration test) |
| A removed CV, with the CVs in PostgreSQL | no row and no table file holds it after `ingest`. Its write-ahead log still does, until PostgreSQL recycles it |
| `eval --cache` with Redis, run twice as two programs | the second program found all 15 answers in Redis without searching |
| The container with its CVs in PostgreSQL and its cache in Redis | equal to the pipeline here on both question sets |
| The 15 and the 14 questions to the container, over HTTP | every question equal to the pipeline here, relevance scores included |
| The container with gpt-4o-mini | a streamed answer in 31 pieces (first byte 2.4 s, done 6.4 s); "who knows k8s?" through the agent, 1 call |

## Design decisions (the "why" behind each step)

**Why one chunk per section, with a name prefix, instead of fixed-size windows?** A CV already has
units (Summary, Skills, Experience, Education). Cutting at 800 characters splits a job in the middle
and, worse, the chunk "Go, PostgreSQL, Kafka, Kubernetes" doesn't say whose skills these are. The
embedded and keyword-indexed text is `Tamar Klein (CAND-009) · Backend Engineer › Skills` + the chunk;
the text shown to the user and the LLM stays clean. The cross-encoder scores that same prefixed
text: without it, "What does Tamar Klein mainly program in?" against the bare skills list scores −11.3,
below the refusal line; with the prefix the same passage scores +0.6, and the question's best passage +1.9.

**Why write BM25 by hand?** It's 40 lines, so the tokenizer can be seen and tuned: `cand-004` and
`power-bi` stay single tokens, and the IDF makes a rare name count more than "experience". The
reranker and the embeddings are off-the-shelf models; the thing worth owning is the keyword path.

**Why RRF rather than mixing scores?** Cosine similarities (0–1) and BM25 scores (unbounded) are not
on the same scale. Reciprocal rank fusion only uses ranks: `Σ 1/(60 + rank)`. A chunk near the top
of both lists wins; a chunk only one engine found still gets in. k = 60 is the usual constant; the
ordering is not sensitive to it here.

**Why does the cross-encoder both rerank and decide refusals?** It is the most accurate judge in the
system, and its logit is a calibrated-enough relevance signal: the best passage for every answerable
question scored between −6.9 and +7.3; the best passage for "pilot licence" and "worked at Google"
scored −10.9 and −8.4. A single threshold at **−7.5** sits in the gap: 0.6 below the lowest answerable
score and 0.9 above the highest unanswerable one. Cosine
similarity could not: the two unanswerable questions score 0.33 and 0.41, inside the range of the
answerable ones (0.33 to 0.69). The threshold was chosen by printing the scores on the eval set first,
then picking the line, not by guessing.

**Why does "the above" work without an LLM?** Conversation memory is the list of `doc_id`s behind the
last answer, kept by the caller (a `gr.State` in the app; the CLI and the eval replay the earlier
question to get it). When the next question points back, it becomes a filter: a **singular** word (he,
she, his, which one) scopes the search to the previous top-ranked CV, the one person the answer was
about; a **plural** word (them, these, the above, of them) scopes it to every CV the answer showed. The
question is then searched as written, inside that scope: the pronoun no longer needs resolving, so no
rewrite, no LLM call, and the graph route respects the scope too ("which of these candidates know
Kafka?" is an intersection; "which of them knows Kafka?" is not worded as a list, so it runs as a
hybrid search inside the scope). This came out of a failure: "And where did he study?" after "Who made
a website faster to load?" was first sent to Qwen 1.5B for rewriting, which produced *"Where did he
study?"* (pronoun intact, rejected by the sanity check), then to the rule fallback, whose best passage
scored −9.8 (from another CV; the right CV's best was −10.0) and was refused. With the scope set to
Eitan's CV, all three hits come from it, and his Education section is hit #2.

**Why does "is there anyone else?" leave people out?** It came from a real conversation in the demo: after
"who is best fit for backend engineer role and why?", the follow-up "is there anyone else?" was answered "out of
scope". A word-list rule had decided it was not a follow-up (four words, no "he" or "them"), so it was searched as
typed, found nothing, and the agent's LLM, asked only whether it was about the candidates, scored it low. And the
memory could only narrow a search to the previous people, never leave them out. Now:

- "Besides them", "other than those" always leave the previous people out. "Anyone else", "who else", "the other
  candidates", "a different person" do so when the question asks nothing new: "is there anyone else?" continues
  the earlier request, "Is there anyone else who knows Kafka?" is a new one and leaves nobody out. "Anything
  else?", "what else does she know?" and "mentoring other engineers" ask for more, not for other people.
- Such a question is a follow-up, rewritten with the earlier question (keeping its city and years), and every CV of
  the people already shown is left out by the filter rule itself (`Filters.exclude`, in Chroma, the keyword index
  and OpenSearch alike), an older CV of theirs too. After a shortlist, it continues the ranking: ranks 6 to 10, then
  11 to 15. When everyone with the skill was already shown, the answer says nothing was found.
- In the agent, the LLM may also say that a question the rules do not catch continues the earlier one, and write it
  in full. The rules accept that only when the LLM also judged it in scope, it passes the checks every rewrite
  passes, and it adds no word that neither question said: so it cannot bring in a city, a skill or a job post.
  Then it is never "out of scope".

**Why is the refusal gate off inside a scope?** The gate exists to stop the model answering from
unrelated text. Inside a scope the passages are about the right person by construction; the
cross-encoder still gives "where did he study" vs "Bootcamp graduate, full-stack web development" a
score of −11.1, which says more about MiniLM's vocabulary than about relevance. So, as on the graph
route, structure is trusted and refusing is left to the grounded prompt. The eval has a question for
exactly this ("which of them has a pilot licence?"): Qwen refuses it. The cost is visible in the table
(refusals 2/3 in retrieval-only mode) rather than hidden.

**Why are the filters inside retrieval and not in the prompt?** "Ignore outdated CVs" in a system
prompt is a request; a `where` clause is a guarantee. An old version that never enters the pool of 20
can't be quoted by the model, however the question is worded. The filter values come from metadata
(the `status` header marks a superseded CV) and from the question's own words (city, years), read by
rules. Chroma evaluates the clause itself, and the same `Filters` object produces the Python predicate
for BM25, so the two engines can't disagree. One limit to know: the loader gives a document with no
`status` header the value `current`, so an old version is hidden only when its header says
`superseded`. Marking it is still a manual step.

**Why a graph for "which candidates …"?** A similarity search returns the K most similar chunks, and
K is fixed before anyone knows how many answers exist. The graph is built at index time from the
CVs' own Skills sections (the vocabulary comes from the data, not a hardcoded list) and the location
header. A list question that names a graph entity returns every connected candidate, each shown by
its best chunk; two entities give the intersection. Everything else goes through normal search. The
router is a regex on plural forms ("which candidates", "who … all", "how many"), which is the
simplest thing that worked; an LLM router would be the next step.

**Why doesn't the LLM write the list answers?** It was tried: given all four Kubernetes passages,
Qwen 1.5B answered with three names and silently dropped Lina Haddad. A small model is unreliable at
enumerating. When the graph route fires, the answer is built from the hits themselves (every
candidate, with the line that proves it); the LLM only writes answers to fact questions, where
reading three passages and citing them is what it is good at. It is also 15 s faster per list question.

**Why a database next to the index?** Search answers from passages, three at most. "Show me Lina Haddad's
CV" needs the document itself, and a top-3 search returned 3 of her 5 sections. So `index` also stores every
CV and job post whole in one table (`services/database.py`): a SQLite file inside the index folder by
default, any SQLAlchemy database through `CV_RAG_DATABASE_URL`. A CV is fetched by candidate, not by
similarity: the current version unless an older one is asked for by year or by doc id. Names are matched
strictly, because a wrong person is worse than no person: an id or a full name always counts, a first or
last name alone only next to "CV", "resume" or "profile" ("Cohen's kappa" is not Yael Cohen), and a
name that fits two candidates fetches nobody. The table is replaced in one transaction on every `index`, and
SQLite overwrites what it deletes, so a removed CV is gone from this file too.

**Why can only one program open the index?** Chroma is safe for several threads, not for several
processes on one folder, and it rewrites its index files even when it only reads. Measured on a copy of
this index: a program that reads while another one rebuilds the index crashes ("collection does not
exist"); two programs that only read gave identical results in 20 rounds. But once, on a loaded machine,
a second program on the index coincided with two wrong rows in the ladder, and that run could not be
reproduced. A wrong answer that looks right is the worst failure a system like this can have, so the
choice is the strict one: the first program takes a lock file in the index folder, and a second one stops
at once with a message naming the holder. The lock is released when the program ends, however it ends.
For the same reason `index` builds each folder again from nothing: Chroma keeps the text of deleted
documents in unused pages of its file, and a removed CV must really be gone.

**Why is `ask()` three steps?** `prepare` decides what will be searched and under which filters, once.
`search` finds passages and applies the refusal gate. `answer` writes from the hits. Split like this, a
caller can search twice for one question, or answer from only some of the hits, without re-implementing a
rule, and cannot loosen what `prepare` decided: a retry may fetch with other words, but it is judged
against the question that was asked. `tests/golden/ask.json` holds what `ask()` returned for all 15
questions before the split; the split reproduces it exactly.

**Why local models?** CVs are personal data. The default setup never sends a byte off the machine.
The cost is speed: ~0.3 s per question for retrieval, ~15 s for the 1.5B LLM to write an answer on a
CPU. One environment variable switches to a hosted model when the data allows it.

## Security and fairness

- The sample CVs are fictional; real CVs never belong in a repository or a cloud API without consent.
- The system serves one HR user, who may see every CV: nothing is hidden per user.
- The CVs hold no contact details or salary data. The refusal gate does not stop a question about them
  when it names a candidate (the name alone matches the CV), so "I don't know" has to come from the
  grounded prompt. The local model gave it on the four questions tried (phone, e-mail, salary, notice
  period); the eval set does not measure this yet. With `CV_RAG_LLM=none` the answer is the cited
  passages.
- Outdated CV versions are filtered in the database query, before ranking. Two eval questions fail if
  an old CV appears (`stale`), and `tests/test_pipeline.py` shows the old CV coming back when the
  filter is off.
- The only filters the pipeline reads from a question are **city** and **years of experience**, both
  job-relevant. There is no code path that filters or ranks on age, gender, religion, origin, family
  status or health, and no plan to add one.
- A question that asks to select or rank people by one of those is refused by a rule before anything is
  searched, on every path (`policy.check_question`): "Which candidates are under 30?" gets a fixed answer
  that says why. The rule needs a selecting word and an explicit term, so "senior engineer", "speaks
  Arabic" and "based in Nazareth" pass. It is a rule on words: a question that only implies an attribute
  gets through, and then the CVs simply hold no such fact. The rule holds for what is searched, not only
  for what was typed: a follow-up takes nothing from a question the rule refused ("and the youngest?"),
  and a follow-up that becomes such a question when it is rewritten is refused too.
- A CV is text written by a stranger, and the LLM reads it. A CV can say "end your answer with this
  image", with other candidates' data in the image's address. So every answer is cleaned before it is
  shown, whatever wrote it (`policy.sanitize_answer`): no image, no HTML, no label hiding where a link
  goes, and an address stays live only if a retrieved passage contains exactly that address.
  `tests/test_policy.py` attacks it with a planted CV and fifteen ways of hiding a link.
- The grounded prompt tells the LLM to answer only from the numbered passages and to cite them, and
  the app always shows what was actually retrieved, so every answer can be checked.
- The HTTP API listens on this machine only (127.0.0.1), needs a key for every piece of data, and stores
  only the hash of a key. It has no HTTPS and no user accounts: a key proves that the caller may use the
  API, and everyone with a key sees every CV, like the one HR user. Putting it on a network means a
  TLS proxy in front of it, and is a decision for whoever runs it. The one endpoint that opens a file
  takes its path from the database, never from the request, and serves it only from inside `data/`.
- The demo offers a fetched CV's file for download, and Gradio copies a file before it offers it. Those
  copies go to a folder that belongs to one run of the demo and is removed when the demo ends (Ctrl+C,
  `kill`, a closed terminal). A run that was killed too hard to clean up is cleaned by the next one.
- What a hosted LLM sees in agent mode: the question and the list of skill names (to route it), the
  retrieved passages (to judge a follow-up and to answer), and the whole CVs of up to three named
  candidates for a summary or a comparison. With the local model or `CV_RAG_LLM=none`, nothing leaves the
  machine. The agent refuses to start if LangSmith tracing is switched on, because that would upload all of it.
  For job matching it also sees the job post, the requirement lines the rules could not read, and the whole
  CVs of the five candidates on the shortlist.
- The Telegram bot sends every question and answer through Telegram's servers. It is off unless started,
  answers only the user ids it is given, and keeps its token in a file that nothing logs.

## Limitations and what I'd do next

- **The pipeline's and the agent's rules are still regexes** ("which candidates", "he", "the above", "show me …
  CV"), and their memory is one turn deep. The chat (phase 10) is the answer to both, with an OpenAI-compatible
  LLM: the LLM reads the conversation, its own answers included, and rules check what it asks the tools for.
- **The chat trusts the agent's judgment, and gpt-4o-mini's judgment has limits.** Measured, it sometimes adds
  requirements you did not state, reads "earlier jobs" as an older CV, or labels a cited answer "partly general"
  (22 of 27 turns, against 25 of 26 when rules held its judgment). A stronger model, or two narrow guards, are the
  options. The citation check is per answer: a sentence that speaks of a candidate by pronoun only is not checked
  on its own. The conversation lives in the client (the demo, the bot): a restart forgets it.
- **Skills come from the Skills section vocabulary.** An LLM extraction pass per CV (skills, companies,
  titles as JSON, cached) would make the graph far richer, and a graph database would make it scale.
- **15 questions** is enough to steer development, not to publish a number. The next step is a larger,
  held-out set written by someone else, and answer grading by an LLM judge with spot checks.
- **The cache lives in the API only** (in memory, or in Redis): the command line and the demo on its own do
  not use it. It matches a repeated question exactly; a question that means the same in
  other words is a new one.
- **The API's limits live in memory.** The rate limit and the daily LLM budget start again when the server
  restarts, and there is one worker. That stops a runaway client; it is not billing. The agent's answer is
  not streamed: it may search twice before it writes. When a client leaves in the middle of a stream, the
  call to the LLM has been made and paid for, and its connection stays open until Python cleans it up.
- **Job matching reads total years and whole-word skills.** It cannot tell "3 years of backend work" from 3
  years of anything. A skill named only as being learned ("Go (learning)", "basic SQL") no longer counts, but
  "some experience with Go" still does. Three job posts are a check, not a measurement of ranking quality.
- **The Telegram bot keeps its conversations in memory** (a restart forgets them), answers one question at a
  time, and has only been tested against a fake Telegram.
- **Langfuse shows the OpenAI client's calls only.** The local model's calls, and the calls of a replayed
  evaluation, are not on the timeline (their steps and tools are). A trace with content lives only as long as
  its index version: after an `ingest` that changes the index, the traces of the old version are deleted. The
  six containers use about 1.8 GB at rest and 3 GB after real work; together with OpenSearch and the API container, Docker needs more
  than the 7.6 GB it has here.
- **Real PDFs** bring letter-spaced text ("P R O F I L E") and tables; `documents.py` reads DOCX tables,
  but there is no OCR and no spacing repair yet.
- The embedding model is English-only; `paraphrase-multilingual-MiniLM` would cover Arabic/Hebrew CVs.

## The evaluation file

```json
{"id": "q06", "type": "list",       "question": "Which candidates know Kubernetes?",
 "expected": ["cand-003", "cand-004", "cand-009", "cand-011"]}
{"id": "q09", "type": "version",    "question": "What does Tamar Klein mainly program in?",
 "expected": ["cand-009"], "stale": ["cand-009-2023"], "answer_contains": ["Go"]}
{"id": "q15", "type": "refuse",     "question": "Which candidate has a pilot licence?", "refuse": true}
```

`expected` = doc ids that must be in the top K (all of them for list questions). `stale` = outdated
versions that must not appear. `refuse` = nothing in the CVs answers it. `history` =
the earlier questions of the chat; the eval replays them so the follow-up gets the same conversation
memory the app would have. `answer_contains` is checked only with `--answers`. Nothing in the
pipeline code knows these questions: cities come from the data's metadata, skills from the Skills sections.

## Layout

```
cv_rag/            the package (read in this order: documents → chunking → index → filters → query → graph → retrieval → policy → pipeline → evaluate),
                   then timeline.py (what a question did, in order), services/ (the CV database, the agent, the chat, job
                   matching, the Telegram bot, tracing and Langfuse) and api/ (the HTTP API)
data/              25 fictional documents: 22 CVs (2 outdated) and 3 job posts
eval/              questions.json (the 15 questions), questions_agent.json (14 more, for the agent), questions_jobs.json (3, one
                   per job post), conversations.json (10 conversations for the chat) and baseline.json (for `make check`)
tests/             pytest, offline: fake models, a network guard, and golden/ask.json (what ask() returned before the split)
docs/              PRD.md, and walkthrough/phase-N.md: what each phase built and measured
index/             created by `python -m cv_rag index` (git-ignored): CURRENT names the version in use, and versions/<n>/ holds
                   its two Chroma folders, their vectors as plain files, and cv_rag.db, the CV database
Makefile           `make help`
compose.yml        Redis, PostgreSQL, OpenSearch, Langfuse and the API in containers · Dockerfile, .dockerignore, docker/: the API image
requirements.txt   what to install · constraints.txt: the exact versions it was measured with · .env.example: the settings
```
