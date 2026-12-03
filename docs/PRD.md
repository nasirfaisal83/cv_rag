# CV RAG · Product Requirements Document

| | |
|---|---|
| **Status** | Draft v1.0 |
| **Owner** | Faisal Nasir|

**Revision note (2026-11-12).** The scope changed to a single HR user who may see every CV. Per-user permissions
and the separate HR-only notes were dropped, and the tables were measured again on 15 questions.
[docs/walkthrough/phase-0.md](walkthrough/phase-0.md) records the change.

## 0. Summary

A recruiting assistant that answers questions about a folder of candidate CVs: "Which candidates know
Kubernetes?", "What did Fadi Khalil build at Cedar Payments?", "Who in Haifa has at least 5 years?" Every answer
is grounded in retrieved passages and cites them, never shows an outdated CV, and says "I don't know" when the
CVs do not contain the answer. Every retrieval technique is measured on a fixed question set before it is kept.
The default setup runs locally, for free, on a CPU laptop.

## 1. Problem

Recruiters and hiring leads keep CVs in folders. Finding "who has done X" today means opening files or trusting
keyword search, and both fail in known ways:

- **Keyword search misses paraphrases.** "Suggest products to online shoppers" does not match "recommendation engine".
- **Chatting with an LLM over the files hallucinates** and cannot enumerate: a small model asked for everyone who
  knows Kubernetes drops names.
- **Outdated versions resurface.** A 2024 CV that says "3 years, Data Analyst" is as similar to the question as
  the current one that says "5 years, ML Engineer".
- **Nothing is measured.** Teams add a reranker or a graph because a blog post said so, with no number showing
  what it bought.

CVs are personal data, so the solution must also work without sending them to a hosted API.

## 2. Goals and non-goals

**Goals**

1. Answer fact questions about a candidate from their CV, with a citation for every fact.
2. Answer list questions ("which candidates…") completely, not limited to the top K of a similarity search.
3. Show only the current version of a CV when several exist.
4. Refuse when the CVs do not contain the answer.
5. Measure every feature against a naive baseline on a fixed evaluation set, and publish the table.
6. Run locally and for free by default; one setting switches to a hosted model when the data allows it.

**Non-goals (v1)**

- Authentication, user management or per-user permissions: the system serves one HR user, who may see every
  document it holds.
- Integration with an applicant-tracking system, e-mail or calendars.
- OCR, scanned PDFs, or repair of letter-spaced PDF text.
- Non-English CVs.
- Scale beyond a folder (tens to low hundreds of CVs).
- Any filtering or ranking on age, gender, religion, origin, family status or any other protected attribute. The
  only attributes the system may read from a question are city and years of experience.

## 3. Users

| User | Sees | Typical questions |
|---|---|---|
| HR user / recruiter | Every CV and job post | skills, projects, experience, education, location |
| Engineer / learner | The evaluation and ablation table | "what does reranking buy?", "why a graph?" |

One HR user asks the questions and may see every CV and job post. There are no per-user permissions: the caller
passes no identity, and nothing is hidden from one person and shown to another. The CVs hold no contact details
or salary data. The refusal gate does not stop a question about them when it names a candidate (the name matches
the CV), so "I don't know based on the CVs." has to come from the grounded prompt. The local model gave it on the
four questions tried (phone, e-mail, salary, notice period); the evaluation set does not measure this yet.

## 4. User stories

Each story is backed by at least one question in [eval/questions.json](../eval/questions.json); the ids are the
acceptance tests.

| As a… | I want to… | Question type | Eval ids |
|---|---|---|---|
| recruiter | ask what a named candidate built at a named company and get the passage | exact | q01, q02 |
| recruiter | describe a capability in my own words and find who has it | paraphrase | q03, q04 |
| recruiter | ask a follow-up ("and where did he study?") without repeating the name | follow-up | q05, q17 |
| recruiter | get **every** candidate with a skill or in a city, not the top three | list | q06, q07, q08 |
| recruiter | be sure I am reading the current CV, not last year's | version | q09, q10 |
| recruiter | combine a location and a minimum experience as hard constraints | filter | q11 |
| anyone | get "I don't know" when the CVs do not answer, instead of a guess | refuse | q15, q16, q18 |
| engineer | see what each retrieval technique buys and costs, one row per technique | ablation | the `compare` table |

## 5. Scope

**In scope**

- Ingest Markdown with a front-matter header (the primary format), plus PDF, DOCX and plain text.
- A command-line interface: build the index, ask one question (with optional history), evaluate, compare
  configurations, serve the demo.
- A local web demo: chat on the left; on the right, exactly what was retrieved, the prompt sent, and timings; one
  checkbox per feature so a viewer can switch it off and ask again.
- An evaluation harness and an ablation ladder that adds one feature at a time.
- A fictional dataset that contains the failure modes above on purpose.

**Out of scope**: everything under non-goals, and any real person's CV in the repository.

## 6. Functional requirements

| ID | Requirement | Acceptance |
|---|---|---|
| FR-1 | **Loading.** A document is a `.md`, `.txt`, `.pdf` or `.docx` file under `candidates/` or `jobs/` in the data folder; README, `.meta` and hidden files are not documents. A `---` front-matter block of a Markdown or text file is its header; a PDF or DOCX takes its header only from a `<file>.meta` file beside it. Nothing is loaded silently: a file elsewhere, a link, a CV with no `candidate_id`, or two documents with the same id stop the run with a message that names the file. | `tests/test_ingestion.py`, `tests/test_units.py` |
| FR-2 | **Section chunking.** One chunk per Markdown section (the level-1 heading's body is "Profile"); split longer sections at paragraph, line, then sentence breaks (initial limit 700 characters). | `test_units.py::test_sections_and_recursive_split` |
| FR-3 | **Context prefix.** The text that is embedded, keyword-indexed and reranked is `Name (ID) · headline › section` + the chunk. The text shown to users and to the LLM is the clean chunk. | `test_units.py::test_chunk_carries_prefix_and_metadata` |
| FR-4 | **Flat metadata.** Every CV chunk carries `doc_id, source, section, candidate_id, name, headline, location, years, status, updated`; a job-post chunk carries `doc_id, source, section, status`. Strings and integers only, because the vector store cannot hold lists. | same test |
| FR-5 | **Two indexes.** A persistent vector index (cosine) and a BM25 keyword index over the same chunks, both carrying the metadata. The tokenizer keeps `cand-004` and `power-bi` as single tokens. | `test_units.py::test_tokenize_keeps_ids`, `test_bm25_finds_exact_id_and_respects_filter` |
| FR-6 | **Hybrid retrieval.** Merge the two ranked lists by reciprocal rank fusion (`Σ 1/(60 + rank)`), not by mixing scores. | `test_units.py::test_rrf_math` |
| FR-7 | **Reranking.** A cross-encoder scores (question, passage) pairs over a pool (initial 20) and keeps K (initial 3). | `compare` rows `+hybrid` → `+rerank` |
| FR-8 | **Filters inside retrieval.** Current-version, city and minimum years are applied *before* ranking, in both engines, from one `Filters` object that produces a vector-store `where` clause and a Python predicate. City names come from the data's `location` metadata; years from phrases such as "at least 5 years", "5+ years", "more than 5 years" (→ 6). A chunk with no `status` is hidden; with no condition set, the `where` clause is `None`, because the vector store rejects an empty one. | `test_units.py::test_filters_hide_outdated_versions`, `test_filters_with_no_condition`, `test_filters_city_years_and_where`, `test_extract_filters`, `test_pipeline.py::test_a_filter_with_no_condition_searches_everything`; eval q11 |
| FR-9 | *(Retired when the product was scoped to a single HR user. The id is kept so later ids stay stable.)* | n/a |
| FR-10 | **Version control.** Chunks with `status: superseded` never appear unless the filter is deliberately switched off. Which CV of a candidate is current is computed when the index is built: the newest `updated` date is current, the others are superseded; a CV marked superseded by hand stays so; CVs that cannot be ranked stop the run. | `test_pipeline.py::test_superseded_versions_are_hidden`; `test_ingestion.py`; eval q09, q10 |
| FR-11 | **List questions via a graph.** Build a graph at index time: candidate → skill (vocabulary from the CVs' own Skills sections, matched as whole words anywhere in the current CV) and candidate → city. Route "which candidates / who … all / how many" questions to it; return every connected candidate, each shown by its best chunk; several entities give the intersection. Only current CVs become nodes. | `test_units.py::test_graph_router_and_intersection`, `test_pipeline.py::test_graph_route_returns_every_match`; eval q06, q07, q08 |
| FR-12 | **Follow-ups.** Rewrite a follow-up into a stand-alone question with the LLM; accept it only if it is long enough, contains no pronoun and keeps the earlier topic words; otherwise fall back to a rule-based rewrite. Always show the user the query that was actually searched. | `test_units.py::test_llm_rewrite_is_checked`, `test_pipeline.py::test_prompt_carries_the_rewritten_question` |
| FR-13 | **Conversation memory as a filter.** The caller keeps the `doc_id`s behind the last answer. A singular back-reference (he, she, which one) scopes the next search to the top-ranked one; a plural one (them, the above) to all of them. The question is then searched as written, without an LLM. A question that asks for someone else and nothing new ("is there anyone else?", "besides them") leaves every CV of them out instead, on every route; after a shortlist it continues the ranking. | `test_pipeline.py::test_conversation_memory_scopes_the_search`; eval q05, q17 |
| FR-14 | **Refusal.** Refuse when the best cross-encoder score is below a threshold calibrated on the eval set (initial −7.5). The gate is off inside graph and memory routes, where the people are known by structure; there, refusing is left to the grounded prompt. | `test_pipeline.py::test_refusal_and_evaluate`; eval q15, q16, q18 |
| FR-15 | **Grounded answers.** The LLM sees only numbered passages and must cite `[n]`; the exact refusal string is `I don't know based on the CVs.` For graph-routed list questions the answer is built from the hits (every candidate, with the line that proves it), never by the LLM. With the LLM switched off, the answer is the cited passages. | `test_pipeline.py::test_graph_route_returns_every_match` (answer text) |
| FR-16 | **CLI.** `index`, `ask` (`--history`, `--config`, `--no-answer`, `--json`), `eval` (`--config`, `--answers`, `--only`), `compare` (`--markdown`, `--save`, `--check`), `serve`, `cv` (`--version`, `--json`), `candidates`, `ask --agent`, `eval --agent`, `agent-graph`, `api` (`--port`), `apikey`, `eval --via-api`, `eval --cache`, `traces` (`--last`, `--json`), `ingest` (`--force`), `outside-db` (`--forget`), `compare --backend`, `match` (`--top`, `--json`), `bot`. `index` builds both chunkings so the baseline and the ladder share one index. | `test_pipeline.py::test_index_and_naive_ask` |
| FR-17 | **Demo.** Chat with a "generate answer" toggle, an "Agent" switch, one checkbox per feature (hybrid, rerank, filters, graph, refuse, rewrite), and tabs for retrieved passages, the agent's steps, the prompt sent, timings and the ablation table. A fetched CV comes with a button to download its file. With `CV_RAG_API_URL` set, the demo is a client of the API (FR-21): it opens no index and no model, the answer appears while it is being written, and the feature checkboxes and the ladder are hidden. One line under the chat shows a rewritten or memory-scoped query. | `test_units.py::test_rewrite_note_shows_what_was_searched` |
| FR-18 | **Evaluation and ablation.** Per question: hit@K, recall@K, reciprocal rank, stale, refusal, answer check; a pass requires recall 1, no stale document and the answer check. Presets form a ladder where each adds exactly one flag; `compare` prints one row per preset. | `test_units.py::test_scoring_rules` |
| FR-19 | **CV database.** `index` also stores every CV and job post whole in one table (header fields, text, sections, file path): SQLite inside the index folder by default, any SQLAlchemy URL through `CV_RAG_DATABASE_URL`. A CV is fetched by candidate id: the current version by default, an older one only by its year or doc id. A name in free text counts only as an id, a full name, or a first or last name next to "CV", "resume" or "profile"; a name that fits two candidates fetches nobody. A removed file leaves the table, and its text leaves the file. `cv` and `candidates` read it from the command line. | `tests/test_database.py` (6 tests) |
| FR-20 | **Agent.** A graph of steps over the pipeline: guardrail, fetch_cv, retrieve, grade_documents, rewrite_query, generate_answer, out_of_scope. It fetches whole CVs from the database for "show me", summary and comparison questions; sends list questions in other words to the graph; retries a weak search once with other words; and turns away what is not about the candidates. The LLM proposes and rules decide: a proposed skill must exist in the graph, a candidate must be found in the database, a retry is judged against the question that was asked, and "out of scope" needs both the LLM's low score and a search that finds nothing. The LLM may say that a question the word rules miss continues the earlier one and write it in full; it is used only when it passes the checks of every rewrite, and it is then never out of scope. With no LLM the agent equals the pipeline on the 15 questions. Every unusable LLM reply is counted in the result. | `tests/test_agent.py` (19 tests); `eval --agent`: 14/15 and 13/14 with gpt-4o-mini |
| FR-21 | **HTTP API.** `python -m cv_rag api` serves the pipeline, the agent and the database on this machine: `/health`; under `/api/v1`: `health`, `search`, `ask`, `stream` (server-sent events: `meta`, `text` with the whole sanitized answer so far, `done`), `ask-agentic`, `candidates`, `cvs/{id}`, `cvs/{id}/file`, `jobs/{id}`. Every endpoint under `/api/v1` needs a key; only the SHA-256 of a key is stored. A request holds a question, the earlier questions, the previous doc ids and `generate`; any other field is refused, so no feature can be switched off. Limits: 120 requests a minute per key, 500 LLM calls a day (reserved before a request starts), two pipeline calls at a time, a 32 KB body. Errors are fixed sentences with a request id. The API decides nothing: its answers equal the pipeline's and the agent's. The demo can run as its client (`CV_RAG_API_URL`). | `tests/test_api.py` (40 tests); `eval --via-api`: equal to `eval` on both question files |
| FR-22 | **Tracing.** With `CV_RAG_TRACE=jsonl`, every question leaves one line in `traces/<date>.jsonl`, from the API, the command line and the demo: the route, the agent's steps by name with the time of each, searches, LLM calls, fallbacks, refusal and reason, cache hit or miss, the index fingerprint, and for each hit its doc id, section, rank and score. A question that fails leaves a line with a fixed word for what went wrong. `python -m cv_rag traces` shows the last lines. `POST /api/v1/feedback` marks an answer right or wrong; only the key that asked may do so. | `tests/test_tracing.py` (19 tests) |
| FR-23 | **Answer cache.** With `CV_RAG_CACHE=memory`, the API answers a repeated request from memory, with no search and no LLM call. The key covers everything that can change an answer: the question, the earlier questions, the previous doc ids, `generate`, pipeline or agent, every `Config` field, the LLM and its address, every prompt, the fingerprints of the index and the database, and a hash of the code. Never stored: an error, or an answer for which a rule stood in for the LLM. A hit takes no slot and no LLM budget. A cache that fails is a miss. | `tests/test_cache.py` (17 tests); `eval --cache`: identical answers, 0 LLM calls warm; 972 ms against 3 ms per question for the pipeline, 2146 ms against 4 ms for the agent (gpt-4o-mini) |
| FR-24 | **Incremental ingestion and index versions.** `python -m cv_rag ingest` brings the index up to date with the data folder: only text that changed is embedded, and a run with no change builds nothing. An index is never changed in place: each build is a new version in its own folder, complete before it is used, and the version in use is switched in one step. A running API moves to it between two questions. A version nobody reads is deleted, so the text of a removed CV does not stay on the disk. `index` is the same build with nothing reused. | `tests/test_ingestion.py` (27 tests); real model: 152 chunks in 10.4 s the first time, 0 the second, 3 for one edited CV |
| FR-25 | **Containers.** `compose.yml` runs Redis (the answer cache), PostgreSQL (the CV database) and the API, each on its own (`make up-cache`, `up-db`, `up-app`). The API image has the pinned versions, the two small models, no demo, no CV and no secret; it builds its own index from a read-only `data/`. With Redis down the API answers without the cache. In PostgreSQL every row carries its index and version, and an old version's rows are deleted with its folder. | `tests/test_backends.py` (19 tests), `tests/test_integration.py` (7 tests); the container answers both question sets like the pipeline |
| FR-26 | **A second search engine.** With `CV_RAG_SEARCH=opensearch`, the candidate passages are found in OpenSearch instead of Chroma and the in-memory keyword index; everything after that step is the same code. OpenSearch holds the same chunks, metadata and vectors, one index per chunking and index version; the filters are applied inside both of its searches and checked again on every hit. Security on with our own certificates and two users; no demo users. | `tests/test_opensearch_queries.py` (15 tests), the OpenSearch part of `tests/test_integration.py` (7 tests); the ladder on OpenSearch equals the baseline |
| FR-27 | **Job matching.** "Who fits JOB-ML-01?" (one job id, or one post named by its title, and a word that asks who fits it) is the agent's match route; "is there anyone else?" after it gives the next candidates. The job post is read by rule: the cities of its Location line that are in the CVs, whether remote work is allowed, the minimum years, and each Must have / Nice to have line as groups of graph skills or CV languages ("or" joins, "and" and commas separate). A line with no skill is reported as not checkable; with an LLM, one call may propose skills for it, accepted only if the graph has the skill and the line has its word, and such a line can reorder but never exclude. Every current CV is counted and ranked by rule (only the candidates the question names, and those its city, years or memory scope allow, when it says so); the five best are the shortlist, with their whole CVs as passages. With an LLM one call writes a reason per candidate; a reason is kept only if every passage it cites is that candidate's own and it names no other candidate; otherwise the rules' coverage line stands in and the fallback is counted. The order is never the LLM's. `python -m cv_rag match JOB-ID` prints the counting. | `tests/test_matching.py` (30 tests); `eval/questions_jobs.json`: 3/3 with no LLM and with gpt-4o-mini (order decided by hand before the code) |
| FR-28 | **Telegram bot.** `python -m cv_rag bot` answers the user ids in `CV_RAG_TELEGRAM_USERS`, in private chats only, by asking the HTTP API with a key of its own (the chat, FR-29, since phase 10); anyone else gets no reply at all, and with no user listed it does not start. An address or a bare domain that no retrieved passage contains is never sent as a link. Replies are plain text with link previews off, at most one Telegram message, with the cited passages listed. Follow-ups keep their memory per chat; `/new` forgets it. The token is read from a file and is never logged, raised or sent; a user only ever gets one of a few fixed sentences on an error. | `tests/test_telegram.py` (15 tests), with a fake Telegram |
| FR-29 | **Chat.** `python -m cv_rag chat`, the demo's Chat switch, `POST /api/v1/chat` and the bot hold a conversation with an OpenAI-compatible LLM that acts as an agent: it plans, chooses its tools (search, lists, whole CVs, showing a CV, ranking candidates against a job), makes reasonable assumptions and says them, and sees its own earlier answers. Jobs come only from the user (a pasted ad or a description; the saved job posts are never used by the chat). Only harm is guarded against: the fairness rule before any call and in every search, list and requirement; every candidate an answer names is cited with their own passages (one more round, then a visible warning, counted); answers sanitized; outdated CVs never in a search, list or ranking; at most 9 LLM calls a turn; general-knowledge answers marked on the first line; a ranking ends with a cited line of what was counted. Never cached. | `tests/test_chat.py`; `eval --chat`: 23 of 27 turns of 10 conversations (gpt-4o-mini; 22 before the review fixes of phase 10b) |
| FR-30 | **Langfuse.** With `CV_RAG_TRACE=langfuse` (or `jsonl,langfuse`) every question is also a trace in a Langfuse that runs on this machine (`make up-trace`): its steps, tool calls and LLM calls in order, nested, each with its time; each LLM call with its model, tokens and cost; the turns of a chat as one session; a thumb in the demo, `POST /api/v1/feedback` and the pass or fail of an evaluated chat turn as scores. By default a trace holds no text a person wrote. With `CV_RAG_TRACE_CONTENT=full` it also holds the question, the prompts, the tools' results and the answer, and is then sent only to an address on this machine, and deleted from Langfuse (its files included) when the index version it was answered from is deleted, or by `python -m cv_rag traces --forget`. Langfuse being down never fails or slows a question. No SDK and no callback: one function builds what is sent. | `tests/test_langfuse.py` (35 tests), `tests/test_demo.py` (3 tests), the Langfuse part of `tests/test_integration.py` (2 tests, against the real Langfuse) |

## 7. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | **Privacy.** The default configuration sends nothing off the machine: local embeddings, local reranker, local LLM. One environment variable (`CV_RAG_LLM=openai`) opts into any OpenAI-compatible endpoint for the answer step (and, in agent mode, for routing, judging a follow-up's passages and one rewrite: the question, skill names and retrieved passages, and whole CVs for a summary, a comparison or a job shortlist); embeddings and reranking stay local regardless. The chat (FR-29) sends the same endpoint the conversation so far: the earlier questions, the answers shown, and the passages its tools return. The Telegram bot (FR-28) sends every question and answer through Telegram's servers, so it runs only when started. |
| NFR-2 | **Cost.** All default models are free and open (MiniLM embeddings and cross-encoder, Qwen2.5-1.5B-Instruct); the first run downloads about 3.2 GB once. |
| NFR-3 | **Latency (CPU laptop, no GPU).** Retrieval under 500 ms per question on average with every feature on; a generated answer under 20 s with the local LLM. Model loading is excluded from measured question time (warm-up). |
| NFR-4 | **Reproducibility.** Indexing is idempotent (each index folder is deleted and built again from nothing, so no text of a removed CV stays in it), files are processed in sorted order, generation uses temperature 0, and the evaluation reads a fixed file. |
| NFR-5 | **Testability.** The test suite runs offline with fake models, builds a temporary index, downloads nothing, never reads `.env`, and finishes in under 30 s. A guard blocks every network connection and fails a test that tries one. Two saved references guard behaviour: `tests/golden/ask.json` (fake models) and `eval/baseline.json` (real models, `make check`). |
| NFR-6 | **Security posture.** One HR user may see every document, so there are no per-user permissions to enforce. Filters are a `where` clause, not a prompt instruction. The filter rejects a chunk with no `status`, and the loader gives every document one (`current` when the header has none), so an outdated CV is hidden only when its header says `superseded`. The graph can only contain current CVs. Secrets live in a git-ignored `.env`. |
| NFR-7 | **Fairness.** The only attributes read from question text are city and years of experience. No code path filters or ranks on protected attributes. A question that asks to select or rank people by age, gender, religion, origin, family status or health is refused by a rule before anything is searched, on every path (`policy.check_question`). The rule holds for what is searched: a follow-up takes nothing from a refused question, and a follow-up that is rewritten into such a question is refused. The rule works on explicit words, so a question that only implies an attribute is searched, and the CVs hold no such fact. |
| NFR-8 | **Transparency.** Every answer can be checked: the UI always shows the query that was searched, the passages retrieved (with the engine that found each), the prompt, and the timings. |
| NFR-9 | **Portability.** Python 3.12, no installable package, runs from the repo root. Must work on an Intel Mac where PyTorch stopped at 2.2.2 (numpy < 2, pinned transformers). |
| NFR-10 | **Safe answers.** A CV is untrusted text that the LLM reads. Every answer, whatever produced it, is cleaned before it is shown (`policy.sanitize_answer`): no image, no HTML, no label hiding where a link goes, and an address stays live only if a retrieved passage contains exactly that address. |
| NFR-11 | **One program per index.** Chroma is not safe for several processes on one folder, so the first program takes a lock and a second one stops at once with a message naming the holder (`index.lock_index`). The lock is released when the program ends. |
| NFR-12 | **Access to the API.** The API listens on 127.0.0.1 unless the host is changed on purpose. Nothing but `GET /health` is answered without a key, and that answer holds no detail; the key is checked before the body of a request is read. (The page `/docs` is open too: it shows the shape of the requests, and no data.) A key is 32 random bytes, shown once; the settings hold only its SHA-256, compared in constant time. The file endpoint takes its path from the database and serves only ordinary files inside `data/`. A copy of a CV that the demo makes for a download lives in a folder of that run and is removed with it. No response may be cached (`Cache-Control: no-store`), and no error carries the text of an exception. There is no HTTPS and there are no accounts: that is for whoever puts the API on a network. |
| NFR-13 | **Traces hold no personal data by default.** What an HR user asks about a candidate is personal data. A trace line is built from a fixed list of fields, none of which is text a person wrote: no question, no rewritten query, no answer, no CV text, no name. The question and the answer are written only with `CV_RAG_TRACE_CONTENT=full`; the passages never. Trace files are readable by their owner only and are git-ignored. No tracing library that records prompts is used. |
| NFR-14 | **Passwords and ports of the containers.** Every published port is on 127.0.0.1. Redis and PostgreSQL read their passwords from files mounted as compose secrets, and cv_rag reads them from files too: no password is in `.env`, `compose.yml`, an image or a command line. No database error message carries query values. Redis keeps nothing on disk. The API container runs without root rights on a read-only file system. |

## 8. Data

The dataset is fictional and designed to contain the failure modes in section 1.

| Folder | Content |
|---|---|
| `candidates/` | 22 CVs for 20 candidates: two candidates also have an outdated CV marked `status: superseded` |
| `jobs/` | 3 open positions with must-have and nice-to-have requirements |

Front-matter schema (every CV): `title, doc_id, candidate_id, name, location, years, headline, languages,
department, status, updated`. Job posts carry `title, doc_id, job_id, department, status`. Section chunking
yields 119 chunks over the 25 documents (naive chunking: 33).

Planted failure modes and the questions that target each: outdated versions (q09, q10); answers spread over more
candidates than K (q06: four people know Kubernetes); metadata questions that are filters, not similarity (q11);
unanswerable questions (q15, q16, q18).

## 9. Success metrics and acceptance criteria

Measured by `python -m cv_rag compare` on the 15-question set at K = 3, retrieval only unless stated. Targets are
for the full configuration; the naive baseline must always be reported in the same table.

| Metric | Definition | Target |
|---|---|---|
| hit@3 | an expected document is in the top 3 | ≥ 0.90 |
| recall@3 | expected documents found / expected (list questions have several) | ≥ 0.90 overall; 1.0 on every list question |
| MRR | mean of 1 / rank of the first expected document | ≥ 0.85 |
| stale | superseded documents in the hits | 0 |
| refusals | unanswerable questions refused | 3/3 with answers generated; 2/3 retrieval-only is acceptable if the third is inside a memory scope and the LLM refuses it |
| passed | recall 1, nothing stale, answer check holds | ≥ 14/15 |
| avg ms | per question, CPU, models warm | < 500 |
| answer time | with the local LLM | < 20 s |
| tests | offline suite | green, < 30 s |

Release gate for v1: all targets met on the full configuration, every row of the ladder published in the README
with a one-paragraph reading of what each rung bought, and the demo runs from a fresh clone with the commands in
the README.

## 10. Solution overview

```
question ─► follow-up? ──┬─ "he / them / the above": MEMORY ─► search only the CVs behind the last answer
                         └─ otherwise: REWRITE with the earlier question (LLM, checked; rule fallback)
         ─► read filters from the question (city from the data's own vocabulary, "N+ years")
         ─► route ─┬─ "which candidates …" ─► GRAPH: every candidate linked to the skill / city
                   └─ otherwise ─► HYBRID search (vector ∪ BM25, merged by RRF)
                                   ─► cross-encoder RERANK, keep 3
                                   ─► REFUSE if the best score < threshold (not after graph / memory)
         ─► grounded prompt (cite [n]) ─► LLM ─► answer   (list questions: the answer is built from the graph hits)

         current-version / city / years filters apply INSIDE both searches, before ranking
```

Ten modules, one idea each, read in this order: `documents → chunking → index → filters → query → graph →
retrieval → pipeline → evaluate`, plus `app` and the CLI. Every feature is a flag on one `Config` object
(`chunking, hybrid, rerank, filters, graph, refuse, rewrite, k, pool, refuse_below`), so each can be measured alone.

| Model | Used for | Size |
|---|---|---|
| `all-MiniLM-L6-v2` | embeddings (384 dims) | 90 MB |
| `ms-marco-MiniLM-L-6-v2` cross-encoder | reranking and the refusal signal | 90 MB |
| `Qwen2.5-1.5B-Instruct` | answer writing and follow-up rewriting | ~3 GB |

Design decisions, each argued in full in the README's "Design decisions":

- **Sections with a name prefix, not fixed windows**: a CV already has units; a bare skills list does not say whose it is.
- **BM25 written by hand**: 40 lines, so the tokenizer is visible and names and IDs stay whole.
- **RRF, not score mixing**: cosine and BM25 scores are not on one scale; ranks are.
- **The cross-encoder both reranks and decides refusals**: it is the most accurate judge in the system; its logit
  separates answerable from unanswerable with a margin, cosine does not.
- **Memory is a filter, not a rewrite**: a pronoun becomes a `doc_id` scope, so no LLM call is needed and the
  graph route respects it.
- **Filters in the where clause**: "Ignore outdated CVs" in a prompt is a request; a `where` clause is a
  guarantee. An old version that never enters the pool cannot be quoted, however the question is worded.
- **A graph for list questions**: K is fixed before anyone knows how many answers exist; edges are not.
- **The LLM does not write list answers**: a small model drops names; structure does not.
- **Local models by default**: CVs are personal data; the cost is speed, paid knowingly.

## 11. Delivery plan

The ablation ladder is the build order. Each milestone ends with a `compare` run; the next starts only when the
row is recorded. A regression is allowed if it is explained in the README (a follow-up that inherits a wrong
first answer is expected at the rung before the graph exists).

| Milestone | Adds | Exit criterion |
|---|---|---|
| M0 | Loader, naive 800-character chunking, vector index, eval harness, 15 questions, fake-model tests | baseline row recorded; stale versions counted, not hidden |
| M1 | Section chunking with name prefix | hit@3 up, latency down versus M0 |
| M2 | Follow-up rewrite with checks, conversation memory | q05 passes once the first answer is right; regression documented |
| M3 | BM25 + RRF | exact-token questions (IDs, "Kafka") hit |
| M4 | Cross-encoder rerank | MRR up; cost in ms recorded |
| M5 | Version, city, years filters | stale 0 |
| M6 | Skill / city graph and router | every list question recall 1.0 |
| M7 | Refusal gate, threshold calibrated on the eval scores | q15, q16 refused; q18 explained |
| M8 | Gradio demo with toggles and transparency tabs, README with the measured table and design decisions | fresh-clone run of the README commands succeeds |

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| The 1.5B local model misreads a passage or drops names when enumerating | Lists are built from graph hits, not the LLM; one env var switches to a larger hosted model when the data allows |
| Rule-based routing and back-reference detection (regexes) are brittle | Keep them small and visible; show the searched query; the agent (FR-20) lets an LLM propose where they miss, and checks every proposal with a rule; the chat (FR-29) lets the LLM lead and checks every tool argument and every answer |
| The refusal threshold is a logit of one specific reranker | Document the calibration procedure; recalibrate on any model change |
| The vector store cannot hold lists | Header fields that are lists (`languages`) stay out of chunk metadata, which is strings and integers only; the same `Filters` object drives both engines so they cannot disagree |
| Memory inherits the previous answer's mistakes | Accept and document; multi-turn memory is v2 |
| Intel-Mac dependency pins (torch 2.2.2, numpy < 2) | Known-good versions listed in `requirements.txt` |
| 3 GB first download, slow CPU generation | `CV_RAG_LLM=none` for retrieval-only demos; generation toggle in the UI |
| Real CVs end up in the repo | Fictional dataset only; stated in the README and the data README |

## 13. Phase 2 roadmap (not v1 requirements)

Built since this section was written: the CV database (FR-19), the agent (FR-20), which runs inside the
project so that it can be measured on the question sets, the HTTP API (FR-21), tracing (FR-22), the answer
cache (FR-23), incremental ingestion (FR-24), containers (FR-25), a second search engine (FR-26), job matching (FR-27,
item b below, built inside the agent rather than as a tool), a Telegram bot (FR-28) and a chat in which the LLM
chooses checked tools (FR-29), and Langfuse on this machine (FR-30). What follows is still open.

**a. MCP server, with Claude Code as the agent.** Expose retrieval as tools over stdio so a host model runs the
loop: `search_cvs(question)` (the pipeline, retrieval only), `read_cv(doc_id)` (one full document),
`list_skills_and_cities()` (the graph vocabulary). The server is stateless; the host rewrites follow-ups. The
local LLM is not loaded; the host writes the answers. Privacy note: with a hosted host model, retrieved passages
leave the machine, which reverses NFR-1 and must be stated.

**b. Job-description matching.** *(Built: FR-27. The text below is what was planned; the post is read by rules
first, and the LLM only reads the lines the rules cannot and writes the reasons.)* Given a job post, the agent decomposes it into must-have skills, location and
years, maps them to the graph vocabulary, intersects candidates through the graph route, reads the shortlist with
`read_cv`, and returns a ranked, cited list. Optional: a deterministic
`match_candidates(must_have, nice_to_have, city, min_years)` tool returning coverage counts, and a `/match-job`
skill that packages the recipe. Ranking criteria must remain job-relevant (NFR-7).

**c. From the v1 limitations.** Memory over the last few turns weighted by recency; an LLM extraction pass per CV
(skills, companies, titles) to enrich the graph; a larger held-out question set written by someone else, with
LLM-judge grading and spot checks; PDF spacing repair and OCR; multilingual embeddings for Arabic and Hebrew CVs.

## 14. Open questions

1. If more than one kind of user ever shares the system, how is per-user access control brought back inside
   retrieval?
2. How does the eval set grow past 15 questions without the author writing them all?
3. Answered: the agent lives in the project (FR-20), because only there can it be measured against the pipeline.
   An MCP server for Claude Code (13a) can still be added on the same functions. Still open: the agent's routing
   was measured with one hosted model only (gpt-4o-mini), not with the local model.
4. When real data is permitted, which hosted model and which data-processing terms are acceptable?

## Appendix A. Measured results against targets

`python -m cv_rag compare` on the 15 questions, K = 3, retrieval only, Intel MacBook CPU. Each row adds one
feature to the row above.

| config | hit@3 | recall@3 | MRR | refusals | stale | passed | avg ms |
|---|---|---|---|---|---|---|---|
| naive (800-char windows, vector only) | 0.67 | 0.62 | 0.53 | 0/3 | 2 | 6/15 | 100 |
| +sections (chunk per section, name prefix) | 0.83 | 0.69 | 0.58 | 0/3 | 2 | 5/15 | 36 |
| +follow-ups (rewrite + conversation memory) | 0.75 | 0.6 | 0.56 | 0/3 | 2 | 4/15 | 35 |
| +hybrid (BM25 + vector, RRF) | 0.83 | 0.62 | 0.62 | 0/3 | 2 | 4/15 | 34 |
| +rerank (cross-encoder, pool 20 → 3) | 0.92 | 0.78 | 0.79 | 0/3 | 2 | 5/15 | 246 |
| +filters (version, city, years) | 0.92 | 0.81 | 0.88 | 0/3 | 0 | 8/15 | 156 |
| +graph (list questions) | 1.0 | 1.0 | 1.0 | 0/3 | 0 | 12/15 | 124 |
| full (+refusal) | 1.0 | 1.0 | 1.0 | 2/3 | 0 | 14/15 | 237 |

With answers generated by the local model (`eval --answers`): 14/15 passed, refusals 3/3, stale 0, about 15 s
per generated answer (nine of the 15 questions need one; the whole run takes about 3 minutes).

| Target | Result | Met |
|---|---|---|
| hit@3 ≥ 0.90 | 1.0 | yes |
| recall@3 ≥ 0.90; 1.0 on list questions | 1.0 | yes |
| MRR ≥ 0.85 | 1.0 | yes |
| stale 0 | 0 | yes |
| refusals 3/3 with answers | 3/3 (2/3 retrieval-only: q18 is inside a memory scope and is refused by the LLM) | yes |
| passed ≥ 14/15 | 14/15 in both modes (retrieval only: q18, which only the LLM refuses; with answers: q05, where the right CV is found but its Education passage is hit #2, behind the Profile line that names his city, and the 1.5B model answered with the city) | yes |
| avg ms < 500 | 237 | yes |
| answer time < 20 s | ~15 s on average; 2 of the 9 generated answers took longer (26 s and 52 s) | on average |
| tests green, < 30 s | 406 tests, ~110 s | no: 80 s over; the ingestion and backend tests build many small indexes |

## Appendix B. Glossary

| Term | Meaning here |
|---|---|
| RAG | Retrieval-augmented generation: retrieve passages first, then have a model answer only from them |
| Chunk | One section of a CV, the unit that is indexed, retrieved and cited |
| Embedding | A vector for a text; nearby vectors mean similar meaning |
| BM25 | Classic keyword ranking: rare query words in a short passage score highest |
| RRF | Reciprocal rank fusion: merge ranked lists by `Σ 1/(60 + rank)` |
| Cross-encoder | A model that reads question and passage together and returns a relevance score |
| hit@K / recall@K | Whether an expected document is in the top K / what fraction of the expected documents are |
| MRR | Mean reciprocal rank of the first expected document |
| Refusal gate | Answer "I don't know" when the best relevance score is below a calibrated threshold |
| Superseded | An older version of a CV that must not be shown |
| Ablation | Measuring a system with one feature removed or added at a time |
