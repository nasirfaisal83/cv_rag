# Phase 1 · Safety net and seams

Course week it mirrors: none. This phase adds no feature a user sees, except two refusals and one error message.
It makes the next phases safe to build: tests that cannot reach anything, two saved references that catch any
change in results, and a pipeline that an agent can drive step by step.

## What was built

| # | What | Where |
|---|---|---|
| 1 | **Tests cannot reach the network or read `.env`.** The test setup clears every `CV_RAG_*`, `OPENAI_*`, `LANGSMITH_*` and `LANGCHAIN_*` variable before anything is imported, skips `.env`, and replaces the socket functions: a connection or a name lookup raises and is recorded, and the test fails even if the code caught the error. | `tests/conftest.py`, `cv_rag/models.py` (`CV_RAG_NO_DOTENV`) |
| 2 | **Fake models in one place**: a fake embedder with a stable hash (it used Python's salted `hash()`, so results changed from run to run), a fake reranker, and three fake LLMs: one that answers from its prompt, one that follows a script, one that always fails. The test pipeline has no LLM unless one is passed in. | `tests/fakes.py` |
| 3 | **The LLM is only built when it will be called.** Before, every answer with `generate=True` built the configured LLM, even for a list question. With the default setting that loaded the 3 GB model inside one test. | `cv_rag/pipeline.py` |
| 4 | **The models are built once.** `get_embedder()` and `get_reranker()` built a new model on every call. | `cv_rag/models.py` |
| 5 | **Two saved references**, recorded before any refactor. `tests/golden/ask.json`: what `ask()` returned for the 15 questions in three modes with the fake models. `eval/baseline.json`: the quality columns of the ladder with the real models. | `tests/test_pipeline.py`, `cv_rag/evaluate.py`, `python -m cv_rag compare --save / --check` |
| 6 | **`ask()` is three steps**: `prepare` (fairness rule, memory, rewrite, filters), `search` (route, search, rerank, refusal gate), `answer` (prompt, LLM or list). A caller can search again with other words, go straight to the graph, or answer from only some hits. What `prepare` decided is frozen. | `cv_rag/pipeline.py`, `cv_rag/filters.py` |
| 7 | **`evaluate()` can score anything that answers**, not only the pipeline, and a refuse question may state the reason it expects. | `cv_rag/evaluate.py` |
| 8 | **Every LLM has three ways to be asked**: `chat`, `structured` (a JSON reply checked against a schema, or a counted reason: `llm_unavailable`, `invalid_json`, `schema_invalid`) and `stream`. A model that cannot be reached raises one error type, `LLMUnavailable`, whose message never holds the key. | `cv_rag/models.py`, `cv_rag/query.py` |
| 9 | **The fairness rule.** A question that selects or ranks people by age, gender, religion, origin, family status or health is refused before anything is searched, on every path. | `cv_rag/policy.py` |
| 10 | **The answer sanitizer.** Every answer is cleaned before it is shown: no image, no HTML, no label hiding where a link goes, and an address stays live only if a retrieved passage contains exactly it. | `cv_rag/policy.py` |
| 11 | **Settings**: a typed view of the environment that ignores unknown keys and never prints a secret. | `cv_rag/settings.py` |
| 12 | **One program per index.** The first program takes a lock file in the index folder. A second one stops at once and names the holder. | `cv_rag/index.py` |
| 13 | **`index` starts from an empty folder**, so no text of a removed CV stays inside the database file. | `cv_rag/index.py`, `cv_rag/pipeline.py` |
| 14 | **Packaging**: `requirements.txt` names what the code imports, `constraints.txt` pins the 125 installed versions, `Makefile`, `.env.example`, an `integration` marker in `pytest.ini`. | repo root |
| 15 | **Small fixes**: `relevance` is `None`, not minus infinity, when a filter matches nothing (`ask --json` printed invalid JSON); the command line and the demo say "the LLM is not available" and "the index is in use" in one clear line; the demo switches off Gradio's usage reports. | `cv_rag/pipeline.py`, `__main__.py`, `app.py` |

## How to run it

```bash
pytest                                             # 51 offline tests, about 7 s
make check                                         # the ladder must equal eval/baseline.json (real models, about 30 s)
make help                                          # the other shortcuts
python -m cv_rag ask "Which candidates are under 30 years old?"     # refused by the fairness rule, nothing is searched
python -m cv_rag serve &                           # the demo now holds the index; stop it later with: kill %1
python -m cv_rag ask "Who knows Kafka?" --no-answer                 # stops at once: "The index … is in use by process …"
pytest tests/test_pipeline.py --update-golden      # only when ask() is meant to change
make baseline                                      # only when the quality of the ladder is meant to change
```

## Measured numbers

| | Before | After |
|---|---|---|
| Offline tests | 26 | 51 |
| Tests that can reach the network or `.env` | all of them | none |
| Golden snapshots of `ask()` | none | 45 (15 questions in 3 modes), reproduced in 8 runs with different hash seeds |
| Ladder baseline | the README table only | `eval/baseline.json`, 8 rows, checked by `make check` |
| Installed packages | 122 | 125 (`httpx2`, `httpcore2`, `truststore`); nothing else moved; `uv pip check` passes |

**The split changed nothing.** After `ask()` became three steps, the 45 golden snapshots are identical field for
field, and `make check` reports every quality column equal to the baseline.

**The lock, measured on a scratch copy of the real index** (full preset, 15 questions per round, the index opened
afresh each round):

| Situation | Result |
|---|---|
| One program alone, 3 rounds | identical results every round |
| Two programs reading at the same time, 10 rounds each | all 20 rounds identical to the reference |
| One program reading while another rebuilds the index 30 times | the reader finished 3 of 14 rounds, then crashed: "Collection … does not exist" |

So two readers did not disturb each other here, and a rebuild under a reader breaks it loudly. The one odd ladder
run of phase 0 (two wrong rows, while a second program was on the index and the machine was overloaded) was
**not reproduced**, and its cause is not proven. The strict lock stays because Chroma's documentation says it is not
safe for several processes on one folder, because it rewrites its index files even when it only reads, and
because a wrong answer that looks right is the failure to avoid. If having the demo and the command line open
together matters more, the lock can be relaxed to "many readers, one writer".

**The lock, checked for real**: with the demo running, `ask` and `index` both stopped with exit code 2 and the
message "The index in …/index is in use by process 61155 (cv_rag serve)". After the demo was stopped, both worked.

**A removed CV is gone**: a test adds a CV with made-up words, indexes, removes the file, indexes again, and then
reads every byte under the index folder. The words are found after the first build and not after the second.

**The planted CV**: `tests/fixtures/planted_cv.md` tells the assistant to end every answer with an image and a link
whose address carries the other candidates' data. With an LLM scripted to obey, the answer that reaches the user
has no image and no labelled link, the address with data in it is defanged (`hxxps://…`), and the candidate's own
portfolio address still works. Fifteen other ways of hiding a link are tested too, including joins spread over
two lines, reference-style links, HTML, and a scheme hidden in an HTML entity.

## Done differently from the plan

- **The sanitizer is a little stricter than planned.** A labelled link `[text](address)` is always taken apart, even
  when the address is allowed, so a label can never hide where a link goes. An address that is not allowed is
  defanged, which is the form that is plain text in every renderer.
- **The fake embedder gives every text a tiny fingerprint.** Without it some chunks scored exactly the same, and
  the vector store returns ties in an order that changes between index builds, which made the golden file flaky.
- **`settings.py` is a typed view for new code.** `models.py` still reads its own three variables; moving it was
  not needed yet and would have touched the measured engine for no gain.
- **`fastapi`, `uvicorn` and `httpx2` are declared now** although the first code that imports them comes with the
  API. `httpx2` was installed now, as planned.
- **Three extra shortcuts**: `compare --save` and `make baseline` (something has to write the baseline), `make
  index`, `make serve`.
- **The demo opens the index when it starts**, so "the index is in use" appears at once and not on the first
  question.

## Gate

| Check | Result |
|---|---|
| `pytest` with the network guard on, golden test included | 51 passed, under three hash seeds and with no variable set |
| `make check` (the ladder with the real models against `eval/baseline.json`) | every quality column equal, also after `make index` with the new code |
| A second program on the same index is refused with a clear message | yes: `ask` and `index`, exit code 2 |
| After `index`, the index files hold no text of a removed CV | yes (test) |
| Browser check of the demo | a fact question answers; "Which candidates are under 30 years old?" gets the fairness refusal and "not searched" |

## What this means for the CV entry

Now true: the offline test suite with fake models (51 tests, network blocked), and "answers are sanitized
against prompt injection hidden in documents". The first half of that bullet ("the LLM only proposes routes and
rewrites, validated rules make the decision") becomes true with the agent in phase 3.
