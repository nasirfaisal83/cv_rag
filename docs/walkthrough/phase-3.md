# Phase 3 · The agent, with CV fetch

Course week it mirrors: 7 (the LangGraph agent). Same node names, plus `fetch_cv`, with CV logic.

## Why

The pipeline routes with fixed rules, and the rules miss natural wording. Measured before this phase:

| Question | The pipeline alone | Correct |
|---|---|---|
| "who knows k8s?" | refused: no known skill, not seen as a list | 4 people |
| "Which candidates know Postgres?" | a top-3 search: 2 of 5 | 5 people |
| "Show me Lina Haddad's CV" | 3 of her 5 sections | the CV |
| "Compare Tamar Klein and Lina Haddad" | one of the two people | both CVs |
| "What is the capital of France?" | "I don't know based on the CVs." | "that is not about the candidates" |

So an agent sits on top of the pipeline. It can ask an LLM where the rules miss, and it can fetch whole CVs
from the database of phase 2.

## What was built

| What | Where |
|---|---|
| **The graph**: guardrail, fetch_cv, retrieve, grade_documents, rewrite_query, generate_answer, out_of_scope, refuse. Compiled once. 691 lines in 14 files. | `cv_rag/services/agents/` |
| **`AgenticRAG.ask`** has the signature of `Pipeline.ask` and returns the same `Result`, plus `steps`, `attempts`, `llm_calls`, `fallbacks`. | `agentic_rag.py` |
| **Every node calls the pipeline or the database.** `prepare`, `search` and `answer` from phase 1, `find_candidates` and `get_cv` from phase 2. No rule is written a second time. | `nodes/` |
| **The guardrail** decides the route. Rules first: a "show me … CV" request and a summary or comparison of named candidates go to the database with no LLM call. Otherwise one LLM call proposes, and rules check the proposal. | `nodes/guardrail.py` |
| **fetch_cv** reads whole CVs: the current one, an older one by year, "her CV" after an answer, a job post by id, up to three people. It says plainly when a name matches nobody or two people. | `nodes/fetch_cv.py` |
| **grade_documents** trusts the calibrated refusal gate. Only inside a follow-up's memory scope, where the gate is off, one LLM call picks the passages that help. | `nodes/grade_documents.py` |
| **rewrite_query** allows one retry with other words. The new words only fetch candidates: reranking and the gate still judge against the question that was asked. | `nodes/rewrite_query.py` |
| **A counted LLM**: every call is counted, and every unusable reply is recorded as a fallback in the result. | `context.py`, `state.py` |
| **The agent refuses to start when LangSmith tracing is on**, because that would upload the questions and the CV text. | `agentic_rag.py` |
| **14 new questions**, written before any agent code: 4 lists in other words, 3 CV requests, 2 whole-CV questions, 2 traps, 3 refusals. Three new optional checks: `route`, `sections`, `reason`. | `eval/questions_agent.json`, `cv_rag/evaluate.py` |
| **Commands**: `ask --agent`, `eval --agent [--answers]`, `agent-graph`, and `make agent-eval`. | `cv_rag/__main__.py`, `Makefile` |
| **Demo**: an "Agent" switch, a "Steps" tab, a download button for a fetched CV, two new examples. | `cv_rag/app.py` |
| **19 tests** that drive the real compiled graph with scripted LLM replies. | `tests/test_agent.py` |
| One new package, `langgraph 1.2.21`, with 15 packages it needs. Nothing that was installed moved; `uv pip check` passes. | `requirements.txt`, `constraints.txt` |

### The LLM proposes, rules decide

| The LLM may propose | The rule that decides |
|---|---|
| a skill ("k8s" means kubernetes) | the skill must exist in the graph, and its word must be in the question |
| "this is a list question" | the question must name no candidate and ask nothing else |
| "this needs a whole CV" | a candidate must be found in the database by id or by name |
| "this is out of scope" | the search must also find nothing relevant |
| other words for a retry | they only fetch candidates; the judgement uses the question that was asked, under the same filters |
| a person, a city | never accepted from the LLM |

When the LLM is missing or its reply is unusable, the pipeline's own rules take over and the result says so.

## How to run it

```bash
python -m cv_rag ask --agent "Show me Lina Haddad's CV"       # a rule decides: no LLM call
python -m cv_rag ask --agent "Show me Tamar Klein's 2023 CV"  # the older version, only because it was asked for
python -m cv_rag ask --agent "who knows k8s?"                 # needs an LLM: one call, then the graph lists 4 people
python -m cv_rag ask --agent "Compare Tamar Klein and Lina Haddad"   # needs an LLM: both whole CVs, one call
python -m cv_rag agent-graph                                  # the diagram
make agent-eval                                               # pipeline next to agent, no LLM, free
python -m cv_rag eval --agent --answers                       # all four rows: CALLS THE CONFIGURED LLM (65 calls)
pytest tests/test_agent.py                                    # the 19 agent tests
```

## Measured numbers

LLM: gpt-4o-mini at api.openai.com, temperature 0. One run of 65 calls, 109 seconds. Rows 1 and 2 use no LLM.

**The 15 questions of the ladder** (`eval/questions.json`):

| row | hit@3 | recall@3 | MRR | refusals | stale | passed | avg ms | LLM calls | fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| 1 pipeline, no LLM | 1.0 | 1.0 | 1.0 | 2/3 | 0 | 14/15 | 382 | 0 | |
| 2 agent, no LLM | 1.0 | 1.0 | 1.0 | 2/3 | 0 | 14/15 | 150 | 0 | 0 |
| 3 pipeline + LLM | 1.0 | 1.0 | 1.0 | 3/3 | 0 | 14/15 | 728 | 9 | |
| 4 agent + LLM | 1.0 | 1.0 | 1.0 | 3/3 | 0 | 14/15 | 2131 | 27 | 0 |

**The 14 new questions** (`eval/questions_agent.json`):

| row | hit@3 | recall@3 | MRR | refusals | stale | passed | avg ms | LLM calls | fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| 1 pipeline, no LLM | 0.91 | 0.63 | 0.86 | 0/3 | 0 | 0/14 | 274 | 0 | |
| 2 agent, no LLM | 0.91 | 0.68 | 0.86 | 0/3 | 0 | 6/14 | 114 | 0 | 0 |
| 3 pipeline + LLM | 0.91 | 0.63 | 0.86 | 2/3 | 0 | 2/14 | 1008 | 11 | |
| 4 agent + LLM | 1.0 | 0.95 | 0.95 | 3/3 | 0 | 13/14 | 1733 | 17 | 0 |

Question by question on the 14:

| | a01–a04 lists | a05–a07 show CV | a08–a09 whole CV | a10 trap | a11 trap | a12 phone | a13 follow-up | a14 out of scope |
|---|---|---|---|---|---|---|---|---|
| 1 pipeline, no LLM | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| 2 agent, no LLM | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| 3 pipeline + LLM | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ |
| 4 agent + LLM | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |

What the numbers say:

- **With no LLM the agent is the pipeline** on the 15 questions: the same row. A test keeps it so.
- **Rules alone add 6** of the 14: the CV requests, the summary, the comparison, and one trap.
- **The LLM adds 7 more**: four lists, two refusals and the out-of-scope question.
- **The cost**: 1.8 LLM calls per question against 0.6 on the 15, and about 2 seconds against 0.7. A fetched
  CV costs no call. A list costs one.
- **No outdated CV and no fallback** in any row.

**Where each refusal of row 4 came from:**

| Question | Refused by |
|---|---|
| q15, q16 (nothing in the CVs) | the refusal gate. One retry was tried for q16; the rewrite for q15 was rejected by the checks. |
| q18 (follow-up) | the LLM's reading of the passages, inside the memory scope |
| a12 (phone number of a named candidate) | the grounded prompt: the model answered "I don't know based on the CVs." |
| a13 (follow-up: who speaks Japanese) | the LLM's reading of the passages, after one retry |
| a14 (capital of France) | out of scope: the LLM's low score and a search the gate refused |

**What still fails:**

- **a11**, "Who else worked at Cedar Payments besides Tamar Klein?": 1 of the 2 people. A company is not in the
  graph, and a top-3 search cannot list a set. The agent correctly stays on search; it just cannot do better.
- **q05**, "And where did he study?": fails in rows 3 and 4 alike. The CV says "bootcamp graduate" and not
  where, and the model answers "I don't know". That is the question's expectation against an honest answer.
- **q18** fails in rows 1 and 2 only, because without an LLM nothing judges a follow-up's passages.

## What the first paid run taught

The first run gave row 4 only 13 of 15. gpt-4o-mini gave "Who made a website much faster to load?" a scope
score of 10 out of 100, and the agent turned away a question the CVs answer. The plan had let that score
decide alone.

The fix: a low score is now only a doubt. The search still runs, and the question is out of scope only if
the refusal gate also finds nothing relevant. The decision moved from the guardrail to `grade_documents`, and
the prompt now says that "who built X" is about the candidates. A test covers both sides. The tables above are
the second run, after the fix.

## Paid calls

150 calls to gpt-4o-mini in total, under the stated maximum of 166: 63 in the first run, 6 to diagnose the
scope score, 65 in the second run, 16 to record where each refusal came from.

## Different from the plan

- **Out of scope** is decided after the search, not before it (see above). So an out-of-scope question costs
  one search before it is turned away.
- **The paid run was smaller than estimated**: 65 calls, not about 120.
- **The demo's "Agent" switch** is on by default only when the LLM is not the local model. With
  `CV_RAG_LLM=hf` it stays off: the local model's routing was not measured, and each question would wait for
  one more slow call.
- **No tracer in the agent yet.** It arrives with tracing in phase 5.

## Not done in this phase, on purpose

- **One model, one run.** The rows with an LLM were measured once, with gpt-4o-mini at temperature 0. Another
  model, or another day, can give other numbers. The local Qwen model was not measured for routing.
- **29 questions, all written by the author.** They show the agent works on these cases, not on every wording.
- **Companies and job titles are not in the graph**, so "who else worked at X" stays a top-3 search.
- **No HTTP API** (phase 4), **no trace file** (phase 5), **no job matching** (phase 9).

## Gate

| Check | Result |
|---|---|
| On the 15 questions, row 2 equals row 1 in every quality column | yes |
| Row 4: no outdated CV | 0 in both files |
| Row 4: no counted failure | 0 fallbacks in both files |
| Row 4: no fewer refusals than row 3 | 3/3 against 3/3, and 3/3 against 2/3 |
| Target: row 4 passes more of the 14 than row 3 | 13 against 2 |
| Offline tests | 76 pass (57 before), in 14 s |
| `make check` | every quality column equals the baseline |
| In the browser | the Agent switch is on; "Show me Lina Haddad's CV" shows the CV, route `cv`, with the download button |

## What this means for the CV entry

Now true: the agent bullet (LangGraph, a scope guardrail, a router, retrieval, relevance grading, query
rewriting, grounded answers; the agent sends each question to the graph, the SQL document store or hybrid
search) and the bullet on keeping the LLM under control. Numbers to use: with the agent, 13 of 14 questions
that the fixed rules could not handle now pass, against 2 of 14 for the pipeline with the same LLM, with no
loss on the original 15.
