# Phase 0 · One HR user: the role filter and the HR notes are removed

Course week it mirrors: none. This phase clears the ground for the phases that follow.

## What was decided

On 2026-11-12 the product was scoped to **one HR user who may see every CV**. Two things left the project:

- **The role filter.** There was a `role` on every question (`employee` or `hr`), an `access` level on every
  document, and a filter that hid `restricted` documents from the wrong role.
- **The HR notes.** `data/hr-private/` held 20 notes with contact details, salary expectation and notice period.
  They were the only restricted documents, and the only place with that information.

One consequence: the data no longer contains phone numbers, e-mail addresses, salary expectations or notice
periods. What happens to a question about them is measured below: the refusal gate lets it through, and the
LLM answers "I don't know based on the CVs."

## What changed

| Where | Change |
|---|---|
| `data/` | `hr-private/` removed (20 files). The `access:` line removed from the 25 remaining headers. Nothing else changed in any file. |
| `cv_rag/filters.py` | `Filters` keeps `current_only`, `city`, `min_years`, `doc_id`. `to_where()` returns `None` when no condition is set, because Chroma rejects an empty `where` dict. `describe()` says `none` in that case. |
| `cv_rag/chunking.py` | Chunk metadata no longer carries `access` or per-role flags. `role_flag` is gone. |
| `cv_rag/documents.py` | No `allowed_roles` list parsing, no default `access`. |
| `cv_rag/graph.py` | A CV becomes a graph node when it is current. The access condition is gone. |
| `cv_rag/pipeline.py`, `retrieval.py` | `ask()` has no `role` argument. The system prompt lost its sentence about contact details. |
| `cv_rag/evaluate.py` | No `forbidden` scoring, no `leaks` column. |
| `cv_rag/__main__.py`, `app.py` | No `--role` flag, no role dropdown. The phone example became a CV question. |
| `eval/questions.json` | q12, q13 and q14 removed. 15 questions remain and keep their ids. |
| `tests/` | The role tests became tests of the filters that remain. 26 tests (25 before). |
| `pytest.ini` | New. Only `tests/` is collected, so the safety copy's tests never run. |
| `.gitignore` | Now also ignores `archive/`, `traces/`, `*.db` and `*.sqlite`. |
| `README.md`, `CLAUDE.md`, `docs/PRD.md`, `data/README.md` | Rewritten for one HR user, with the numbers below. Several older numbers in the README's design notes that no longer reproduced were measured again. |
| `docs/` images | `screenshot.png` retaken. Seven older screenshots that show the role dropdown were removed; they are in the safety copy. |
| `index/` | Deleted and built again from an empty folder, so that no text of the removed notes is left inside the database files. |

A copy of the data, code, tests, question file, documents and the two `chunks.json` files as they were before
this phase is in `archive/pre-phase-0/` (git-ignored). Its `CLAUDE.md` is stored there as
`CLAUDE.pre-phase-0.md`, so that tools do not load the old instructions as live ones.

## How to run it

```bash
python -m cv_rag index              # 25 documents → 119 section chunks, 33 naive chunks, graph with 101 nodes
python -m cv_rag compare --markdown # the table below
python -m cv_rag eval --config full # one row per question, with the relevance score
CV_RAG_LLM=none pytest              # 26 offline tests
```

## Measured numbers

Counts, before and after:

| | Before | After |
|---|---|---|
| Documents | 45 | 25 |
| Section chunks | 179 | 119 |
| Naive chunks | 53 | 33 |
| Graph nodes | 101 | 101 |
| Evaluation questions | 18 | 15 |
| Offline tests | 25 | 26 |

The ladder on the 15 questions (`python -m cv_rag compare`, K = 3, retrieval only, Intel MacBook CPU):

| config | hit@3 | recall@3 | MRR | refusals | stale | passed | avg ms |
|---|---|---|---|---|---|---|---|
| naive | 0.67 | 0.62 | 0.53 | 0/3 | 2 | 6/15 | 100 |
| +sections | 0.83 | 0.69 | 0.58 | 0/3 | 2 | 5/15 | 36 |
| +follow-ups | 0.75 | 0.6 | 0.56 | 0/3 | 2 | 4/15 | 35 |
| +hybrid | 0.83 | 0.62 | 0.62 | 0/3 | 2 | 4/15 | 34 |
| +rerank | 0.92 | 0.78 | 0.79 | 0/3 | 2 | 5/15 | 246 |
| +filters | 0.92 | 0.81 | 0.88 | 0/3 | 0 | 8/15 | 156 |
| +graph | 1.0 | 1.0 | 1.0 | 0/3 | 0 | 12/15 | 124 |
| full | 1.0 | 1.0 | 1.0 | 2/3 | 0 | 14/15 | 237 |

Which question passes at which step (✓ = passed):

| config | q01 | q02 | q03 | q04 | q05 | q06 | q07 | q08 | q09 | q10 | q11 | q15 | q16 | q17 | q18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| naive | ✓ | ✓ | ✓ | ✓ | | | ✓ | | | | | | | ✓ | |
| +sections | ✓ | ✓ | ✓ | ✓ | | | | | | | | | | ✓ | |
| +follow-ups | ✓ | ✓ | ✓ | ✓ | | | | | | | | | | | |
| +hybrid | ✓ | ✓ | ✓ | ✓ | | | | | | | | | | | |
| +rerank | ✓ | ✓ | ✓ | ✓ | ✓ | | | | | | | | | | |
| +filters | ✓ | ✓ | ✓ | ✓ | ✓ | | | ✓ | ✓ | ✓ | | | | | |
| +graph | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | | ✓ | |
| full | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | |

What the numbers say:

- **The full row is unchanged in quality**: hit@3, recall@3 and MRR are 1.0, no outdated CV appears, and two of
  the three unanswerable questions are refused by the gate. The one failure, q18, is the same as before: it is
  asked inside a memory scope, where the gate is off by design, and it is the LLM that refuses it.
- **The early rows are not comparable with the old table one to one.** Three questions left, and with 60 fewer
  chunks in the index the rows without filters retrieve slightly different passages. Two things are easy to
  misread. The naive row passes the Kafka list (q07) by luck: an 800-character window is almost a whole CV, so
  three windows covered all three candidates, and three section chunks cover two. And the follow-up row loses
  q17, because memory inherits a first answer that had missed one person. Both are fixed by the graph row.
- **The refusal threshold stays at −7.5.** Best-passage scores: answerable questions from −6.91 (q04) to +7.33
  (q01); the two stand-alone unanswerable questions −8.38 (q16) and −10.91 (q15). The threshold sits in the gap.

Generated answers (`CV_RAG_LLM=hf python -m cv_rag eval --answers`, the local Qwen2.5-1.5B):

- **14/15 passed, refusals 3/3, no outdated CV.** The third refusal (q18, "which of them has a pilot licence?")
  comes from the LLM itself, as designed.
- **7 of the 8 checked answers contain the expected fact.** The miss is q05, "And where did he study?". Only
  the right CV is searched, but its Education passage is hit #2, a hair behind the Profile line that names his
  city (−11.06 against −11.00). The 1.5B model answered "Jerusalem".
- **About 15 s per generated answer** (9 of the 15 questions need one; the range was 2 to 52 s, and two answers
  took longer than 20 s). The whole run took 175 s on a quiet machine, including 21 s to load the model.
- The check is a keyword match, so it is lenient. Reading the answers: q04 blends two bullet points of the CV
  into one sentence, and q17 has a grammar slip. Both name the right person and pass.
- The system prompt lost one sentence in this phase ("Do not repeat contact details unless the question asks
  for them"), so these answers were generated with the new prompt.

Questions about data that is no longer there (asked once each, local model):

| Question | Refusal gate | Answer |
|---|---|---|
| "What is Karim Mansour's phone number?" | lets it through (relevance +6.17) | "I don't know based on the CVs." |
| "What salary does Rania Khoury expect?" | lets it through (+0.23) | "I don't know based on the CVs." |
| "What is Lina Haddad's e-mail address?" | lets it through (+2.76) | "I don't know based on the CVs." |
| "What is Tamar Klein's notice period?" | lets it through (−0.06) | "I don't know based on the CVs." |

The gate cannot catch these, because the candidate's name alone matches the CV. The refusal comes from the
grounded prompt, so it depends on the LLM. With `CV_RAG_LLM=none` the answer is the three cited passages. The
evaluation set does not hold such a question yet; the agent question set of phase 3 adds one.

## Gate

| Check | Result |
|---|---|
| `pytest` | 26 passed |
| Index | 25 documents, 119 section chunks, 33 naive chunks; no document id ends in `-private`; built from an empty folder, and the database files contain no text of the removed notes |
| Leftover search in `cv_rag/`, `tests/`, `eval/` | only chat-message keys (`{"role": "system"}` in `models.py`, `m["role"]` in `app.py`) |
| New table in the README; no outdated CV in the full row | yes |
| Ladder run again on the rebuilt index | Confirmed: two runs alone, identical to the table above in every quality column. One earlier run printed different last two rows (+graph MRR 0.94; full 13/15). It was made while a review agent was using the same index and the machine was overloaded. A controlled test in phase 1 could not reproduce it (two programs reading at once: 20 rounds, all identical), so its cause is not proven. What is certain: Chroma is not safe for several processes on one folder, and a reader crashes when another program rebuilds the index. From phase 1 a lock lets only one program open the index at a time (see `phase-1.md`). |
| Browser check (`CV_RAG_LLM=none python -m cv_rag serve`) | all six examples answer; the follow-up "And where did he study?" is resolved by memory; the Evaluation tab shows no leaks column and the same quality numbers as the command line; `docs/screenshot.png` retaken |

## Independent review

Three reviewers checked the phase read-only (code and tests, documents, gate and completeness), and a second
agent tried to refute each serious finding. No blocker was found. What they caught, and what was done:

| Finding | Done |
|---|---|
| Documents said a contact or salary question "is refused". The gate does not refuse it. | Measured with the local model (table above) and the four documents now say exactly that. |
| Documents said the right passage for q05 is hit #1. It is hit #2. | Corrected in the README, the PRD and here. The claim was older than this phase. |
| "No models needed" for the tests is true only with `CV_RAG_LLM=none` or a hosted setting: one test builds the configured LLM object. | The documents now give the command with `CV_RAG_LLM=none`. The code fix is the first step of phase 1. |
| The database files still held the text of the removed notes in unused pages. | `index/` deleted and rebuilt from an empty folder. |
| Five more old screenshots showed the role dropdown. | Removed from `docs/`; copies are in the safety copy. |
| The archived `CLAUDE.md` was being loaded as live instructions. | Renamed inside the safety copy. |
| Small inaccuracies: answer time 10 s vs 15 s, three scores in the README's design notes, the header example in `data/README.md`, job-post chunk fields in the PRD, the list below. | Corrected, each from a fresh measurement or from the files. |

## Your presentation files

The folder `cv_rag presentation` next to the project was not edited. These places still describe the role
filter, the HR notes or the old numbers:

- `CV_RAG_Interview.pptx` and its export `CV_RAG_slides.pdf` (10 slides):
  - slide 1: the pass number "17/18"
  - slide 2: the phone and salary example questions
  - slide 3: "role" in the architecture
  - slide 4: "five traps, eighteen questions", including the restricted-documents trap
  - slide 5: the results table with the leaks column and 17/18
  - slide 6: "+0.23 hit@3" and "MRR 0.65 → 0.81" (now +0.16 and 0.62 → 0.79)
  - slide 7: "Filters are the security story", the whole slide
  - slide 8: "−6.9 … +9.9" and "a 0.9-point margin" (now −6.9 … +7.3; 0.6 below and 0.9 above)
  - slide 10: the test count and the multi-role limitation
  - speaker notes of slides 2, 3, 4, 5 and 7
- `CV_RAG_Interview_Guide.pdf` (15 pages): pages 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14 and 15.
