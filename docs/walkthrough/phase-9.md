# Phase 9 · Job matching and a Telegram bot

Course week it mirrors: 7 (the agent, and the course's Telegram bot). From the PRD: section 13b (job matching).
The MCP server and Langfuse were left out, by choice.

## Why

Two things an HR user asks for that the system could not do. "Who fits this job?" was answered by a search for
three passages, which finds the job post, not the people. And every question needed a laptop with the demo
open. The question this phase answers: can a ranking of people be trusted when an LLM is involved, and can a chat
app reach the CVs without opening a door to anyone else?

## What was built

| What | Where |
|---|---|
| **Job matching as a fourth route of the agent**: "Who fits JOB-ML-01?" gives a shortlist of five, ranked by rules, with a reason for each. | `cv_rag/services/matching.py`, `cv_rag/services/agents/nodes/match_job.py`, the rule in `nodes/guardrail.py` |
| **The post is read by rules**: the cities of its Location line, whether remote work is allowed, the minimum years, and each requirement line as groups of skills or languages ("Power BI or Tableau" is one group, "Python and PyTorch" two). | `matching.requirements`, `matching.read_line` |
| **The LLM proposes, rules decide, twice.** One call may read the lines the rules cannot ("MLOps"); a skill it proposes is kept only if the CVs name it and its word is in that line. One call writes the reasons; a reason is kept only if every passage it cites is that candidate's own. The order is never the LLM's. | `matching.read_with_llm`, `matching.checked_reasons` |
| **`python -m cv_rag match JOB-ML-01`**: the counting behind the shortlist, for every candidate. No LLM, no model, no index lock. | `cv_rag/__main__.py` |
| **Three questions, one per job post**, whose expected first three, in order, were decided by hand from the CVs and written into the plan before the code existed. `eval --agent` now scores three files. A new optional check: `ordered`. | `eval/questions_jobs.json`, `cv_rag/evaluate.py` |
| **A Telegram bot** that answers only the listed users, in private chats, by asking the HTTP API with its own key. | `cv_rag/services/telegram.py`, `python -m cv_rag bot` |
| **45 new tests**: 30 for matching, 15 for the bot (with a fake Telegram). The trace privacy test now runs the job questions too. | `tests/test_matching.py`, `tests/test_telegram.py`, `tests/test_tracing.py` |
| No new package. | |

## How to run it

```bash
python -m cv_rag ask --agent "Who fits JOB-ML-01?"     # the shortlist
python -m cv_rag match JOB-ML-01                       # the rules behind it (works while the API runs)
make agent-eval                                        # the agent on the three question files, no LLM (free)

# the bot: the API in one terminal, the bot in another
python -m cv_rag api
python -m cv_rag bot     # needs CV_RAG_TELEGRAM_TOKEN_FILE, CV_RAG_TELEGRAM_USERS, CV_RAG_TELEGRAM_API_KEY, CV_RAG_API_URL
```

## Measured numbers

The rules alone, on the real index (`python -m cv_rag match`): the expected first three for all three posts.

| Job post | Read by rule | Not checkable | Meet every checked requirement, in order |
|---|---|---|---|
| JOB-BE-02 | Tel Aviv or Haifa · 3+ years · must: go, postgresql · nice: kafka, kubernetes | "Payments domain" | Tamar Klein, Fadi Khalil, Lior Peretz |
| JOB-DA-03 | Nazareth or remote · 2+ years · must: sql, power bi or tableau · nice: python, Arabic, Hebrew, English | none | Hadi Zoabi, Rania Khoury, Noa Friedman |
| JOB-ML-01 | Haifa · 5+ years · must: python, pytorch · nice: rag, kubernetes, Arabic, Hebrew | the MLOps line | Lina Haddad, Rania Khoury, Daniel Levi |

`eval --agent`, no LLM (free):

| File | The pipeline | The agent, no LLM |
|---|---|---|
| `questions.json` (15) | 14/15 | 14/15, every row equal to the pipeline's, as before |
| `questions_agent.json` (14) | 0/14 | 6/14, as before |
| `questions_jobs.json` (3) | 0/3 (it has no match route) | 3/3, 0 LLM calls, 9 ms a question |

`make check`: the ladder equals the saved baseline in every quality column. 260 offline tests pass (215 before),
with the snapshot untouched. All of this was run again after the review's fixes, with the same results.

**With gpt-4o-mini** (19 paid calls of the 20 you allowed):

| Run | Calls | Order | Reasons kept | What it showed |
|---|---|---|---|---|
| 1 | 5 | 3/3 | 5 of 15 | JOB-BE-02's reasons kept; the other two posts' all turned away. The code did not yet say why |
| a look at the raw replies | 3 | 2/2 | 10 of 10 | the same two posts, every reason cited this time |
| 2 | 5 | 3/3 | 5 of 15 | the same two posts turned away, now with the reason: no citation at all |
| 3 (citations as a JSON field) | 5 | 3/3 | 15 of 15, 0 fallbacks | one reason was wrong: "Noa lacks Python", which her CV has |
| 4 (exact facts in the prompt), JOB-DA-03 only | 1 | 1/1 | 5 of 5 | that reason now right: she lacks Arabic |

A question with an LLM took 5 to 8 seconds and 1 or 2 calls. No outdated CV appeared in any run.

After the review's fixes, the recorded replies of runs 3 and 4 were replayed through the new code, with no call to
the LLM: the same order, all reasons kept, no fallback. The stricter rules turned away nothing the model really
wrote, so no paid run was repeated.

## What went wrong on the way

- **gpt-4o-mini often left out the citations** it was asked to put in the text. The rules did their job (a
  reason without a citation is not shown), but then the shortlist had no written reasons. Citations are now a
  field of the JSON reply, and the reasons why a reason is turned away are named (`reason_missing`,
  `reason_uncited`, `reason_cites_others`) instead of one word for all.
- **A reason said something false** because the prompt gave the model the requirement groups, not what each
  person has. It now gets exactly what the rules found. Checking citations cannot catch this kind of error; giving
  the model the facts makes it rarer. It is a limit of any written reason.
- **The LLM read "MLOps" as MLflow only.** Daniel Levi has Airflow, feature stores and Kubernetes, not MLflow. The
  rule that an LLM reading can reorder but never exclude kept him on the list of those who meet the post; the
  written reasons still say he lacks MLflow.

## What the review found, and what changed

As in phases 4 to 8, a second reviewer attacked the new code before this report. It found 20 defects under 244
green tests, each shown with a script. All are fixed and each has a test; every check above was run again.

| What was wrong | What it is now |
|---|---|
| **After a match question, every short question got the same shortlist.** A question of three words or fewer is a follow-up; its rewrite carried "fit JOB-ML-01", and the job id was taken from the rewrite. "Who knows Kafka?" answered with the JOB-ML-01 shortlist, and "show me JOB-BE-02" ranked people instead of showing the post. | The job id comes only from the question as typed. A show request is never taken over. |
| **A city where no candidate lives was read as "anywhere"**: for "Location: Eilat", half the candidates "met the place". | Nobody meets it, and the answer says why. The place is shown as the post writes it. |
| **A candidate named in the question was ignored**: "Does Tamar Klein fit JOB-DA-03?" gave a shortlist without her. | Only the named candidates are ranked; a name that fits two people fetches nobody, as on the CV route. |
| **A city or years in the question were reported as applied, and were not**: "Which candidates in Tel Aviv fit JOB-ML-01?" listed people in Haifa. | They are applied, by the one filter rule, and the answer says among whom it ranked. |
| **The bot could send a live link**: an address written with HTML entities came back to life when the bot undid the escapes, and Telegram links even a bare domain. | The bot checks again after undoing the escapes, once, and defangs any address or domain that no passage contains. |
| **Requirement headings in other words were dropped in silence** ("Qualifications", "**Must have**", "What you'll need:"). | Read, in any heading form. A post with no requirements section says so. |
| **"No remote" meant remote.** | A negation is read; "work from home" counts as remote. |
| **The LLM's reading was accepted with any word of the line** ("them", "and"), and could add a skill the post already asked for. | The word must be a content word, the skill new to the post. Readings turned away are counted in the step. |
| **A kept reason could promote someone else**: "Weak fit [1]. Yael Cohen is the one to hire instead." | A reason that names another candidate is not kept (`reason_names_others`). |
| **"Python, Go or Java" was read as Python AND (Go or Java)**; "one of" and "and/or" as all of them. | A line that says "or" is one group: the reading that hides nobody. |
| **Everyday words were read as skills**: "Ready to go the extra mile" asked for Go. | Go, React, Excel and six more count only when written as a name. |
| **A language that a CV lists as a skill** credited people who do not speak it. | A language is only a language. |
| **"job-related" was taken for a job id.** | A job id must look like one, or exist. |
| **The bot lost a reply Telegram refused for a moment**, and kept the question in the conversation. | Retried after the wait Telegram asks for; a reply never delivered is counted and not remembered. |
| **"30+ years old" became 30 years of experience**, and the post's own lines never met the fairness rule. | An age is never years. A line that names a protected attribute is not used, not shown to the LLM, and the answer says so. |
| **The same requirement twice counted twice.** | Once. |
| **"Meets every checked requirement"** although an LLM-read must-have was missing. | "Meets every requirement the rules read · lacks (read by the LLM): …". |
| **The bot answered an update twice** after a stop in the middle of a batch. | On Ctrl+C it tells Telegram what was answered. |
| **A citation of thousands of digits** crashed the bot's formatting. | A citation has at most four digits. |
| **One test assertion could not fail.** | It checks the whole answer. |

One finding was not changed, on purpose: a reading the rules turn away is not counted as a fallback. It is the rules
working, as in the guardrail, where a rejected proposal is not a fallback either. It is shown in the step line.

## Different from the plan

- **An LLM-read requirement can reorder, never exclude.** The plan did not say. I saw in the data that a narrow
  reading of "MLOps" would drop a good candidate, and chose the rule before measuring.
- **The reasons are written as JSON, one per candidate**, not as free text, so the rules can check each one and
  keep the order.
- **The question can narrow the ranking**: the candidates it names, its city and years, or "which of them" after a
  list. Not planned; the review showed that ignoring them gave wrong answers.
- **The paid measurement was a script over the three questions, not `eval --agent --answers`**, which would have
  spent 4 of its 9 calls on rows that cannot show anything here.

## Not done in this phase, on purpose

- **The bot has never talked to the real Telegram.** That needs your bot's token, which I never see.
- **A job post is found by its id only**, not by its title.
- **No API endpoint of its own** for matching: the agent's endpoint answers it.
- **The bot keeps conversations in memory**, answers one question at a time, and does not handle groups,
  voice or files.

## Gate

| Check | Result |
|---|---|
| The three job questions, rules only | the expected order, first three exactly, for all three |
| The same with gpt-4o-mini | the same order; every candidate with a cited reason (run 3); no outdated CV; calls and fallbacks counted |
| Nothing else moved | the agent with no LLM equals the pipeline on the 15 questions; 260 tests with the snapshot untouched; `make check` |
| The bot, offline | a stranger, a group, a channel, another bot and an edit get nothing; an empty list refuses to start; an error sends one fixed sentence; no token in any log or error; plain text, no preview, no live address; a follow-up keeps its memory |
| The review | 20 defects found, fixed and tested; every check run again; the recorded paid replies replayed through the fixed code, unchanged |

## What this means for the CV entry

Now true: the "Optional extras" line of the project summary, job matching and a Telegram bot. A line to use:
"Added job matching as a fourth agent route: rules read the job post and rank candidates, the LLM only reads what
the rules cannot and writes cited reasons that rules verify; the hand-decided ranking for all three job posts was
reproduced with and without the LLM." The Telegram bot is built and tested offline only; say so if you mention it.

## After the phase: follow-ups the agent can reason about

### Why

In the demo, "who is best fit for backend engineer role and why?" got a top-3 search answer (Ahmad Nasser, who lives
in Nazareth, which JOB-BE-02 does not allow), and the follow-up "is there anyone else?" was answered "out of scope".
The trace showed three causes:

1. A word-list rule decided it was not a follow-up (four words, no "he" or "them"), so it was not rewritten and the
   memory was not used. The agent's LLM saw the earlier question but was only asked "is this about the candidates?",
   scored it low, the search for "is there anyone else?" found nothing, and both signs mean "out of scope".
2. The memory could narrow a search to the previous people ("which of them…"), never leave them out.
3. A job post was found by its id only.

### What changed

| What | Where |
|---|---|
| **The LLM may say that a question continues the earlier one, and write it in full**, in the guardrail's one call (no extra call). The rules use it only with an earlier question, when they did not already rewrite it, and when it passes the check every rewrite passes (`acceptable_rewrite`: no pronoun left, the earlier topic kept); the fairness rule runs on it. Such a question is never "out of scope". | `services/agents/models.py`, `prompts.py`, `nodes/guardrail.py` (`continued`), `pipeline.prepare(..., query=)` |
| **"Anyone else" leaves the previous people out**: a new part of the one filter rule, in all three engines. "Anything else?" and "what else does she know?" leave nobody out. | `query.refers_away`, `filters.Filters.exclude`, `pipeline._away`, `retrieval.graph_hits` |
| **A job post by its title**: "the backend engineer role" is JOB-BE-02 when exactly one post fits and the question asks who fits it. "Anyone else?" after a shortlist gives the next five. | `nodes/guardrail.py` (`job_by_title`, `job_to_match`) |
| **The prepared question travels in the graph state**, so every step sees the full question once it is accepted. | `services/agents/state.py` (`prepared_of`) and the nodes |
| **21 new tests**, starting from the demo conversation; the renderer test covers the new filter (92,400 cases). 281 offline tests in all. | `tests/test_followups.py`, `tests/test_opensearch_queries.py` |

### Measured

| Check | Result |
|---|---|
| Your conversation, no LLM | the JOB-BE-02 shortlist; then "Among candidates not in the previous answer: 0 of 15 meet", and the closest five |
| Your conversation, gpt-4o-mini | the same, with a cited reason for each person; the follow-up written in full by the LLM; 5 calls, no fallback |
| A follow-up no rule catches, gpt-4o-mini ("Where did that engineer go to university before joining?") | recognised and written in full, not out of scope. But the answer was "I don't know": the full question carried the earlier topic (her RAG work), not the person, so her Education passage was not found |
| The 15 questions, agent with gpt-4o-mini | 14/15, as in phase 3 (q05 fails in both, as then) |
| The 14 questions, agent with gpt-4o-mini | 12/14 at first, with 2 counted fallbacks: the LLM sent `"kind": null` for "What is the capital of France?", which the reply schema refused, and the question lost its "out of scope". The schema now takes a missing kind as no proposal; a14 and a12 measured again: both pass, no fallback. So 13/14, as in phase 3 |
| The 3 job questions, agent with gpt-4o-mini | 3/3, no fallback |
| The agent with no LLM, three files | unchanged: equal to the pipeline on the 15, 6/14, 3/3 |
| `make check`, `eval --via-api` | equal to the baseline; equal over HTTP on both files |
| Paid calls | 90 of the 90 you allowed: 74 for the full measurement, 2 to read the raw replies, 5 for a12 and a14 again, 5 for your conversation, 4 for the follow-up no rule catches |

### What the review found, and what changed

A second reviewer attacked the fix before this report and found 15 defects under 272 green tests, each shown with
a script. All are fixed and tested, and every free check was run again.

| What was wrong | What it is now |
|---|---|
| **After a shortlist, "Is there anyone else who knows Kafka?" gave the old job's shortlist**, ignoring Kafka. | "Anyone else" continues the earlier request only when it asks nothing new; the job is taken from the earlier question, never from the rewrite. |
| **"Other" fired on questions about something else**: "mentoring other engineers", "compare to other candidates", and "who else … besides Tamar Klein" after a Kubernetes list left Lina Haddad out. | Only phrases that ask for other people, as the subject; a general "anyone else" leaves people out only when the question adds no topic of its own. |
| **"The other candidates" and "besides them" did the opposite**: they searched only inside the previous people. | Away wins over back; "besides them", "other than those" always leave them out. |
| **The LLM's full question could add what the rules forbid it to supply**: a city, a skill, a job post; it could continue a question the fairness rule had refused; and "follow-up: yes" cancelled a low scope score. | It must add no topic word that neither question said, the earlier question is never a refused one, and it is used only when the LLM also scored it in scope. A rejection is counted (and so never cached). |
| **The demo in API mode sent the same CV many times**, so the API's limit of 20 kept 4 of 5 people, and the fifth came back. | The demo and the client keep each CV once. |
| **A second "anyone else?" brought the first five back.** | The ranking goes on after the last person shown: ranks 6 to 10, then 11 to 15. |
| **"Anyone besides Tamar Klein" ranked only Tamar Klein.** | The named people are left out. |
| **The rule rewrite of "anyone else?" lost the earlier question's city.** | It keeps the earlier city and years. |
| **A follow-up after "who else … besides X" lost its topic.** | Such a question is no longer taken for a follow-up. |
| **When everyone with a skill was already shown, the search answered with job posts.** | "Nothing found". |
| **"Is there no one else?", "Are there more candidates?", "other than these" were missed.** | Read. |
| **Job titles: "Which backend engineer would fit a startup?" was a match; "back-end" and "ML" were not read.** | A title must name a post ("… role", "… position"); "back-end" and "ML" are read. |
| **A person already shown came back through an older CV.** | Every CV of that person is left out. |
| **A full question over 400 characters spoiled the whole reply.** | It is turned away alone. |
| **The trace could not tell an "anyone else" answer.** | It records how many people were left out (a number). |

**What the paid numbers cover after these fixes.** None of the 29 evaluation questions goes through any of the
changed paths (they have no "someone else" phrase, and every follow-up among them is rewritten or scoped by the
rules), and the free rows are unchanged, so the agent's paid rows still describe the code. Your conversation now
reaches the same answers by the earlier-question rule, as the no-LLM replay shows. One measured case may change:
"Where did that engineer go to university?" is now accepted only if the LLM also scores the full question in
scope; with no paid calls left, that was not measured again.

### Not done, on purpose

- **"That engineer" is not yet resolved to the person of the last answer.** The next step: the LLM says "this is
  about the person (or people) of the last answer", and the rules apply the memory scope, as they do for "she" and
  "them". It needs a paid measurement.
