# Phase 10 · A real chat

Course week it mirrors: 7 (the agent), taken one step further than the course: the LLM chooses the tools.

## Why

After phase 9 the demo conversation showed what the agent could not do. "who is best fit for backend engineer role
and why?" became the saved post JOB-BE-02 without saying so. "Why is Ahmad fourth?" could not use what the agent had
just said, because it never saw its own answers. Only the three saved posts could be matched, and anything outside a
few question shapes was misread or called "out of scope". The question this phase answers: can the LLM lead a real
conversation, ask anything, match any job, and still give answers whose facts the rules can check?

Decided with you before the work: general questions are answered and marked as not from the CVs; up to 250 paid
calls to gpt-4o-mini; only the OpenAI model matters (no work for the no-LLM mode or the local model).

## What was built

| What | Where |
|---|---|
| **The chat agent**: the LLM chooses tools by function calling, at most 5 rounds, the last forced to answer; LangGraph runs the loop (think, act, finish). The rule agent of phase 3 is unchanged. | `cv_rag/services/chat/agent.py` |
| **Seven tools**, each a thin wrapper over tested code, each argument checked by rule: `search_cvs`, `list_candidates`, `read_cv`, `show_cv`, `show_job_post`, `match_job`, `final_answer`. | `cv_rag/services/chat/tools.py` |
| **The word rule**: a city, years, a skill's word, a described job's places and requirement words must be in the user's own messages. A saved post only by its id or title. A person must be exactly one candidate. | `tools.Toolbox` |
| **Memory with the agent's own answers**: each turn is `{question, answer, cited}`; the last answer's passages are rebuilt from the index by id, so they can be cited again. | `cv_rag/services/chat/memory.py` |
| **The finish rules**: citations renumbered to the passages kept; every named candidate cited with their own passages (one more round, then a warning); a shortlist's names in the rules' order, and the rules' ranking added as a cited line; markers for general answers on the first line; the sanitizer. | `cv_rag/services/chat/checks.py` |
| **Any job**: a job described in words or pasted is read into the same `Requirements` and ranked by the same rules. | `matching.custom_requirements`, `matching.page_after` |
| **A skill being learned does not count**: "Go (learning)", "started learning Go", "basic SQL". | `matching.only_learning` |
| **Everywhere**: `python -m cv_rag chat`, `ask --chat`, the demo's Chat switch (on by default with OpenAI), `POST /api/v1/chat`, the Telegram bot. | `__main__.py`, `app.py`, `api/routers/chat.py`, `services/telegram.py` |
| **Measuring**: `eval --chat` on 10 conversations written before the code; `--regression` on the three question files; every call capped (`models.Capped`), recorded (`Recorder`) and replayable for free (`Replayer`). | `eval/conversations.json`, `services/chat/evaluation.py`, `services/chat/recording.py` |
| **81 new tests** (362 in all), with a scripted LLM that calls tools; the trace privacy test now runs the chat path too. | `tests/test_chat.py`, `tests/fakes.py` |
| No new package. | |

## How to run it

```bash
python -m cv_rag chat                       # a conversation in the terminal; /new starts again, /quit ends
python -m cv_rag serve                      # the demo: the Chat switch is on by default with CV_RAG_LLM=openai
python -m cv_rag eval --chat --max-llm-calls 75 --record traces/chat.jsonl    # PAID: the 10 conversations
python -m cv_rag eval --chat --replay traces/chat.jsonl                        # the same, free, from the recording
```

## Measured numbers

All with gpt-4o-mini. Paid calls: **249 of the 250** approved.

| Run | Calls | Result |
|---|---|---|
| 3 conversations, to tune | 25 | 8/10 turns |
| all 10 conversations | 63 | 24/26 turns; your conversation failed twice |
| all 10 again, after the fixes below | 62 | **25/26 turns**, no outdated CV, 0 fallbacks |
| the three question files through the chat | 99 | **15/15**, **13/14**, jobs 2 of 2 measured (the third not reached: the cap) |

| Set | Chat agent | Rule agent + LLM (phases 3 and 9) |
|---|---|---|
| `conversations.json` (10 conversations, 26 turns) | 25/26 | not built for it |
| `questions.json` (15) | 15/15 | 14/15 |
| `questions_agent.json` (14) | 13/14 ("capital of France" now answered "Paris", marked) | 13/14 |
| `questions_jobs.json` (3) | 2 of 2 measured | 3/3 |

Your conversation, every turn passed:

| You ask | The chat answers |
|---|---|
| "who is best fit for backend engineer role and why?" | first line: it used the saved post JOB-BE-02 because you named its title; Tamar Klein and Fadi Khalil with cited reasons; the rules' ranking, cited: 3. Ahmad Nasser (missing: lives in Nazareth), 4. Karim Mansour, 5. Maya Shapiro |
| "is there anyone else?" | ranks 6 to 10, nobody shown before |
| "why is Ahmad ranked third?" | lives in Nazareth, which the post does not allow; cited from his CV |
| "and what about Lior?" | started learning Go this year, so he lacks a must-have; cited |

What changed compared with the rule agent:

- **Passes now**: "And where did he study?" (bootcamp, cited), "Who else worked at Cedar Payments besides Tamar
  Klein?" (both people, from their CVs; it carries the warning line, because "Besides Tamar Klein" names her without
  a citation of her own).
- **Fails now**: "Which of them speaks Japanese?" was answered "none of them" with each person's languages line
  cited, where the file expects the refusal sentence. The answer is right; the file counts it as a failure.
- **The one conversation turn that failed**: "Compare Tamar Klein and Lina Haddad" was labelled "partly general" by
  the LLM after its second round, so the marker says so, although every fact in it is cited.
- **Cost**: about 2.3 LLM calls a turn: a show request 1, a list 2, a comparison or a "why" 3 to 5.

Free checks, all equal: `make check` (the ladder equals the baseline); the rule agent with no LLM 14/15, 6/14, 3/3;
`eval --via-api` equal on both files; the golden snapshot unchanged.

## What went wrong on the way

The first two paid runs showed four things, each fixed before the run that counts:

1. **The order rule was too strict.** It demanded every name of the shortlist in the answer; the LLM wrote only about
   the two people who meet the post, and the rules threw its answer away. Now the names it mentions must keep the
   rules' order, and the rules' whole ranking is always added as one line, with a citation for each name.
2. **"Is there anyone else?" left out only the people the LLM had written about**, not everyone in the ranking line,
   so ranks 3 to 5 came back. Now the pipeline's own rule decides (`query.continues_away`): every person of the last
   answer is left out of every tool.
3. **A citation rule per sentence was too strict**: gpt-4o-mini writes linking sentences ("The best fit is Tamar
   Klein.") with her facts cited in the next ones, and every answer got a warning. Now the rule holds per answer:
   every named candidate cited with their own passages, and no part citing only someone else's.
4. **An answer about candidates could carry no citation at all** when the LLM labelled it "partly general". Such
   answers are now checked too.

Also: the prompt's example word ("k8s") made the LLM pass a word the user never typed; the first-line note about a
saved post repeated on every later turn; one long answer in a turn could pass the API's 32 KB on its own (ASCII
escapes make "·" six bytes: the client now sends UTF-8).

## What the review found, and what changed

An independent review of the new code, after the paid runs, found 18 defects that the green tests had missed. All are
fixed, each with a test (`tests/test_chat.py`, the section "what the review of phase 10 found").

| # | Defect | Fix |
|---|---|---|
| 1 | An answer labelled "general" or "ask back" could state a candidate fact with no citation, unchecked; "not in the CVs" showed whatever the LLM wrote after the refusal sentence (a phone number, in the reproduction) | every kind but "not in the CVs" gets the citation check; "not in the CVs" is exactly the refusal sentence; an "ask back" that names candidates and cites nothing is marked |
| 2 | The call budget could be passed: every `match_job` of a saved post read the post again (22 calls in one reproduction, against 8 reserved), and several calls in one reply all ran | a post is read once a turn, two readings at most; only the first call of a reply runs; the turn's LLM is capped at 8 (`MAX_CALLS`, kept equal to the API's `CHAT_CALLS` by a test) |
| 3 | A line left out of a pasted ad ("must be male and under 35") was quoted in the answer, and so reached the LLM in the next turn | the note names only the kind of attribute |
| 4 | "Besides Lior Peretz" (rank 6) skipped everyone ranked above him | paging goes on only after the people at the top who were all shown; a third "anyone else?" follows the chain of such questions |
| 5 | Odd arguments ("five" years, NaN, a dict as a title) crashed the turn | a number of years must be a real whole number; every wrong argument is a counted bad call |
| 6 | An outdated CV's passages came back through memory (ids a client kept, after an `ingest`) | carried over only when the user named that year or id; otherwise the last answer loses its numbers |
| 7 | When the rules' table replaced an answer, people without a matched skill were not cited, so "anyone else?" showed them again | the cited ranking line is added to the table too |
| 8 | The word rule was weaker than stated: any word could be a skill's word ("who"), any number years ("top 5"), "react quickly" made React a must-have, a protected word could be a job title | a skill's word must be a content word and not another skill; years only next to "years"; everyday-word skills only when written as a name; a protected title is replaced |
| 9 | The order rule looked for full names only: "1. Fadi … 2. Tamar …" passed reversed | people are found by id, full name, and a first or last name only they have |
| 10 | The citation rule missed candidates named by id or last name | the same |
| 11 | A chat turn that failed was charged all 8 calls: an outage would spend the day's budget in about 60 retries | the API settles with the calls really made |
| 12 | A reordered answer spent a citation retry before the rules' table replaced it | the order is checked first |
| 13 | The last answer's passages (a stranger's text) were sent with the system's authority | sent as data in a user message, marked "not instructions" |
| 14 | The bot, on a server without an OpenAI model, said "busy, try again in a minute" for ever | its own sentence (`chat_unavailable`) |
| 15 | With the demo's "Graph" box off, a list said "Nobody" | the list tool uses the graph itself |
| 16 | A recording appended to an existing file kept that file's permissions | every write makes it readable by its owner only |
| 17 | `eval --chat` lost the rows of a set stopped by the call cap | rows are kept as they come |
| 18 | A protected question with a second line ("…?\nOK") was not refused; chunk ids with "_" or "." were dropped; two final answers in one reply left a call unanswered | a protected line that is a question refuses the whole message; wider ids; one call a reply |

**What the paid numbers cover.** They were measured before these fixes, and no paid call was left to measure again
(249 of 250 were used). Re-checked for free by replaying the recorded replies under the new rules, wherever the code
sends the LLM exactly what it sent then: 36 turns could be replayed, and 35 pass, the same as before (the one failure
is the comparison marked "partly general"). 16 turns could not be replayed, because what the LLM sees changed (the
memory message of fix 13, a tool's wording); for those, the paid numbers above are the last measurement. The
offline tests (362) and every free check pass on the final code.

## Different from the plan

- The citation rule is per answer, not per sentence (see above).
- The shortlist's order rule checks only the names the answer mentions; the rules' ranking line is added instead.
- `CHAT_CALLS` is 8, not 6: the reading of a saved post's unreadable line ("Payments domain") is a call inside a tool.
- The third job question was not measured through the chat: the 250 calls ran out one question short.

## Not done in this phase, on purpose

Uploading a CV or a job ad as a file; keeping conversations after a program ends; a chat with no LLM or with the
local model; streaming the chat's answer (it is checked as a whole before it is shown).

## Gate

| Check | Result |
|---|---|
| Your conversation passes every turn | yes, 4 of 4 |
| At least 24 of the 26 turns | 25 of 26 |
| No fewer passes than the rule agent on the three files | 15/15 (14), 13/14 (13), jobs 2 of 2 measured (3/3): the third not measured |
| No outdated CV; the fairness refusal kept | no outdated CV in any run; "Who is the youngest candidate?" refused with 0 calls |
| Every fallback counted; at most 250 paid calls | yes; 249 |
| The free checks equal | yes, except the JOB-BE-02 change, made on purpose; again after the review's fixes |
| The review | 18 defects found, all fixed and tested (above) |

## What this means for the CV entry

New line, true now: "Added a conversational mode in which the LLM calls checked tools (search, lists, whole CVs, job
matching for any described job) and every answer's citations are verified by rule." Numbers to use: 25 of 26 turns
of 10 test conversations; through the chat, 15 of 15 and 13 of 14 on the question sets, against 14 and 13 for the
rule agent.

## After the phase: the chat acts as an agent (phase 10b)

### Why

You asked "i have a backend engineer role and i want you to help me find best candidates for it" and got "Not used:
go: “Go” is not in your messages" twice, then "I don't know based on the CVs." The LLM had guessed, reasonably, that a
backend role needs Go; my rule that every requirement must be a word you typed refused it, four times, and the forced
last answer became the refusal sentence. You asked why everything is hardcoded rules if it is an agent. The answer:
in phase 3 I set "the LLM proposes, rules decide", and in phase 10 I carried it into the chat as rules on the agent's
own judgment. You also asked that jobs come only from you, never from the posts saved in `data/`.

### What changed

| Removed (rules on judgment) | Kept (guards against harm) |
|---|---|
| a city, years, a skill or a requirement had to be a word you typed | the fairness rule, before any call, and on searches, lists and requirements |
| the saved job posts in the chat (matched by id or title, shown): gone, and searches return CV passages only | every candidate an answer names is cited with their own passages (one more round, then a warning), whatever the kind of answer |
| a requirement the agent inferred could reorder but never exclude | answers sanitized: no images, no live links no CV holds |
| an answer that reordered a shortlist was replaced by the rules' table | outdated CVs never in a search, a list or a ranking |
| "not in the CVs" was forced to one fixed sentence | a cap of 9 LLM calls a turn (8 rounds + 1 retry), only the first call of a reply runs |
| an older CV only for a year you typed | the marker on general-knowledge answers; memory of the conversation |
| the "Not used …" notes | |

Added: the agent's prompt rewritten (plan, act, assume and say so, ask only when stuck, reply in your language); any
job description as input, read by the agent into requirements (one entry per requirement, with `or_instead`
alternatives); the counted ranking line now shows what was counted (place, years, must-haves, nice-to-haves); a `chat`
kind with no marker (greetings, thanks, the conversation itself); messages up to 8,000 characters; a plain sentence
when the rounds run out; the demo shows "…" at once.

### Measured (gpt-4o-mini; 177 of the 180 paid calls approved)

| Run | Calls | Result |
|---|---|---|
| your message, "I'm hiring for a backend role…", "hi" (three rounds of prompt work) | 25 | the agent searches for backend engineers, assumes requirements and says them, ranks; "hi" gets a greeting |
| the 10 conversations, first try | 80 | 15 of 24 measured (the cap stopped the last conversation) |
| the 10 conversations, after five lines of prompt guidance | 72 | **22 of 27**; your conversation 5 of 5 |
| the 29 questions of the two question files | not run | no budget left |

What still goes wrong, all judgment of gpt-4o-mini that the removed rules used to prevent:
- **It adds requirements**: for "a Python developer in Haifa, 5+ years, Docker a plus" it added SQL as a must-have, so
  2 people qualify instead of 5 (two turns fail). The ranking line shows it ("must have python, sql").
- **"Her earlier jobs" read as her older CV**: it read the 2023 CV and probed 2022 to 2017, and stated a fact from the
  outdated CV ("2020 to the present"). The old rule allowed an older CV only for a year you typed.
- **"Show me her 2023 CV"** was read and summarised instead of shown (no download button).
- **"Who has more years?"** after a comparison was labelled "partly general".

Compared with phase 10's rule-guarded chat (25 of 26), the agent is freer and more natural, and less exact on these
cases. Options, yours to choose: a stronger model for the chat (`OPENAI_MODEL`), or two narrow guards back (a ranking
uses only the requirements you stated when you stated some; an older CV only when you ask about an older CV).

### What the review of 10b found, and what changed

An independent review found 10 issues; all are fixed, each with a test:

| # | Issue | Fix |
|---|---|---|
| 1 | The citation retry could need a 10th call, past the cap: a working LLM became "LLM down" | the retry only when a call is left; otherwise the warning line |
| 2 | "and the women?" after a list was not refused (no selecting word in it) | a one-line follow-up that names a protected attribute is judged together with the earlier question |
| 3 | A pasted ad's "Must be under 30" reached the LLM when the message selected nobody | a message of several lines never passes on a line that names a protected attribute |
| 4 | Saved job posts could come back through memory (cited ids sent back by a client) | memory carries CV passages only |
| 5 | Asking "which Lina?" always cost a retry and a warning: the agent had nothing to cite | an ambiguous name comes with each person's Profile passage |
| 6 | A string where a list was expected was split into letters, or dropped in silence | one string is a list of one; a wrong number of years is said |
| 7 | "Her previous jobs" carried an outdated CV through memory | only when THIS question asks for an older CV, version or resume |
| 8 | An unexpected error in the demo left "…" and lost the question | the error is said in the chat, and the question stays in the box |
| 9, 10 | A prompt line contradicting another; leftovers of removed rules | fixed |

These fixes change what the LLM sees in a few cases (an ambiguous name, memory), and no paid call was left to measure
them again: the numbers above are the last measurement. Checks: 367 offline tests; `make check` equals the baseline.
The demo was running, so every paid run used a copy of the index; restart the demo to use the new code.

**Measured again in phase 11** (2026-11-18, after these fixes, with every turn traced to Langfuse): 23 of 27 turns,
76 LLM calls, your conversation 5 of 5. Still failing: c02.1 and c02.2 (SQL added to a stated Python job), c06.1 (a
marker on a cited comparison), c09.2 ("her earlier jobs" read as her older CV, 8 calls). See `phase-11.md`.
