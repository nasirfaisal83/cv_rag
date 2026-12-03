# Phase 2 · The CV database

Course week it mirrors: 2 (the papers table in PostgreSQL). Here the table holds CVs and job posts.

## Why

Search answers from passages, three at most. "Show me Lina Haddad's CV" needs the document itself, and a top-3
search returned 3 of her 5 sections (measured before this plan). So every document is now also stored whole and
is fetched by candidate, not by similarity. Search and answers do not change in this phase. The agent that
uses the database arrives in phase 3.

## What was built

| What | Where |
|---|---|
| **One table, `documents`**: doc id, kind (cv or job), every header field (title, candidate id, job id, name, headline, location, years, languages as a list, department, status, updated), file name, file path, a hash of the file, the whole text, the sections, and when it was stored. | `cv_rag/services/database.py` |
| **Where it lives**: a SQLite file inside the index folder, `index/cv_rag.db`. Any SQLAlchemy address works through `CV_RAG_DATABASE_URL`. | `cv_rag/settings.py`, `.env.example` |
| **`index` fills it** from the same loaded documents that it chunks, under the same index lock: delete every row, insert every row, one transaction. | `cv_rag/pipeline.py` |
| **A removed CV is really gone**: SQLite runs with `secure_delete`, which overwrites deleted rows. Without it the text stays in unused pages of the file. | `cv_rag/services/database.py` |
| **Fetch**: `get_cv(candidate_id, version=None)` gives the current CV; an older one only by the year it was updated or by its doc id. Also `list_versions`, `get_job`, `list_candidates`, `count`. | same |
| **Strict name lookup**: `find_candidates(text)` returns every name a text mentions, in order, with the candidates it points at. | same |
| **Two commands** that read only the database. | `cv_rag/__main__.py` |
| A `Document` now remembers the path of its file. | `cv_rag/documents.py` |
| One new package, `sqlalchemy 2.1.8`. Nothing else moved; `uv pip check` passes. | `requirements.txt`, `constraints.txt` |

### How a name is matched

| In the text | Counts as a name? |
|---|---|
| `CAND-009`, `cand-009`, `cand-009-2023` | yes, always (a doc id names its candidate) |
| `Tamar Klein`, `TAMAR KLEIN` | yes, always |
| `Klein's CV`, `the CV of Klein`, `the profile for Tamar`, `Tamar resume` | yes: a first or last name next to a CV word |
| `Who knows Cohen's kappa?`, `Who used Maya for 3D modelling?` | no: a first or last name alone is just a word |
| `Lina's CV` when two candidates are called Lina | yes, and it points at both: the caller fetches nobody and lists them |

A wrong person is worse than no person, so the rule prefers to find nobody.

## How to run it

```bash
python -m cv_rag index                         # now ends with "… 25 documents in the database"
python -m cv_rag cv "Tamar Klein"              # her current CV, whole, with the path of its file
python -m cv_rag cv CAND-009 --version 2023    # the older one, only because it was asked for
python -m cv_rag cv Klein                      # the argument IS a name, so a last name alone is enough here
python -m cv_rag cv "Lina Haddad" --json       # the row as data
python -m cv_rag candidates                    # all 20, with how many CVs each has
pytest tests/test_database.py                  # the 6 database tests
```

## Measured numbers

| | Before | After |
|---|---|---|
| Offline tests | 51 | 57 |
| Documents that come back from the database equal to their file | none | 25 of 25 (22 CVs, 3 job posts): same text, same header fields |
| Candidates found by id and by full name, in any case | none | 20 of 20 |
| Sections of a CV that one request can return | 3 of 5 (search) | 5 of 5 (fetch) |
| Time for `python -m cv_rag cv "Lina Haddad"` | no such command | 0.9 s (no model is loaded) |
| Size of the database file | none | 78 KB |

Checked on the real index:

- `cv "Tamar Klein"` prints all five sections of `cand-009` and says "other versions: 2023 (cand-009-2023, superseded)".
- `cv CAND-009 --version 2023` prints the older CV (Node.js). `cv cand-017-2024` does the same for the other candidate with two CVs.
- `cv "Nobody Here"` and `cv CAND-004 --version 1999` say what is wrong and end with exit code 1.
- **While the demo holds the index**, `cv` and `candidates` still work, and `ask` is still refused. Reading the
  database needs neither Chroma nor a model.
- **A removed CV leaves no trace**: the test that reads every byte under the index folder now also reads the
  database file, and passes.

## Not done in this phase, on purpose

- **PostgreSQL has not been run.** The code only needs a different address, but the `psycopg` package and the
  container arrive in phase 7. Until then only SQLite is tested.
- **Nothing in search or in answers uses the database yet.** That is phase 3.
- **The database is replaced whole on every `index`.** Phase 6 makes it part of an index version.

## Gate

| Check | Result |
|---|---|
| All 22 CVs and 3 job posts come back equal to their files | yes (test) |
| All 20 candidates are found by id and by full name | yes (test) |
| The 51 earlier tests and the golden snapshot | still pass: 57 in total |
| `make check` | every quality column equals the baseline |
| The two commands on the real index | work, also while the demo runs |

## What this means for the CV entry

Now true: "retrieves any CV from a database on request" from the command line, and "SQLAlchemy on SQLite". "On
PostgreSQL" becomes true in phase 7, and fetching through the agent in phase 3.
