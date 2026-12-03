# Phase 6 · Incremental ingestion and index versions

Course week it mirrors: 2 (fetching new papers into the database on a schedule). Here the "new papers" are
new or changed CVs in a folder.

## Why

Until now there was one way to change the index: `index`, which rebuilds everything, and which is refused
while any program reads the index. So adding one CV meant stopping the API, embedding all 25 documents again,
and starting it again. And the index was rebuilt in place: a reader in the middle of a rebuild crashed.

## What was built

| What | Where |
|---|---|
| **`python -m cv_rag ingest`**: loads `data/`, compares it with the version in use, and builds the next version. Only text that changed is embedded. | `cv_rag/services/ingestion.py`, `cv_rag/__main__.py` |
| **Index versions**: `index/versions/<n>/`, marked `COMPLETE` as the last step, then named in `index/CURRENT` in one step. | `cv_rag/index.py` |
| **Vectors as a plain file** beside each Chroma store, so the next build can reuse them without opening a store that another program has open. | `cv_rag/index.py` |
| **Old versions are deleted as soon as nobody reads them.** | `index.prune` |
| **The API moves to a new version between two questions.** Each request works with its own copy of what the server holds, from start to end. | `cv_rag/api/dependencies.py` |
| **The demo on its own does the same** before each question. | `cv_rag/app.py` |
| **Which CV is current is computed**: the newest `updated` date of a candidate. | `ingestion.resolve_status` |
| **A strict loader**: nothing is loaded silently. | `cv_rag/documents.py` |
| **`index` is the same build** with nothing reused. One layout, one code path. | `cv_rag/pipeline.py` |
| **28 new tests.** | `tests/test_ingestion.py`, `tests/test_units.py` |
| No new package. | |

### The layout

```
index/
  CURRENT              the number of the version in use, replaced in one step
  versions/3/
    sections/  naive/  each: the Chroma store, chunks.json, vectors.npz
    cv_rag.db          the CV database of this version
    version.json       what it was built from: a hash per source file, the embedding model
    COMPLETE           written last: without it, nobody reads this folder
    .lock              held by the program that reads this version
```

### The rules

| Rule | Why |
|---|---|
| A version is never changed once built. | A reader sees the old index or the new one, never half of each. |
| Each version has its own lock. | A new version can be built while a program still answers from the old one. |
| A version nobody reads is deleted. | It still holds the text of every CV that was removed since. |
| A vector is reused only for the same text from the same model. | Anything else could keep a vector for text that no longer exists. |
| Metadata and the database are always written fresh. | A header that changed can never keep an old value. |
| The newest CV of a candidate is the current one; if the dates cannot say, the run stops. | A guess would put an outdated CV in front of HR. |
| A file that does not belong stops the run. | A CV that is silently skipped is a candidate who silently disappears. |

## How to run it

```bash
python -m cv_rag ingest              # after adding, changing or removing a file in data/
python -m cv_rag ingest --force      # build a new version although nothing changed
python -m cv_rag index               # the full rebuild: every chunk embedded again
pytest tests/test_ingestion.py       # the 27 ingestion tests
```

It can run while the API or the demo is running. A new CV goes into `data/candidates/` as a `.md` or `.txt`
file with a header, or as a PDF or DOCX with a small `.meta` file beside it (`cv.pdf.meta`, lines such as
`candidate_id: CAND-021`).

## Measured numbers

| | Before | After |
|---|---|---|
| Offline tests | 153 | 181, in 41 s |
| Adding one CV | stop the API, embed all 152 chunks again | `ingest` while it runs: 2 chunks embedded |
| A run when nothing changed | 152 chunks embedded | 0, and nothing is built |

With the real embedding model, on a copy of the data:

| Step | Embedded | Reused | Time |
|---|---|---|---|
| The first build | 152 | 0 | 10.4 s |
| A second run, nothing changed | 0 | nothing built | 0.01 s |
| Both hand-written `status: superseded` lines deleted | 0 | 152 | 0.2 s |
| One CV edited | 3 | 149 | 0.8 s |

- **After both `superseded` lines were deleted**, the two old CVs were marked superseded by their dates, and
  the ladder on that index equals the baseline in every quality column, with no outdated CV.
- **On the real index**: `index` built version 1; `ingest` said "nothing changed"; `ingest --force` built
  version 2 from 152 reused vectors and 0 new ones, and deleted version 1. `make check` on version 2 equals
  the baseline. So an index built only from reused vectors gives the same ladder as a full rebuild.
- **With a real server running** on the copy: a CV was added and `ingest` was run from a second program. The
  server's next question was answered from the new version, by search, by the agent and by the database
  alike, and the old version was deleted. Then the CV was removed and `ingest` was run again: the server
  refused the same question, one version was left on the disk, and no file under the index held the name.

## What went wrong on the way

The first real two-program check showed that the server's **first** version stayed on the disk until the
server stopped, although later ones were deleted. The cause was not in this project's logic: the model
library keeps the call stack it was first imported from, and that stack went through `Pipeline.__init__`, so
the first pipeline of a program could never be let go of. The offline tests could not see it, because they
use fake models. Models are now built on a thread of their own, whose stack holds nothing, and a test builds
a "model" that keeps its stack to prove it.

## What the review found, and what changed

As in phases 4 and 5, a second reviewer attacked the new code before this report, and found ten defects under
green checks. Each is fixed and has a test, and every check was run again afterwards.

| What was wrong | What it is now |
|---|---|
| **A request to the API during an `ingest` could delete the version being built**, or the one just published: the clean-up took "not current and not locked" for garbage. | Only versions older than the current one are ever deleted, and a folder is locked while it is deleted. |
| **A wrong or empty data folder was published as the index**, and the good version was deleted. A folder reached through a link was skipped in silence. | No document found stops the run and leaves the index as it is. A link to a folder is named and stops the run. |
| **An outdated CV could become the current one**: dates were checked as dates but ranked as text, so `20241201` beat `2024-12-31`. | One spelling is a date (`2026-01-31`), and CVs are ranked by the date itself. |
| **`status: Current` or a typo hid a CV without a sound**, and `cand-009` and `CAND-009` were one person for the status and two for the database. | A status is `current` or `superseded` in any case, anything else stops the run. A candidate id is one person in any case. |
| **The API answered 503 when another program opened the new version first**, although it still held a complete one. | It keeps answering from its version and looks again at the next question. |
| **A removed CV stayed on the disk** when the last reader of an old version was the demo or a one-shot command. | Every program cleans up what nobody reads when it ends, and the demo does so after it moved on. |
| **The database was opened by "whatever is current now"**, not by the pipeline's version, so an `ingest` in between gave search from one version and CVs from another. | The database is opened from the pipeline's own version, everywhere. |
| **What a document is came from its header**: a job post with a `candidate_id` line could take the place of a CV. | It comes from its folder. A job post with a `candidate_id` stops the run. |
| **A reader that had read `CURRENT` but not yet locked its version crashed** when an `ingest` finished in between. | A reader locks first and checks after, and looks again if the version was on its way out. |
| **A broken PDF or DOCX, or Word's lock file, ended the run with a raw error** that did not name the file. A cut-off vector file broke every later run. | The file is named. Word's lock files are not documents. A damaged vector file is ignored and embedded again. |

Also fixed: a change in the code that cuts the text (not in the files) is now seen as a change, because the
no-change check compares the chunks themselves.

Left as it is, for phase 7: with an outside database (`CV_RAG_DATABASE_URL`) the rows are replaced in place,
so a build that is interrupted at the very end can leave that database ahead of the index.

## Different from the plan

- **Old versions are deleted when nobody reads them**, not kept until a `--prune`. Phase 1 promised that a
  removed CV is really gone, and a kept version still holds its text.
- **The no-change check** compares a hash per source file (the file, the `.meta` beside it, its path, its
  computed status) and the chunks themselves with those of the version in use.
- **With `CV_RAG_DATABASE_URL`** (an outside database) the rows are replaced as before and are not versioned.
  That stays so until PostgreSQL is first run, in phase 7.

## Not done in this phase, on purpose

- **The folder is not watched.** You run `ingest`.
- **No OCR**, and no repair of badly spaced PDF text.
- **Only the default SQLite file is part of a version.**
- **Your running demo still reads the old layout.** I built the new index beside it and did not touch what it
  reads. The old folders (`index/sections`, `index/naive`, `index/cv_rag.db`) are removed by the first
  `ingest` or `index` after that demo is closed.

## Gate

| Check | Result |
|---|---|
| A second run embeds nothing | 0 embedded, nothing built, 0.01 s |
| One changed file embeds one document | 3 chunks of that CV, 149 reused |
| `ingest` equals a full rebuild | same chunks, vectors, database and results (a test); `make check` passes on a version built only from reused vectors |
| The newest CV wins by itself | with both status lines deleted, the ladder equals the baseline with no outdated CV |
| It works while the API runs | search, the agent and the database agree on the new version at the next question |
| A removed CV is really gone | no file under the index holds it once the server has moved on |
| Nothing else changed | 181 tests pass with the snapshot untouched; `eval --via-api` and `eval --cache` pass |
| The review | ten defects found, fixed and tested; every check above run again |

## What this means for the CV entry

Now true: "incremental ingestion with immutable index versions". Numbers to use: adding a CV embeds 2 chunks
instead of 152, and a running service picks it up at its next question with no restart.
