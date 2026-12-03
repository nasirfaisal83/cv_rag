# Phase 7 · Docker, Redis and PostgreSQL

Course weeks it mirrors: 1 (the Docker Compose stack) and 6 (the Redis cache). The course's Langfuse is left out,
by choice: it needs six more containers and 16 GB of memory, and Docker here has 7.6 GB.

## Why

Until now everything ran as programs on this machine, with a cache that forgot everything at each restart and
a database that only SQLite had ever run. A service that others can run needs to be one command away, with its
cache and its database as separate, replaceable pieces.

## What was built

| What | Where |
|---|---|
| **`compose.yml`** with three services, each switched on on its own: `redis` (profile `cache`), `postgres` (`db`), `api` (`app`). Every port on 127.0.0.1. Memory limits 128 MB, 256 MB, 2 GB. | `compose.yml`, `Makefile` |
| **The API image**: Python 3.12 slim, CPU torch 2.2.2 and the other pinned versions, the two MiniLM models inside, no Gradio, a user without root rights, a read-only file system. | `Dockerfile`, `.dockerignore`, `requirements-api.txt`, `docker/entrypoint.sh` |
| **Passwords in files**: `make secrets` writes them once into `secrets/` (git-ignored; a folder only you can open); each service gets its own as a compose secret. | `docker/make_secrets.py`, `cv_rag/settings.py` |
| **`RedisCache`**: 0.25 s timeouts, no retries, 30 s pause after a failure, JSON, one-hour lifetime. | `cv_rag/services/cache.py` |
| **A versioned outside database**: every row carries the id of its index folder and its version; old versions' rows go with their folder; PostgreSQL rewrites the table afterwards. | `cv_rag/services/database.py`, `cv_rag/index.py` |
| **Health per backend**: `/api/v1/health` says ok, degraded or off for the cache, the database and the trace. | `cv_rag/api/routers/health.py` |
| **`eval --via-api --api-url URL`**: the questions to a running API (the container) over real HTTP. **`eval --cache`** uses Redis when it is the configured cache. | `cv_rag/__main__.py` |
| **The folders as settings** (`CV_RAG_INDEX_DIR`, `CV_RAG_DATA_DIR`), so the container uses `/index` and `/data`. | `cv_rag/pipeline.py`, `cv_rag/settings.py` |
| **26 new tests**: 19 offline, 7 against the real containers (`make integration`). | `tests/test_backends.py`, `tests/test_integration.py` |
| Two packages: `redis 6.4.0`, `psycopg 3.3.9`. Nothing else moved. | `requirements.txt`, `constraints.txt` |

## How to run it

```bash
make secrets                 # once
make up-cache up-db          # Redis and PostgreSQL
make integration             # the 7 tests against them
make up-app                  # the API container at http://127.0.0.1:8000 (builds the image the first time)
make ingest-app              # after a change in data/, while it runs
make down                    # stop them all; the data stays
```

To use Redis and PostgreSQL from the programs on this machine, add the lines `make secrets` prints to `.env`.
After that, `python -m cv_rag index` once, so the CVs are written to PostgreSQL.

## Measured numbers

| | Result |
|---|---|
| Offline tests | 200 (181 before), plus 7 integration tests |
| The API image | 2.79 GB (I had estimated about 2 GB) |
| Memory in use | API 689 to 749 MB, Redis 8.5 MB, PostgreSQL 62 to 65 MB |
| The container, start to first answer, index already built | 15 to 29 s (loading the models, checking the index) |

**The container answers like the pipeline here**: both question sets over real HTTP, every quality column and
every question equal, relevance scores included.

**Redis**, measured on the container:

| | Time per question |
|---|---|
| Redis up, first time | 0.55 to 1.3 s |
| Redis up, again | 7 to 11 ms, from Redis |
| Redis stopped (and the API restarted) | 0.24 to 0.74 s, health "degraded", no error |

With Redis as the cache, `eval --cache` was run twice, as two separate programs: the second found all 15
answers in Redis without searching, and they equalled the first program's.

**PostgreSQL**:

- `make check` and `eval --via-api` on both question files pass with the CVs in PostgreSQL.
- An integration test compares all 25 documents field by field with SQLite: equal.
- **A removed CV**: after `ingest`, no row and no table file holds it. In a first run one file still did:
  `pg_statistic`, where PostgreSQL keeps sample values for its planner. The personal columns are now never
  sampled. PostgreSQL's write-ahead log still holds the text until it recycles the log; that is stated as a
  limit.

**With gpt-4o-mini, from inside the container** (2 paid calls, of the 3 you allowed):

| Call | Result |
|---|---|
| A streamed answer | 31 pieces, first byte after 2.4 s, finished after 6.4 s |
| "who knows k8s?" through the agent | the 4 people, 1 LLM call, no fallback, 2.6 s |

## What the review found, and what changed

As in phases 4 to 6, a second reviewer attacked the new code before this report, and found ten defects under
green checks. Each is fixed and has a test, and every check was run again afterwards, the container included.

| What was wrong | What it is now |
|---|---|
| **A copied index folder kept its original's identity**, so in PostgreSQL the copy and the original deleted and overwrote each other's rows. CLAUDE.md even tells you to copy the folder for a second reader. | The identity records the folder it belongs to. A copy is a new index: it has no rows until its first build, which gives it its own id. With SQLite a copy simply reads its own files. |
| **Rows of an index that no longer exists stayed in PostgreSQL forever** (its folder deleted, a volume removed, PostgreSQL switched off before a CV was removed). | `python -m cv_rag outside-db` lists every index that has rows, and `--forget <id>` deletes them. |
| **`ingest` said "nothing changed" when PostgreSQL had no rows** for the current version, and the container then restarted in a loop. | `ingest` builds when the database in use lacks the version's rows. Seen working: the rebuilt container filled PostgreSQL by itself at start. |
| **A PostgreSQL error printed other candidates' CV text**, into Docker's logs; and a CV with a NUL character, which SQLite accepts, made the PostgreSQL build fail. | Query values are never in an error message, the command line prints one line, and NUL characters are dropped when a file is read. |
| **A PostgreSQL that could not be reached broke every endpoint** at the next version switch, and every request rebuilt a pipeline. | The API stays on the version it holds and tries again in 5 s. The clean-up of a version another program holds runs at most every 10 s. |
| **The table rewrite could stall every reader**, and was never retried when it failed. | It waits at most 1 s for the table, and is retried at every `ingest` while dead rows remain. |
| **`.env` could move the container's folders and address**; and on Linux the containers' users could not read the 0600 secret files. | The container's own settings are fixed in `compose.yml`. The secret files are 0644 inside a folder only you can open. |
| **A value in Redis that is not one of our answers gave 500.** | It is a miss. |
| **A slow Redis was never paused**: 0.25 s per call, several calls per request. | A call slower than 0.25 s counts as a failure and pauses Redis for 30 s; no extra calls when a connection opens. |
| **The test network guard could not see PostgreSQL connections** (made in C). | PostgreSQL's connect is guarded where it is called. |

Also: more Redis commands are disabled (`FLUSHDB`, `DEBUG`, `REPLICAOF`, `SAVE` and others); the detailed health
says "redis" when the cache is Redis; `eval --cache` says when its first pass was already served from the cache.

## Different from the plan

- **The image is 2.79 GB**, not about 2 GB.
- **PostgreSQL does not sample the personal columns.** Found by the removed-CV check, not planned.
- **The container's LLM and key hashes can be overridden from the shell for one run**
  (`CV_RAG_LLM=none CV_RAG_API_KEY_HASHES=… make up-app`). I used that to test it without your keys.
- **`eval --via-api --api-url`** is new: the plan only had the in-process comparison.

- **The secret files are 0644**, inside `secrets/`, which only you can open: compose mounts each file into its
  container as it is, and the users inside must read them.
- **The container was also run with its CVs in PostgreSQL and its cache in Redis**: equal to the pipeline on both
  question sets.

## Not done in this phase, on purpose

- **Langfuse**, as you chose.
- **No HTTPS**, and no demo in a container (the demo can run here as a client of the API container).
- **`docker inspect` shows the API container's environment**, which comes from your `.env`. The Redis and
  PostgreSQL passwords are not in it; your OpenAI key is.
- **The write-ahead log of PostgreSQL** keeps a removed CV's text until it is recycled.

## Gate

| Check | Result |
|---|---|
| Nothing open to the network | every published port on 127.0.0.1 |
| Redis needs its password | refused without it and with a wrong one; `CONFIG` and `FLUSHALL` are disabled (a test) |
| The image holds no secret and no CV | no `.env`, data, index, database or password file in it; its history holds no key |
| Redis is optional | with Redis stopped the API starts and answers as fast as with no cache |
| The cache in Redis changes nothing but the time | warm equals cold, and a second program reads the first one's answers |
| PostgreSQL holds what SQLite holds | the same rows; `make check` and `eval --via-api` pass |
| A removed CV leaves PostgreSQL | no row, no table file (the log aside) |
| The API in its container | equal to the pipeline on both question sets; the hosted LLM reached |
| Nothing else changed | 200 offline tests with the snapshot untouched; 7 integration tests |
| The review | ten defects found, fixed and tested; every check run again, the container with PostgreSQL and Redis included |
| Memory | measured, above |
