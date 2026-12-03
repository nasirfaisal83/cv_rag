# Phase 8 · OpenSearch as a second search engine

Course weeks it mirrors: 3 and 4 (keyword search, then hybrid search, in OpenSearch).

## Why

The first step of every search, finding the 20 candidate passages, ran inside the program: Chroma for meaning, a
keyword index of my own for words. That is right for 25 CVs on one machine. For many thousands of CVs, or several
servers, the usual answer is a search server. The question this phase answers: can the engine be swapped without
changing a single answer?

## What was built

| What | Where |
|---|---|
| **One setting chooses the engine**: `CV_RAG_SEARCH=local` (the default) or `opensearch`. It is a field of `Config`, the same on every rung of the ladder, so the cache key and the ladder see it. | `cv_rag/pipeline.py`, `cv_rag/settings.py` |
| **One seam**: the retriever asks each engine `find(query, k, filters)`, and each engine writes the filter its own way. | `cv_rag/retrieval.py`, `cv_rag/index.py` |
| **The third form of the filter rule**, `Filters.to_opensearch()`. | `cv_rag/filters.py` |
| **The index layout**: an analyzer that cuts words exactly as `tokenize` does, BM25 with our k1 and b, 384-number vectors compared by cosine. One index per chunking and index version. | `cv_rag/services/opensearch/index_config.py` |
| **The two queries**, as plain dicts, with the filter inside both. | `cv_rag/services/opensearch/query_builder.py` |
| **The client and the two engines**: hits come back as ids, are mapped to the version's chunks, and are checked again against the rule. | `cv_rag/services/opensearch/client.py` |
| **`ingest` fills OpenSearch** with the same chunks and vectors when it is set up, and builds when OpenSearch lacks the current version. The clean-up deletes the indexes of old versions; `outside-db` lists and forgets them. | `cv_rag/services/ingestion.py`, `cv_rag/index.py`, `cv_rag/__main__.py` |
| **`compare --backend opensearch`**. | `cv_rag/__main__.py` |
| **OpenSearch in a container** with security on: our own certificate authority and certificates, two users (`admin`, `cv_rag`), no demo users, TLS checked, port 9200 on 127.0.0.1, 1.5 GB. | `compose.yml`, `docker/opensearch.yml`, `docker/opensearch-security/`, `docker/make_secrets.py` |
| **22 new tests**: 15 offline, 7 against the real OpenSearch. | `tests/test_opensearch_queries.py`, `tests/test_integration.py` |
| One package: `opensearch-py 2.8.0`. | `requirements.txt`, `constraints.txt` |

## How to run it

```bash
make secrets                      # adds OpenSearch's certificates and users
make up-search                    # OpenSearch at https://127.0.0.1:9200
# in .env: CV_RAG_OPENSEARCH_URL, CV_RAG_OPENSEARCH_PASSWORD_FILE, CV_RAG_OPENSEARCH_CA_FILE (make secrets prints them)
python -m cv_rag ingest           # fills OpenSearch too
python -m cv_rag compare --backend opensearch
CV_RAG_SEARCH=opensearch python -m cv_rag ask "Which candidates know Kubernetes?"
make integration                  # 14 tests against Redis, PostgreSQL and OpenSearch
```

## Measured numbers

| | Result |
|---|---|
| The ladder on OpenSearch, 8 rungs × 15 questions | equal to the saved baseline in every quality column (`compare --backend opensearch --check eval/baseline.json`) |
| Search by meaning, top 20, 15 questions × 2 chunkings | equal to an exact search over the same vectors, as Chroma's is |
| Search by keywords, top 20, 15 questions × 2 chunkings × with and without the version filter | the same 20 passages in 56 of 60; in 4, the passages at ranks 20 and 21 swap, scores within 0.5 to 1.5% |
| Word cutting | identical to `tokenize` on all 152 passages |
| `eval --via-api` on both question sets | equal on both engines |
| The agent with no LLM, both question sets | identical rows; 209 ms a question on OpenSearch, 154 ms here |
| The API container searching in OpenSearch | equal to the pipeline here on both question sets |
| Memory | OpenSearch 1.1 GB of its 1.5 GB limit |
| Offline tests | 215 (200 before), plus 14 integration tests |

**Security**, checked on the running container: `cv_rag` may create, read and delete `cv_rag-*` indexes and gets
403 on anything else, the security index included. No credentials, `admin/admin`, `kibanaserver/kibanaserver`,
`readall/readall` and a wrong password all get 401. A client that does not trust our certificate authority cannot
connect.

## What went wrong on the way

**OpenSearch first scored lower on four rungs of the ladder** (for example the first rung: hit@3 0.75 instead of
0.67, recall 0.53 instead of 0.69 on the second). The full row was already equal, so the agent and the API would
not have shown it. An exact search over the same vectors showed that Chroma was exact and OpenSearch was not: for
6 of 30 searches its top 20 differed. Lucene's HNSW keeps only as many candidates as it is asked for. With 50 or
more it is exact here; it now keeps 100, and every rung equals the baseline.

## What the review found, and what changed

As in phases 4 to 7, a second reviewer attacked the new code before this report, and found nine defects under
green checks. Each is fixed and has a test, and every check above was run again afterwards.

| What was wrong | What it is now |
|---|---|
| **A failed write to OpenSearch printed whole CV passages** into the terminal and the container's log (opensearch-py puts every failed document in its error message). | The error names only how many passages failed, the kind of error and their ids. |
| **While OpenSearch was down, no CV could be removed**, even with the local engine in use; `ingest` crashed with a long traceback, and, unable to tell, rebuilt for nothing. | "Cannot ask" is no longer "does not hold". `ingest` builds and publishes the version without OpenSearch, says so, and fills OpenSearch at the next run. Seen working with OpenSearch stopped. |
| **An index OpenSearch made by itself, or one with old settings, was accepted** as long as it had the right number of passages. | Every index carries a mark of the layout it was built with; one without it is not used, and `ingest` rebuilds. OpenSearch may no longer create a `cv_rag-*` index by itself. |
| **Some questions got HTTP 400**, reported as "cannot be reached": more than 2 147 483 647 years, or more than 1 024 words. | Such a years filter matches nothing, as it does here; a question is searched by its first 1 000 words. A refused search is reported as our error, not as an outage. |
| **`outside-db --forget` accepted this index's own id** with SQLite, and `*`, which matches every index folder. | It takes an index id only, and its own id only with `--force`. |
| **Two letters were cut into words differently** by OpenSearch and by `tokenize`: the Kelvin sign and "İ". | `tokenize` lowers A to Z only, as OpenSearch does. No CV here has those letters, so no result moved. |
| **An `http://` address switched TLS off** and sent the password in clear. | Only `https://` is accepted. |
| **A trace called an OpenSearch outage `internal_error`.** | `search_unavailable`. |
| **One test could not fail.** | It now checks from a second program that the version was let go of. |

## Different from the plan

- **Two requests, not one**: the vector and the keyword search are sent separately, as the retriever asks for
  them. Merging stays in Python, as planned.
- **The admin user exists**, for setting up and troubleshooting; cv_rag never uses it.
- **The vector size of an index comes from the vectors**, so the tests' small fake vectors fit too.
- **The health endpoint** says which engine is in use and whether it answers.

## Not done in this phase, on purpose

- **One node.** No replicas, no snapshots, no OpenSearch Dashboards.
- **Changing an OpenSearch password later** needs the security admin tool: `make secrets` never changes one.
- **The certificates last two years.**

## Gate

| Check | Result |
|---|---|
| The ladder on both engines | equal, every quality column, every rung; no outdated CV in the full row |
| The filters agree | 46,200 cases offline; in OpenSearch a filtered search never returns the old CV that an unfiltered one finds |
| The analyzer equals `tokenize` | every passage |
| Both engines hold the same data | the same ids and metadata; the same vectors (the meaning search is exact) |
| Security | as above |
| A removed CV is gone | after `ingest`, no OpenSearch index holds it (a test) |
| The API on OpenSearch | equal to the pipeline here on both question sets |
| Nothing else changed | 215 offline tests with the snapshot untouched; `make check` on the local engine |
| The review | nine defects found, fixed and tested; every check run again, the container on OpenSearch included |
