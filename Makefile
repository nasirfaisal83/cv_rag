# Shortcuts for the commands used most. `make help` lists them. Run from the repo root.
PY := .venv/bin/python

.PHONY: help test integration secrets up-cache up-db up-search up-app up-trace trace-wipe ingest-app health down down-all index ingest compare check baseline eval agent-eval api-eval cache-eval serve api traces match bot

help:        ## show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-9s %s\n", $$1, $$2}'

test:        ## the offline tests (406): no network, no models, about two minutes
	$(PY) -m pytest -q

integration: ## the tests against the real containers (start them first: make up-cache up-db)
	$(PY) -m pytest -q -m integration

index:       ## read data/ and build the index again from nothing
	$(PY) -m cv_rag index

ingest:      ## bring the index up to date with data/: only what changed is embedded; works while the API runs
	$(PY) -m cv_rag ingest

compare:     ## the ablation ladder as a table (real models, about 30 s)
	$(PY) -m cv_rag compare

check:       ## fail if any quality column of the ladder differs from eval/baseline.json
	CV_RAG_LLM=none $(PY) -m cv_rag compare --check eval/baseline.json

baseline:    ## write eval/baseline.json again (only after a change in quality that you mean)
	CV_RAG_LLM=none $(PY) -m cv_rag compare --save eval/baseline.json

eval:        ## one row per question for the full preset, with the relevance score
	$(PY) -m cv_rag eval --config full

agent-eval:  ## the agent next to the pipeline on the three question files, with no LLM (free)
	CV_RAG_LLM=none $(PY) -m cv_rag eval --agent

api-eval:    ## the same questions through the HTTP API, in process: must equal `make eval` (free)
	CV_RAG_LLM=none $(PY) -m cv_rag eval --via-api

cache-eval:  ## the questions twice through the API's cache, with no LLM: the second pass must be identical (free)
	CV_RAG_LLM=none $(PY) -m cv_rag eval --cache

serve:       ## the demo at http://127.0.0.1:7863
	$(PY) -m cv_rag serve

api:         ## the HTTP API at http://127.0.0.1:8000 (needs a key: python -m cv_rag apikey)
	$(PY) -m cv_rag api

traces:      ## what the system did for the last 20 questions (needs CV_RAG_TRACE=jsonl in .env)
	$(PY) -m cv_rag traces

match:       ## who fits each job post, by the rules alone (no LLM; works beside the API)
	@for job in JOB-BE-02 JOB-DA-03 JOB-ML-01; do $(PY) -m cv_rag match $$job --top 5; done

bot:         ## the Telegram bot, a client of the API (needs the CV_RAG_TELEGRAM_* lines; sends through Telegram)
	$(PY) -m cv_rag bot

# ---- Docker (compose.yml). Each service is switched on on its own; every port is on 127.0.0.1 only.
secrets:     ## make the passwords of the containers, once (secrets/, git-ignored, readable by you only)
	$(PY) docker/make_secrets.py

up-cache:    ## Redis, the answer cache (needs: make secrets)
	docker compose --profile cache up -d --wait redis

up-db:       ## PostgreSQL, the CV database (needs: make secrets)
	docker compose --profile db up -d --wait postgres

up-search:   ## OpenSearch, a second search engine (needs: make secrets; about 1.5 GB of memory)
	docker compose --profile search up -d --wait opensearch

up-app:      ## the API in its own container, at http://127.0.0.1:8000 (builds the image the first time)
	docker compose --profile app up -d --build api

up-trace:    ## Langfuse at http://127.0.0.1:3000: every question as a timeline (needs: make secrets; two minutes; about 2 GB of memory)
	docker compose --profile trace up -d --wait langfuse-web langfuse-worker

trace-wipe:  ## stop Langfuse AND delete everything it holds: every trace, its login, its settings
	docker compose --profile trace down --volumes

ingest-app:  ## bring the container's index up to date with data/ (while it runs)
	docker compose --profile app exec api python -m cv_rag ingest

health:      ## is the API up? (the detailed state of each backend: GET /api/v1/health with a key)
	@curl -sS --max-time 5 http://127.0.0.1:8000/health && echo

down:        ## stop the containers; their data stays (the index volume, PostgreSQL's rows, Langfuse's traces)
	docker compose --profile cache --profile db --profile search --profile app --profile trace down

down-all:    ## stop the containers AND delete their data: the index volume, PostgreSQL's rows, the traces, Langfuse's too
	docker compose --profile cache --profile db --profile search --profile app --profile trace down --volumes

