#!/bin/sh
# The API container: bring its own index up to date with /data, then serve. Nothing is embedded when nothing changed.
set -e
case "$(printf '%s' "${CV_RAG_LLM:-none}" | tr '[:upper:]' '[:lower:]')" in
  openai|none) ;;
  *) echo "CV_RAG_LLM=${CV_RAG_LLM} is not available in the container (the local 3 GB model is not in the image): using none." >&2
     export CV_RAG_LLM=none ;;
esac
python -m cv_rag ingest
exec python -m cv_rag api
