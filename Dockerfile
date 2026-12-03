# The API, as an image: the same pinned versions as the machine it was measured on, CPU only, no demo, no secrets, no CVs.
# Build: docker compose build api      Run: make up-app
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models ANONYMIZED_TELEMETRY=False

WORKDIR /app
COPY requirements-api.txt constraints.txt ./
# torch first, from PyTorch's CPU index (the default wheel brings 2 GB of CUDA); then the rest, at the measured versions.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 \
 && pip install -r requirements-api.txt -c constraints.txt

# The two small models, inside the image: at run time the container needs no Hugging Face and no download.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" \
 && chmod -R a+rX /opt/models

RUN useradd --create-home --uid 10001 app && mkdir -p /index /traces /data && chown app:app /index /traces
COPY --chown=root:root cv_rag /app/cv_rag
COPY --chown=root:root docker/entrypoint.sh /app/entrypoint.sh

USER app
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CV_RAG_NO_DOTENV=1 CV_RAG_IN_CONTAINER=1 \
    CV_RAG_INDEX_DIR=/index CV_RAG_DATA_DIR=/data CV_RAG_TRACE_DIR=/traces \
    CV_RAG_API_HOST=0.0.0.0 CV_RAG_API_PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
ENTRYPOINT ["/app/entrypoint.sh"]
