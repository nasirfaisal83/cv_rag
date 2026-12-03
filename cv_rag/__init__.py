"""cv_rag: a small, measured RAG pipeline over candidate CVs.

Read it in this order: documents → chunking → index → filters → query → graph → retrieval → pipeline → evaluate.
"""
from .pipeline import Config, Pipeline, Result  # noqa: F401

__all__ = ["Config", "Pipeline", "Result"]
