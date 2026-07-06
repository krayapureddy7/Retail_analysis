"""
vector_rag — Production-style versioned semantic RAG package.

Public API
----------
VectorRAGPipeline : End-to-end pipeline (retrieve → prompt → generate).
IngestPipeline    : Build / load the FAISS vector store.
"""

from __future__ import annotations

from vector_rag.ingest import IngestPipeline
from vector_rag.pipeline import VectorRAGPipeline, PipelineResult

__all__ = [
    "IngestPipeline",
    "VectorRAGPipeline",
    "PipelineResult",
]
