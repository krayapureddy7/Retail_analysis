"""
retriever.py — Semantic search over the FAISS vector store.

Responsibilities
----------------
* Encode a user question via the embedding model.
* Call VectorStore.search() with configurable top-k and similarity threshold.
* Return a typed list of RetrievedChunk objects.

This module is deliberately thin: it knows only about embedding and search,
not about prompts or generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vector_rag import config
from vector_rag.embeddings import BaseEmbeddingModel, get_default_embedder
from vector_rag.utils import get_logger
from vector_rag.vector_store import SearchResult, VectorStore

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain type
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """A chunk returned by semantic search, with its score and provenance."""

    text: str
    score: float
    source: str
    chunk_id: str
    metadata: dict = field(default_factory=dict)
    rank: int = 0


# ---------------------------------------------------------------------------
# SemanticRetriever
# ---------------------------------------------------------------------------

class SemanticRetriever:
    """
    Embeds a question and searches the VectorStore for relevant chunks.

    Parameters
    ----------
    store : VectorStore
        A ready (built or loaded) FAISS vector store.
    embedder : BaseEmbeddingModel | None
        Embedding backend; defaults to ``SentenceTransformerEmbedder``.
    top_k : int
        Default number of results to return.
    threshold : float
        Default minimum similarity score.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: BaseEmbeddingModel | None = None,
        top_k: int = config.TOP_K,
        threshold: float = config.SIMILARITY_THRESHOLD,
    ) -> None:
        self._store = store
        self._embedder = embedder or get_default_embedder()
        self._top_k = top_k
        self._threshold = threshold

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """
        Return the top-k most semantically similar chunks for *question*.

        Parameters
        ----------
        question : str
            Natural language query.
        top_k : int | None
            Override the default top-k; falls back to constructor value.
        threshold : float | None
            Override the default similarity threshold.

        Returns
        -------
        list[RetrievedChunk] sorted by descending similarity score.
        """
        if not question.strip():
            logger.warning("Empty question passed to retriever; returning no results.")
            return []

        if not self._store.is_ready():
            logger.warning("VectorStore is empty; returning no results.")
            return []

        effective_k = top_k if top_k is not None else self._top_k
        effective_threshold = threshold if threshold is not None else self._threshold

        logger.info("Encoding question and searching FAISS (top_k=%d)…", effective_k)
        query_vec: np.ndarray = self._embedder.encode([question])
        results: list[SearchResult] = self._store.search(
            query_vector=query_vec[0],
            top_k=effective_k,
            threshold=effective_threshold,
        )

        retrieved: list[RetrievedChunk] = [
            RetrievedChunk(
                text=r.chunk.text,
                score=r.score,
                source=r.chunk.source,
                chunk_id=r.chunk.chunk_id,
                metadata=r.chunk.metadata,
                rank=r.rank,
            )
            for r in results
        ]

        logger.info("Retrieved %d chunk(s) for question.", len(retrieved))
        return retrieved
