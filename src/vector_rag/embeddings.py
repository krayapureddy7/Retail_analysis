"""
embeddings.py — Sentence Transformer embedding wrapper.

Design
------
* Wraps ``sentence_transformers.SentenceTransformer`` in a thin, swappable
  interface — replace the backend by subclassing ``BaseEmbeddingModel``.
* Normalizes all vectors to unit length so cosine similarity = inner product,
  which lets us use the faster FAISS ``IndexFlatIP``.
* The model is loaded lazily on first use (avoids slow startup for imports).

Extension points
----------------
To switch to a different backend (OpenAI embeddings, Cohere, etc.) subclass
``BaseEmbeddingModel`` and pass the instance to any class that accepts one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from vector_rag import config
from vector_rag.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class BaseEmbeddingModel(ABC):
    """Interface all embedding backends must satisfy."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier for the model."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the output vectors."""

    @abstractmethod
    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """
        Encode *texts* into a float32 matrix of shape (len(texts), embedding_dim).
        Vectors must be L2-normalized (unit length).
        """


# ---------------------------------------------------------------------------
# Sentence Transformers implementation
# ---------------------------------------------------------------------------

class SentenceTransformerEmbedder(BaseEmbeddingModel):
    """
    Sentence-Transformers–based embedder.

    Parameters
    ----------
    model_name : str
        Any model accepted by ``sentence_transformers.SentenceTransformer``.
        Defaults to ``config.EMBEDDING_MODEL`` (BAAI/bge-small-en-v1.5).
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        self._model_name = model_name
        self._model = None  # lazy load

    def _load(self) -> None:
        if self._model is None:
            logger.info("Loading embedding model: %s", self._model_name)
            # Import here so the rest of the package doesn't require
            # sentence_transformers at import-time.
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
            config.EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self._model = SentenceTransformer(
                self._model_name,
                cache_folder=str(config.EMBEDDING_CACHE_DIR),
            )
            logger.info("Embedding model loaded (dim=%d).", self.embedding_dim)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        self._load()
        # get_embedding_dimension is the new name (sentence-transformers ≥ 3.x);
        # fall back to the legacy name for older installs.
        getter = getattr(
            self._model,
            "get_embedding_dimension",
            None,
        ) or getattr(self._model, "get_sentence_embedding_dimension")
        return getter()

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Return L2-normalized float32 embeddings, shape (N, dim)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        self._load()
        logger.info("Encoding %d text(s)…", len(texts))

        vectors: np.ndarray = self._model.encode(
            texts,
            normalize_embeddings=True,   # unit-length → cosine = dot product
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32)


# ---------------------------------------------------------------------------
# Module-level default instance (singleton-like, shared across the process)
# ---------------------------------------------------------------------------

_default_embedder: SentenceTransformerEmbedder | None = None


def get_default_embedder() -> SentenceTransformerEmbedder:
    """Return (and lazily create) a process-level default embedder."""
    global _default_embedder
    if _default_embedder is None:
        _default_embedder = SentenceTransformerEmbedder()
    return _default_embedder
