"""
vector_store.py — FAISS vector index wrapper.

Design
------
* Uses ``IndexFlatIP`` (exact inner-product / cosine search on unit vectors).
* Saves two files per version:
    faiss.index  — the raw FAISS index
    metadata.pkl — list[Chunk] aligned with FAISS row indices
* Keeps retrieval fully decoupled from embedding; the caller supplies the
  query vector so the store never imports SentenceTransformers.

Extension points
----------------
* Swap to ``IndexIVFFlat`` or ``IndexHNSWFlat`` for million-scale datasets.
* Add metadata filtering by iterating ``SearchResult`` objects after search.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vector_rag.chunking import Chunk
from vector_rag.utils import get_logger

logger = get_logger(__name__)

# Lazy FAISS import so the rest of the package can be imported without faiss.
try:
    import faiss  # type: ignore[import]
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False


def _require_faiss() -> None:
    if not _FAISS_AVAILABLE:
        raise ImportError(
            "faiss-cpu is not installed. Run: pip install faiss-cpu"
        )


# ---------------------------------------------------------------------------
# Domain type returned by search
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    """A single retrieved chunk with its similarity score."""

    chunk: Chunk
    score: float
    rank: int = 0


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------

class VectorStore:
    """
    Wraps a FAISS ``IndexFlatIP`` index with a parallel list of Chunks.

    The index and chunks are always aligned: FAISS row *i* corresponds to
    ``_chunks[i]``.
    """

    INDEX_FILENAME = "faiss.index"
    METADATA_FILENAME = "metadata.pkl"

    def __init__(self) -> None:
        self._index = None   # faiss.Index, set after build() or load()
        self._chunks: list[Chunk] = []

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        """
        Build the FAISS index from *embeddings* and store *chunks*.

        Parameters
        ----------
        embeddings : np.ndarray, shape (N, dim), dtype float32
            L2-normalized embeddings — one per chunk.
        chunks : list[Chunk]
            Chunks aligned with *embeddings* (same order, same length).
        """
        _require_faiss()

        if len(embeddings) != len(chunks):
            raise ValueError(
                f"embeddings ({len(embeddings)}) and chunks ({len(chunks)}) "
                "must have the same length."
            )

        dim = embeddings.shape[1]
        logger.info("Building FAISS IndexFlatIP (dim=%d, vectors=%d)…", dim, len(chunks))

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self._index = index
        self._chunks = list(chunks)
        logger.info("FAISS index built with %d vectors.", index.ntotal)

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Save the index and metadata to *directory*."""
        _require_faiss()

        if self._index is None:
            raise RuntimeError("Cannot save: no index built yet.")

        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(directory / self.INDEX_FILENAME))

        with open(directory / self.METADATA_FILENAME, "wb") as fh:
            pickle.dump(self._chunks, fh)

        logger.info("Saved FAISS index + metadata to %s", directory)

    def load(self, directory: Path) -> None:
        """Load a previously saved index and metadata from *directory*."""
        _require_faiss()

        index_path = directory / self.INDEX_FILENAME
        meta_path = directory / self.METADATA_FILENAME

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata not found: {meta_path}")

        logger.info("Loading FAISS index from %s…", directory)
        self._index = faiss.read_index(str(index_path))

        with open(meta_path, "rb") as fh:
            self._chunks = pickle.load(fh)

        logger.info("Loaded FAISS index (%d vectors).", self._index.ntotal)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> list[SearchResult]:
        """
        Find the *top_k* most similar chunks to *query_vector*.

        Parameters
        ----------
        query_vector : np.ndarray, shape (dim,) or (1, dim)
            L2-normalized query embedding.
        top_k : int
            Maximum number of results.
        threshold : float
            Minimum cosine similarity (inner product) to include.

        Returns
        -------
        list[SearchResult] sorted by descending similarity.
        """
        if self._index is None or self._index.ntotal == 0:
            return []

        q = np.atleast_2d(query_vector).astype(np.float32)
        k = min(top_k, self._index.ntotal)

        scores, indices = self._index.search(q, k)
        scores = scores[0].tolist()
        indices = indices[0].tolist()

        results: list[SearchResult] = []
        for rank, (idx, score) in enumerate(zip(indices, scores)):
            if idx < 0:  # FAISS returns -1 when fewer results exist
                continue
            if score < threshold:
                continue
            results.append(
                SearchResult(
                    chunk=self._chunks[idx],
                    score=float(score),
                    rank=rank,
                )
            )

        return results

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal if self._index is not None else 0

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def is_ready(self) -> bool:
        return self._index is not None and self._index.ntotal > 0
