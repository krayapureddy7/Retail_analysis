"""Integration tests for embeddings.py — real SentenceTransformer model.

Uses the model already cached at config.EMBEDDING_CACHE_DIR from prior runs;
only downloads on a cold cache (one-time cost).
"""

from __future__ import annotations

import numpy as np

from vector_rag.embeddings import SentenceTransformerEmbedder, get_default_embedder


def test_get_default_embedder_is_a_process_wide_singleton() -> None:
    first = get_default_embedder()
    second = get_default_embedder()
    assert first is second


def test_encode_returns_normalized_float32_vectors() -> None:
    embedder = get_default_embedder()
    vectors = embedder.encode(["hello world", "another sentence"])

    assert vectors.shape == (2, embedder.embedding_dim)
    assert vectors.dtype == np.float32
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_encode_empty_list_returns_empty_array() -> None:
    embedder = SentenceTransformerEmbedder()
    result = embedder.encode([])
    assert result.shape == (0, 0)


def test_embedding_dimension_matches_bge_small() -> None:
    embedder = get_default_embedder()
    assert embedder.embedding_dim == 384
