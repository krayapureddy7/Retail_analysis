"""Tests for vector_store.py — FAISS build/save/load/search using synthetic vectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vector_rag.chunking import Chunk
from vector_rag.vector_store import VectorStore


def _unit_vector(dim: int, hot_index: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[hot_index] = 1.0
    return v


def test_build_and_search_returns_best_match_first() -> None:
    chunks = [Chunk(text=f"chunk-{i}", chunk_id=f"c{i}") for i in range(3)]
    embeddings = np.stack([_unit_vector(3, i) for i in range(3)])

    store = VectorStore()
    store.build(embeddings, chunks)

    results = store.search(_unit_vector(3, 1), top_k=3)

    assert store.total_vectors == 3
    assert results[0].chunk.text == "chunk-1"
    assert results[0].score == pytest.approx(1.0)
    assert results[0].rank == 0


def test_search_respects_similarity_threshold() -> None:
    chunks = [Chunk(text="a", chunk_id="a"), Chunk(text="b", chunk_id="b")]
    embeddings = np.stack([_unit_vector(2, 0), _unit_vector(2, 1)])

    store = VectorStore()
    store.build(embeddings, chunks)

    # Orthogonal query to "b" should score ~0 against "a" — excluded by threshold.
    results = store.search(_unit_vector(2, 1), top_k=2, threshold=0.5)

    assert len(results) == 1
    assert results[0].chunk.text == "b"


def test_build_rejects_mismatched_lengths() -> None:
    chunks = [Chunk(text="a", chunk_id="a")]
    embeddings = np.zeros((2, 4), dtype=np.float32)

    with pytest.raises(ValueError):
        VectorStore().build(embeddings, chunks)


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    chunks = [Chunk(text="chunk-0", chunk_id="c0"), Chunk(text="chunk-1", chunk_id="c1")]
    embeddings = np.stack([_unit_vector(4, 0), _unit_vector(4, 1)])

    store = VectorStore()
    store.build(embeddings, chunks)
    store.save(tmp_path)

    loaded = VectorStore()
    loaded.load(tmp_path)

    assert loaded.total_vectors == 2
    assert [c.text for c in loaded.chunks] == ["chunk-0", "chunk-1"]


def test_load_missing_index_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VectorStore().load(tmp_path)


def test_search_on_empty_store_returns_empty_list() -> None:
    assert VectorStore().search(_unit_vector(4, 0)) == []
