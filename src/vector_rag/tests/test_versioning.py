"""Tests for versioning.py — corpus hashing and on-disk version lifecycle."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vector_rag.chunking import Chunk
from vector_rag.vector_store import VectorStore
from vector_rag.versioning import VersionManager, compute_corpus_hash


def _make_chunks(texts: list[str]) -> list[Chunk]:
    return [Chunk(text=t, chunk_id=f"c{i}", document_id=f"d{i}", source=f"s{i}") for i, t in enumerate(texts)]


def test_corpus_hash_is_deterministic() -> None:
    chunks = _make_chunks(["alpha", "beta", "gamma"])
    assert compute_corpus_hash(chunks) == compute_corpus_hash(chunks)


def test_corpus_hash_is_order_independent() -> None:
    forward = _make_chunks(["alpha", "beta", "gamma"])
    backward = _make_chunks(["gamma", "beta", "alpha"])
    assert compute_corpus_hash(forward) == compute_corpus_hash(backward)


def test_corpus_hash_changes_with_content() -> None:
    original = _make_chunks(["alpha", "beta"])
    changed = _make_chunks(["alpha", "beta-modified"])
    assert compute_corpus_hash(original) != compute_corpus_hash(changed)


def test_version_save_exists_load_roundtrip(tmp_path: Path) -> None:
    manager = VersionManager(tmp_path / "vector_db")
    chunks = _make_chunks(["alpha", "beta"])
    embeddings = np.random.rand(2, 4).astype(np.float32)

    store = VectorStore()
    store.build(embeddings, chunks)

    version_hash = compute_corpus_hash(chunks)
    assert manager.version_exists(version_hash) is False

    manager.save_version(
        version_hash,
        store,
        chunks,
        embedding_model="test-model",
        chunk_size=500,
        chunk_overlap=100,
        document_count=2,
    )

    assert manager.version_exists(version_hash) is True

    loaded_store, loaded_chunks = manager.load_version(version_hash)
    assert loaded_store.total_vectors == 2
    assert [c.text for c in loaded_chunks] == ["alpha", "beta"]

    manifest = manager.get_manifest(version_hash)
    assert manifest["embedding_model"] == "test-model"
    assert manifest["chunks"] == 2


def test_latest_json_roundtrip(tmp_path: Path) -> None:
    manager = VersionManager(tmp_path / "vector_db")
    assert manager.get_latest_version() is None

    manager.set_latest_version("abc12345")
    assert manager.get_latest_version() == "abc12345"
