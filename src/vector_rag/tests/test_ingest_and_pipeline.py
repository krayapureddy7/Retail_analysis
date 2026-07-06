"""Integration tests for ingest.py — versioning fast-path + retrieval accuracy."""

from __future__ import annotations

from pathlib import Path

import pytest

from vector_rag.ingest import IngestPipeline
from vector_rag.retriever import SemanticRetriever


def test_ingest_first_run_builds_new_version(tmp_path: Path, tmp_kb_dir: Path) -> None:
    pipeline = IngestPipeline(knowledge_base_dir=tmp_kb_dir, vector_db_dir=tmp_path / "vector_db")

    result = pipeline.run()

    assert result.was_rebuilt is True
    assert result.store.total_vectors == len(result.chunks) > 0


def test_ingest_second_run_reuses_cached_version(tmp_path: Path, tmp_kb_dir: Path) -> None:
    vector_db_dir = tmp_path / "vector_db"

    first = IngestPipeline(knowledge_base_dir=tmp_kb_dir, vector_db_dir=vector_db_dir).run()
    second = IngestPipeline(knowledge_base_dir=tmp_kb_dir, vector_db_dir=vector_db_dir).run()

    assert first.version_hash == second.version_hash
    assert second.was_rebuilt is False


def test_ingest_empty_directory_raises(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_kb"
    empty_dir.mkdir()
    pipeline = IngestPipeline(knowledge_base_dir=empty_dir, vector_db_dir=tmp_path / "vector_db")

    with pytest.raises(ValueError):
        pipeline.run()


@pytest.fixture(scope="module")
def real_corpus_retriever() -> SemanticRetriever:
    """Ingest the real multi-source knowledge base once for accuracy checks."""
    result = IngestPipeline().run()
    return SemanticRetriever(result.store)


def _retrieved_text(retriever: SemanticRetriever, question: str, top_k: int = 3) -> str:
    return " ".join(h.text for h in retriever.retrieve(question, top_k=top_k))


def test_retrieval_accuracy_ml_metrics(real_corpus_retriever: SemanticRetriever) -> None:
    combined = _retrieved_text(
        real_corpus_retriever, "What was the best regression slope and RMSE?"
    )
    assert "best_slope: 0.9942" in combined
    assert "RMSE: 8.6" in combined


def test_retrieval_accuracy_regional_revenue(real_corpus_retriever: SemanticRetriever) -> None:
    combined = _retrieved_text(
        real_corpus_retriever, "How much revenue did the West region generate?"
    )
    assert "West region generated $" in combined


def test_retrieval_accuracy_total_revenue(real_corpus_retriever: SemanticRetriever) -> None:
    combined = _retrieved_text(real_corpus_retriever, "What was the total revenue?")
    assert "Total revenue across all stores and regions" in combined


def test_retrieval_accuracy_black_friday(real_corpus_retriever: SemanticRetriever) -> None:
    combined = _retrieved_text(
        real_corpus_retriever, "How should I plan inventory for Black Friday?", top_k=5
    ).lower()
    assert "holiday" in combined or "promotion" in combined
