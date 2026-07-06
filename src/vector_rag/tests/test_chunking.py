"""Tests for chunking.py — sliding-window Document -> Chunk splitting."""

from __future__ import annotations

import pytest

from vector_rag.chunking import DocumentChunker
from vector_rag.document_loader import Document


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=100)


def test_empty_document_produces_no_chunks() -> None:
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
    assert chunker.chunk_document(Document(text="")) == []


def test_short_document_produces_single_chunk() -> None:
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
    doc = Document(text="short text", metadata={"source": "a.txt"})

    chunks = chunker.chunk_document(doc, doc_index=0)

    assert len(chunks) == 1
    assert chunks[0].text == "short text"
    assert chunks[0].chunk_id == "doc0_chunk0"
    assert chunks[0].source == "a.txt"


def test_long_document_produces_overlapping_chunks() -> None:
    chunk_size, overlap = 20, 5
    step = chunk_size - overlap
    text = "".join(str(i % 10) for i in range(60))  # 60 deterministic characters
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=overlap)

    chunks = chunker.chunk_document(Document(text=text), doc_index=0)

    # Consecutive chunks must share `overlap` characters of context.
    assert len(chunks) > 1
    for i in range(len(chunks) - 1):
        this_chunk_start = i * step
        next_chunk_start = (i + 1) * step
        expected_shared = text[next_chunk_start : this_chunk_start + chunk_size]
        assert chunks[i].text.endswith(expected_shared) or expected_shared in chunks[i].text


def test_chunk_documents_aggregates_and_indexes_across_docs() -> None:
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
    docs = [
        Document(text="first document", metadata={"source": "a.txt"}),
        Document(text="second document", metadata={"source": "b.txt"}),
    ]

    chunks = chunker.chunk_documents(docs)

    assert len(chunks) == 2
    assert chunks[0].metadata["doc_index"] == 0
    assert chunks[1].metadata["doc_index"] == 1
    assert chunks[0].metadata["source"] == "a.txt"
    assert chunks[1].metadata["source"] == "b.txt"
