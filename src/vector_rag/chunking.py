"""
chunking.py — Split Documents into overlapping text chunks.

Strategy
--------
Character-level sliding window with configurable *chunk_size* and *overlap*.
The window advances by (chunk_size - overlap) characters on each step so that
adjacent chunks share *overlap* characters of context — reducing the chance of
cutting a sentence mid-thought at a chunk boundary.

Each Chunk carries full provenance metadata so every retrieved piece of text
can be traced back to its source document.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vector_rag import config
from vector_rag.document_loader import Document
from vector_rag.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain type
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A slice of a Document with provenance metadata."""

    text: str
    metadata: dict = field(default_factory=dict)
    # Convenience accessors (populated by the chunker)
    chunk_id: str = ""
    document_id: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        # Mirror scalar fields into the metadata dict so retrieval results
        # carry all provenance in one place.
        self.metadata.setdefault("chunk_id", self.chunk_id)
        self.metadata.setdefault("document_id", self.document_id)
        self.metadata.setdefault("source", self.source)


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class DocumentChunker:
    """
    Split documents into overlapping fixed-size character chunks.

    Parameters
    ----------
    chunk_size : int
        Target size of each chunk in characters (default from config).
    chunk_overlap : int
        Number of characters shared between consecutive chunks (default from config).
    """

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be smaller than "
                f"chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._step = chunk_size - chunk_overlap

    def chunk_document(self, doc: Document, doc_index: int = 0) -> list[Chunk]:
        """Split a single Document into Chunks."""
        text = doc.text
        if not text:
            return []

        chunks: list[Chunk] = []
        start = 0
        chunk_seq = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunk_id = f"doc{doc_index}_chunk{chunk_seq}"
                document_id = doc.metadata.get("source", f"doc{doc_index}")
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        chunk_id=chunk_id,
                        document_id=document_id,
                        source=doc.metadata.get("source", "unknown"),
                        metadata={
                            **doc.metadata,
                            "chunk_id": chunk_id,
                            "document_id": document_id,
                            "chunk_index": chunk_seq,
                            "doc_index": doc_index,
                        },
                    )
                )
                chunk_seq += 1

            if end == len(text):
                break
            start += self._step

        return chunks

    def chunk_documents(self, docs: list[Document]) -> list[Chunk]:
        """Chunk a list of Documents and return all chunks."""
        all_chunks: list[Chunk] = []
        for i, doc in enumerate(docs):
            doc_chunks = self.chunk_document(doc, doc_index=i)
            all_chunks.extend(doc_chunks)

        logger.info(
            "Chunked %d document(s) → %d chunk(s) "
            "(size=%d, overlap=%d)",
            len(docs),
            len(all_chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return all_chunks


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def chunk_documents(
    docs: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Chunk]:
    """Convenience wrapper around :class:`DocumentChunker`."""
    return DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap).chunk_documents(docs)
