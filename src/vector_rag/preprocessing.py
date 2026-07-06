"""
preprocessing.py — Text normalization for RAG documents.

Rules applied (in order)
------------------------
1. Normalize line endings (CRLF → LF, then CR → LF).
2. Collapse runs of blank lines (≥ 2 consecutive LFs → 2 LFs).
3. Collapse runs of horizontal whitespace inside each line (tabs, multiple spaces → single space).
4. Strip leading/trailing whitespace from each line.
5. Strip leading/trailing whitespace from the entire document.

Design goal: deterministic, information-preserving transformation so that
  clean(clean(text)) == clean(text)   (idempotent)
and the same raw input always produces the same hash.
"""

from __future__ import annotations

import re

from vector_rag.document_loader import Document
from vector_rag.utils import get_logger

logger = get_logger(__name__)

# Pre-compiled patterns (module-level for performance)
_CRLF = re.compile(r"\r\n")
_CR   = re.compile(r"\r")
_MULTI_BLANK = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[ \t]+")


def _normalize_text(text: str) -> str:
    """Apply all normalization rules to a raw string."""
    text = _CRLF.sub("\n", text)
    text = _CR.sub("\n", text)

    # Per-line: collapse internal whitespace and strip edges
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse runs of 3+ blank lines down to 2
    text = _MULTI_BLANK.sub("\n\n", text)

    return text.strip()


def clean_document(doc: Document) -> Document:
    """Return a *new* Document with its text normalized.

    The original Document is never mutated (immutability-friendly).
    """
    cleaned_text = _normalize_text(doc.text)
    return Document(text=cleaned_text, metadata=dict(doc.metadata))


def clean_documents(docs: list[Document]) -> list[Document]:
    """Clean a list of documents, dropping any that become empty after cleaning."""
    cleaned: list[Document] = []
    for doc in docs:
        result = clean_document(doc)
        if result.text:
            cleaned.append(result)
        else:
            logger.debug("Dropped empty document from %s", doc.metadata.get("source", "?"))
    logger.info("Cleaned %d → %d document(s)", len(docs), len(cleaned))
    return cleaned
