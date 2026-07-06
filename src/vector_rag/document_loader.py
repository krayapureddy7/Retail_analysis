"""
document_loader.py — Load raw documents from the knowledge base.

Supported formats
-----------------
* .txt   — plain text (one document per file)
* .md    — Markdown (one document per file)
* .csv   — each row becomes a Document; text = all column values joined
* .json  — list[str] or list[dict]; each item becomes a Document

Extension points
----------------
Subclass ``BaseLoader`` and register it in ``DocumentLoader._LOADERS``
to add PDF, DOCX, HTML, or any other format without touching existing code.
"""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from vector_rag import config
from vector_rag.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain type
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A single loadable document with its text and provenance metadata."""

    text: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "source" not in self.metadata:
            self.metadata["source"] = "unknown"
        if "document_type" not in self.metadata:
            self.metadata["document_type"] = "unknown"


# ---------------------------------------------------------------------------
# Base loader interface
# ---------------------------------------------------------------------------

class BaseLoader(ABC):
    """Abstract base for all format-specific loaders."""

    @abstractmethod
    def load(self, path: Path) -> list[Document]:
        """Load *path* and return one or more Documents."""


# ---------------------------------------------------------------------------
# Concrete loaders
# ---------------------------------------------------------------------------

class TxtLoader(BaseLoader):
    def load(self, path: Path) -> list[Document]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []
        return [
            Document(
                text=text,
                metadata={"source": str(path), "document_type": "txt"},
            )
        ]


class MarkdownLoader(BaseLoader):
    def load(self, path: Path) -> list[Document]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []
        return [
            Document(
                text=text,
                metadata={"source": str(path), "document_type": "markdown"},
            )
        ]


class CsvLoader(BaseLoader):
    """
    Loads a CSV into one or more Documents, branching on shape:

    * Transposed key-value file (``DataFrame.T.to_csv()`` output: header
      ``,0``) — merged into a single Document of ``metric: value`` pairs.
    * Bulk numeric file (more rows than ``config.CSV_ROW_SUMMARY_THRESHOLD``,
      every value numeric) — collapsed into one summarized Document instead
      of one near-duplicate Document per row.
    * Otherwise — one Document per row (existing behavior).
    """

    def load(self, path: Path) -> list[Document]:
        with path.open(newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            rows = list(reader)

        if not rows:
            return []

        if len(fieldnames) == 2 and fieldnames[0] == "":
            return self._load_transposed(path, fieldnames, rows)

        if len(rows) > config.CSV_ROW_SUMMARY_THRESHOLD and self._all_numeric(fieldnames, rows):
            return self._load_numeric_summary(path, fieldnames, rows)

        return self._load_per_row(path, rows)

    @staticmethod
    def _load_per_row(path: Path, rows: list[dict]) -> list[Document]:
        documents: list[Document] = []
        for i, row in enumerate(rows):
            # Join as key-value pairs for rich context: e.g. "model: Linear Regression | RMSE: 2.5"
            text = " | ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip())
            if not text.strip():
                continue
            documents.append(
                Document(
                    text=text,
                    metadata={
                        "source": str(path),
                        "document_type": "csv",
                        "row": i,
                    },
                )
            )
        return documents

    @staticmethod
    def _load_transposed(path: Path, fieldnames: list[str], rows: list[dict]) -> list[Document]:
        key_col, val_col = fieldnames
        pairs = [
            f"{row[key_col]}: {row[val_col]}"
            for row in rows
            if row.get(key_col) and row.get(val_col) is not None and str(row[val_col]).strip()
        ]
        if not pairs:
            return []
        return [
            Document(
                text=" | ".join(pairs),
                metadata={"source": str(path), "document_type": "csv", "row": "all"},
            )
        ]

    @staticmethod
    def _all_numeric(fieldnames: list[str], rows: list[dict]) -> bool:
        for row in rows:
            for col in fieldnames:
                try:
                    float(row[col])
                except (TypeError, ValueError):
                    return False
        return True

    @staticmethod
    def _load_numeric_summary(path: Path, fieldnames: list[str], rows: list[dict]) -> list[Document]:
        columns = {col: [float(row[col]) for row in rows] for col in fieldnames}
        stats_parts = [
            f"{col} (min={min(vals):.4g}, max={max(vals):.4g}, mean={sum(vals) / len(vals):.4g})"
            for col, vals in columns.items()
        ]

        # Assume the last column is the metric to minimize (e.g. RMSE/error).
        target_col = fieldnames[-1]
        best_row = min(rows, key=lambda r: float(r[target_col]))
        best_desc = " | ".join(f"{col}: {best_row[col]}" for col in fieldnames)

        text = (
            f"Summary of {len(rows)} trials from {path.name}: "
            + ", ".join(stats_parts)
            + f". Best trial (lowest {target_col}): {best_desc}."
        )
        return [
            Document(
                text=text,
                metadata={
                    "source": str(path),
                    "document_type": "csv_summary",
                    "row_count": len(rows),
                },
            )
        ]


class JsonLoader(BaseLoader):
    """
    Accepts:
    * list[str]  — each string is a Document
    * list[dict] — each dict's key-value pairs are joined into a Document
    * dict       — entire object is stringified as one Document
    """

    def load(self, path: Path) -> list[Document]:
        raw = path.read_text(encoding="utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("JSON parse error in %s: %s", path, exc)
            return []

        documents: list[Document] = []
        items: list = data if isinstance(data, list) else [data]

        for i, item in enumerate(items):
            if isinstance(item, str):
                text = item.strip()
            elif isinstance(item, dict):
                text = " | ".join(f"{k}: {v}" for k, v in item.items() if v is not None and str(v).strip())
            else:
                text = str(item)

            if not text.strip():
                continue
            documents.append(
                Document(
                    text=text,
                    metadata={
                        "source": str(path),
                        "document_type": "json",
                        "item_index": i,
                    },
                )
            )
        return documents


# ---------------------------------------------------------------------------
# Registry-based DocumentLoader
# ---------------------------------------------------------------------------

class DocumentLoader:
    """
    Load all supported documents from a directory.

    To add a new format: register a ``BaseLoader`` subclass in ``_LOADERS``.
    """

    _LOADERS: dict[str, BaseLoader] = {
        ".txt": TxtLoader(),
        ".md":  MarkdownLoader(),
        ".csv": CsvLoader(),
        ".json": JsonLoader(),
    }

    def __init__(self, directory: Path) -> None:
        self._dir = directory

    def load_all(self) -> list[Document]:
        """Walk the knowledge base directory and load every supported file."""
        if not self._dir.exists():
            logger.warning("Knowledge base directory not found: %s", self._dir)
            return []

        documents: list[Document] = []
        for path in sorted(self._dir.rglob("*")):
            if not path.is_file():
                continue
            # Skip massive prediction data files
            if "predictions" in path.name.lower():
                logger.info("Skipping large prediction file: %s", path.name)
                continue
            loader = self._LOADERS.get(path.suffix.lower())
            if loader is None:
                continue
            logger.info("Loading %s (%s)", path.name, path.suffix)
            try:
                loaded = loader.load(path)
                documents.extend(loaded)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", path, exc)

        logger.info("Loaded %d document(s) from %s", len(documents), self._dir)
        return documents

    @classmethod
    def register_loader(cls, extension: str, loader: BaseLoader) -> None:
        """Register a custom loader for a file extension (e.g. '.pdf')."""
        cls._LOADERS[extension.lower()] = loader
