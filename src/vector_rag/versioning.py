"""
versioning.py — SHA-256-based dataset versioning for the FAISS vector store.

Version lifecycle
-----------------
1. Caller computes a hash from the cleaned + chunked text corpus.
2. ``version_exists`` checks whether that hash has a saved index already.
3. If not, the caller builds embeddings + FAISS, then calls ``save_version``.
4. ``set_latest_version`` writes ``latest.json`` so the next startup auto-loads.
5. ``load_version`` restores a ``VectorStore`` and its chunks from disk.

Directory layout
----------------
vector_db/
  latest.json                 ← {"current_version": "9ab32f7e"}
  versions/
    9ab32f7e/
      faiss.index
      metadata.pkl
      manifest.json           ← human-readable build record
    f91ac421/
      ...
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from vector_rag import config
from vector_rag.chunking import Chunk
from vector_rag.utils import ensure_dir, get_logger
from vector_rag.vector_store import VectorStore

logger = get_logger(__name__)

MANIFEST_FILENAME = "manifest.json"


# ---------------------------------------------------------------------------
# Hash computation
# ---------------------------------------------------------------------------

def compute_corpus_hash(chunks: list[Chunk]) -> str:
    """
    Return the first 8 hex characters of the SHA-256 of all chunk texts.

    The hash is computed over the concatenated, sorted chunk texts so that
    identical content always produces the same hash regardless of insertion
    order (although the chunker is deterministic, sorting adds extra safety).
    """
    hasher = hashlib.sha256()
    for text in sorted(chunk.text for chunk in chunks):
        hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()[:8]


# ---------------------------------------------------------------------------
# VersionManager
# ---------------------------------------------------------------------------

class VersionManager:
    """
    Manages the on-disk lifecycle of versioned FAISS indexes.

    Parameters
    ----------
    vector_db_dir : Path
        Root directory for ``versions/`` and ``latest.json``.
        Defaults to ``config.VECTOR_DB_DIR``.
    """

    def __init__(self, vector_db_dir: Path = config.VECTOR_DB_DIR) -> None:
        self._root = vector_db_dir
        self._versions_dir = vector_db_dir / "versions"
        self._latest_json = vector_db_dir / "latest.json"

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def version_exists(self, version_hash: str) -> bool:
        """Return True if a complete index for *version_hash* exists."""
        version_dir = self._versions_dir / version_hash
        return (
            version_dir.exists()
            and (version_dir / VectorStore.INDEX_FILENAME).exists()
            and (version_dir / VectorStore.METADATA_FILENAME).exists()
        )

    def get_latest_version(self) -> str | None:
        """Return the current version hash from ``latest.json``, or None."""
        if not self._latest_json.exists():
            return None
        try:
            data = json.loads(self._latest_json.read_text(encoding="utf-8"))
            return data.get("current_version")
        except Exception as exc:
            logger.warning("Could not read latest.json: %s", exc)
            return None

    def list_versions(self) -> list[str]:
        """Return all version hashes found under ``versions/``."""
        if not self._versions_dir.exists():
            return []
        return [d.name for d in sorted(self._versions_dir.iterdir()) if d.is_dir()]

    def get_manifest(self, version_hash: str) -> dict:
        """Return the manifest dict for *version_hash*, or empty dict."""
        path = self._versions_dir / version_hash / MANIFEST_FILENAME
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------

    def save_version(
        self,
        version_hash: str,
        store: VectorStore,
        chunks: list[Chunk],
        *,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        document_count: int,
    ) -> Path:
        """
        Persist *store* and write a ``manifest.json`` for *version_hash*.

        Returns the directory where files were saved.
        """
        version_dir = ensure_dir(self._versions_dir / version_hash)

        # Save FAISS index + metadata.pkl
        store.save(version_dir)

        # Write human-readable manifest
        manifest = {
            "dataset_hash": version_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "embedding_model": embedding_model,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "documents": document_count,
            "chunks": len(chunks),
        }
        (version_dir / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        logger.info(
            "Saved version %s (%d chunks, %d docs).",
            version_hash, len(chunks), document_count,
        )
        return version_dir

    def set_latest_version(self, version_hash: str) -> None:
        """Write *version_hash* as the current version in ``latest.json``."""
        ensure_dir(self._root)
        self._latest_json.write_text(
            json.dumps({"current_version": version_hash}, indent=2),
            encoding="utf-8",
        )
        logger.info("Updated latest.json → %s", version_hash)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_version(self, version_hash: str) -> tuple[VectorStore, list[Chunk]]:
        """
        Load and return a (VectorStore, chunks) tuple for *version_hash*.

        Raises FileNotFoundError if the version does not exist.
        """
        if not self.version_exists(version_hash):
            raise FileNotFoundError(
                f"Vector store version not found: {version_hash}"
            )
        version_dir = self._versions_dir / version_hash
        store = VectorStore()
        store.load(version_dir)
        return store, store.chunks

    def load_latest(self) -> tuple[VectorStore, list[Chunk], str] | None:
        """
        Load the latest version.

        Returns ``(VectorStore, chunks, version_hash)`` or ``None`` if no
        version has been saved yet.
        """
        latest = self.get_latest_version()
        if latest is None:
            return None
        store, chunks = self.load_version(latest)
        return store, chunks, latest
