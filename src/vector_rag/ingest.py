"""
ingest.py — Orchestrates the full document ingestion pipeline.

Flow
----
Load → Clean → Chunk → Hash
    ↓ version exists?
    YES  → Load FAISS from disk
    NO   → Embed → Build FAISS → Save version → Update latest.json

This is the only module that coordinates all other pipeline stages.
It is the single entry point callers should use to obtain a ready VectorStore.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vector_rag import config
from vector_rag.business_summary import generate_business_summaries
from vector_rag.chunking import Chunk, DocumentChunker
from vector_rag.document_loader import DocumentLoader
from vector_rag.embeddings import BaseEmbeddingModel, get_default_embedder
from vector_rag.preprocessing import clean_documents
from vector_rag.utils import get_logger
from vector_rag.vector_store import VectorStore
from vector_rag.versioning import VersionManager, compute_corpus_hash

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class IngestResult:
    """Output of a successful ingest run."""

    store: VectorStore
    chunks: list[Chunk]
    version_hash: str
    was_rebuilt: bool   # True = new build; False = loaded from cache


# ---------------------------------------------------------------------------
# IngestPipeline
# ---------------------------------------------------------------------------

class IngestPipeline:
    """
    Coordinates document loading, cleaning, chunking, embedding, and
    FAISS index construction with automatic version detection.

    Parameters
    ----------
    knowledge_base_dir : Path | list[Path] | None
        Directory (or directories) containing the knowledge-base documents.
        Defaults to ``config.KNOWLEDGE_BASE_DIRS``.
    vector_db_dir : Path
        Root directory for versioned FAISS indexes.
    embedding_model : BaseEmbeddingModel | None
        Embedding backend; defaults to ``SentenceTransformerEmbedder``.
    chunk_size : int
        Character chunk size.
    chunk_overlap : int
        Character overlap between consecutive chunks.
    """

    def __init__(
        self,
        knowledge_base_dir: Path | list[Path] | None = None,
        vector_db_dir: Path = config.VECTOR_DB_DIR,
        embedding_model: BaseEmbeddingModel | None = None,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ) -> None:
        if knowledge_base_dir is None:
            self._kb_dirs = list(config.KNOWLEDGE_BASE_DIRS)
        elif isinstance(knowledge_base_dir, Path):
            self._kb_dirs = [knowledge_base_dir]
        else:
            self._kb_dirs = list(knowledge_base_dir)
        self._embedder = embedding_model or get_default_embedder()
        self._chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._version_manager = VersionManager(vector_db_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> IngestResult:
        """
        Execute the full ingest pipeline.

        * If the dataset hash already has a saved index → load it.
        * Otherwise → build, save, and update latest.json.

        Returns :class:`IngestResult`.
        """
        # ---- Step 0: Refresh generated business summaries -------------------
        # Only when the generated-summaries dir is among the sources (i.e. the
        # default multi-source setup, not a caller-supplied custom directory).
        if config.BUSINESS_SUMMARY_DIR in self._kb_dirs:
            try:
                generate_business_summaries()
            except Exception as exc:
                logger.warning("Business summary generation failed: %s", exc)

        # ---- Step 1: Load --------------------------------------------------
        documents = []
        for kb_dir in self._kb_dirs:
            logger.info("Loading documents from %s…", kb_dir)
            documents.extend(DocumentLoader(kb_dir).load_all())

        if not documents:
            raise ValueError(
                f"No documents found in knowledge base source(s): "
                f"{', '.join(str(d) for d in self._kb_dirs)}\n"
                "Add .txt, .md, .csv, or .json files to those directories."
            )

        # ---- Step 2: Clean -------------------------------------------------
        logger.info("Cleaning %d document(s)…", len(documents))
        cleaned = clean_documents(documents)

        # ---- Step 3: Chunk -------------------------------------------------
        logger.info("Chunking documents…")
        chunks = self._chunker.chunk_documents(cleaned)

        # ---- Step 4: Hash --------------------------------------------------
        version_hash = compute_corpus_hash(chunks)
        logger.info("Dataset hash: %s", version_hash)

        # ---- Step 5: Cache hit? --------------------------------------------
        if self._version_manager.version_exists(version_hash):
            logger.info("Version %s already exists — loading from disk.", version_hash)
            store, loaded_chunks = self._version_manager.load_version(version_hash)
            # Ensure latest.json points to this version
            if self._version_manager.get_latest_version() != version_hash:
                self._version_manager.set_latest_version(version_hash)
            return IngestResult(
                store=store,
                chunks=loaded_chunks,
                version_hash=version_hash,
                was_rebuilt=False,
            )

        # ---- Step 6: Embed -------------------------------------------------
        logger.info("Creating embeddings for %d chunk(s)…", len(chunks))
        texts = [chunk.text for chunk in chunks]
        embeddings = self._embedder.encode(texts, show_progress=True)

        # ---- Step 7: Build FAISS -------------------------------------------
        logger.info("Building FAISS index…")
        store = VectorStore()
        store.build(embeddings, chunks)

        # ---- Step 8: Save version ------------------------------------------
        logger.info("Saving new version %s…", version_hash)
        self._version_manager.save_version(
            version_hash,
            store,
            chunks,
            embedding_model=self._embedder.model_name,
            chunk_size=self._chunker.chunk_size,
            chunk_overlap=self._chunker.chunk_overlap,
            document_count=len(cleaned),
        )
        self._version_manager.set_latest_version(version_hash)

        return IngestResult(
            store=store,
            chunks=chunks,
            version_hash=version_hash,
            was_rebuilt=True,
        )

    # ------------------------------------------------------------------
    # Convenience: load latest without re-ingesting
    # ------------------------------------------------------------------

    def load_latest(self) -> IngestResult | None:
        """
        Load the latest saved version without re-running ingest.

        Returns ``None`` if no version has ever been built.
        """
        result = self._version_manager.load_latest()
        if result is None:
            return None
        store, chunks, version_hash = result
        return IngestResult(
            store=store,
            chunks=chunks,
            version_hash=version_hash,
            was_rebuilt=False,
        )

    @property
    def version_manager(self) -> VersionManager:
        return self._version_manager
