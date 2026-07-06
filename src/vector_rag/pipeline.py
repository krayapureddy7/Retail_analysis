"""
pipeline.py — Top-level VectorRAGPipeline: retrieve → prompt → generate.

This is the primary public API for the vector_rag package.  Callers
instantiate one pipeline (which auto-loads/builds the FAISS index) and then
call ``ask()`` for every user question.

Typical usage
-------------
    pipeline = VectorRAGPipeline()
    result   = pipeline.ask("Which categories have the highest stockout risk?",
                             api_key="gsk_…")
    print(result.answer)
    for chunk in result.chunks:
        print(chunk.score, chunk.text[:80])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from vector_rag import config
from vector_rag.embeddings import BaseEmbeddingModel, get_default_embedder
from vector_rag.generator import GroqGenerator
from vector_rag.ingest import IngestPipeline, IngestResult
from vector_rag.prompt_builder import PromptBuilder
from vector_rag.retriever import RetrievedChunk, SemanticRetriever
from vector_rag.utils import get_logger
from vector_rag.versioning import VersionManager

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Full output of a single pipeline.ask() call."""

    answer: str
    chunks: list[RetrievedChunk]
    scores: list[float]
    version: str
    was_rebuilt: bool = False

    @property
    def top_sources(self) -> list[str]:
        """Unique source filenames of retrieved chunks, in rank order."""
        seen: set[str] = set()
        sources: list[str] = []
        for chunk in self.chunks:
            try:
                from pathlib import Path as _Path
                name = _Path(chunk.source).name
            except Exception:
                name = chunk.source
            if name not in seen:
                seen.add(name)
                sources.append(name)
        return sources


# ---------------------------------------------------------------------------
# VectorRAGPipeline
# ---------------------------------------------------------------------------

class VectorRAGPipeline:
    """
    End-to-end semantic RAG pipeline.

    On construction the pipeline will:
    1. Run ``IngestPipeline.run()`` — if the dataset hash already exists on
       disk, this is near-instant (just loading the FAISS index from a file).
       If the knowledge base changed, it rebuilds embeddings automatically.
    2. Construct a ``SemanticRetriever`` backed by the loaded/built index.
    3. Hold a ``PromptBuilder`` and ``GroqGenerator`` ready for queries.

    Parameters
    ----------
    knowledge_base_dir : Path | list[Path] | None
        Knowledge-base document directory or directories
        (default: ``config.KNOWLEDGE_BASE_DIRS``).
    vector_db_dir : Path | None
        Versioned FAISS store root (default: ``config.VECTOR_DB_DIR``).
    embedding_model : BaseEmbeddingModel | None
        Embedding backend (default: ``SentenceTransformerEmbedder``).
    top_k : int
        Default retrieval count.
    threshold : float
        Default minimum similarity threshold.
    groq_model : str
        Groq model identifier.
    max_tokens : int
        Maximum generation tokens.
    temperature : float
        Sampling temperature.
    """

    def __init__(
        self,
        knowledge_base_dir: Path | list[Path] | None = None,
        vector_db_dir: Path | None = None,
        embedding_model: BaseEmbeddingModel | None = None,
        top_k: int = config.TOP_K,
        threshold: float = config.SIMILARITY_THRESHOLD,
        groq_model: str = config.GROQ_MODEL,
        max_tokens: int = config.GROQ_MAX_TOKENS,
        temperature: float = config.GROQ_TEMPERATURE,
    ) -> None:
        self._kb_dir = knowledge_base_dir  # None → IngestPipeline uses config.KNOWLEDGE_BASE_DIRS
        self._vdb_dir = vector_db_dir or config.VECTOR_DB_DIR
        self._embedder = embedding_model or get_default_embedder()
        self._top_k = top_k
        self._threshold = threshold

        # ---- Ingest / load index ------------------------------------------
        logger.info("Initializing VectorRAGPipeline…")
        ingest_pipeline = IngestPipeline(
            knowledge_base_dir=self._kb_dir,
            vector_db_dir=self._vdb_dir,
            embedding_model=self._embedder,
        )
        ingest_result: IngestResult = ingest_pipeline.run()

        self._version_hash = ingest_result.version_hash
        self._was_rebuilt = ingest_result.was_rebuilt
        self._ingest = ingest_pipeline  # keep for rebuild()

        # ---- Wire up components -------------------------------------------
        self._retriever = SemanticRetriever(
            store=ingest_result.store,
            embedder=self._embedder,
            top_k=top_k,
            threshold=threshold,
        )
        self._prompt_builder = PromptBuilder()
        self._generator = GroqGenerator(
            model=groq_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        logger.info(
            "Pipeline ready — version=%s, rebuilt=%s.",
            self._version_hash,
            self._was_rebuilt,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(
        self,
        question: str,
        api_key: str = config.GROQ_API_KEY,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> PipelineResult:
        """
        Answer *question* using semantic retrieval + Groq generation.

        Parameters
        ----------
        question : str
            Natural language question from the user.
        api_key : str
            Groq API key.
        chat_history : list[dict] | None
            Prior conversation messages for multi-turn context.
        top_k : int | None
            Override retrieval count for this call.
        threshold : float | None
            Override similarity threshold for this call.
        model : str | None
            Override Groq model for this call.
        max_tokens : int | None
            Override max generation tokens for this call.

        Returns
        -------
        PipelineResult
            Contains answer, retrieved chunks, scores, and version metadata.
        """
        logger.info("Pipeline.ask: '%s'", question[:80])

        # Step 1 — Retrieve
        chunks = self._retriever.retrieve(question, top_k=top_k, threshold=threshold)
        scores = [c.score for c in chunks]

        # Step 2 — Build prompt
        system_prompt, user_prompt = self._prompt_builder.build(
            question=question,
            chunks=chunks,
            chat_history=chat_history,
        )

        # Step 3 — Generate
        answer = self._generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
        )

        return PipelineResult(
            answer=answer,
            chunks=chunks,
            scores=scores,
            version=self._version_hash,
            was_rebuilt=self._was_rebuilt,
        )

    def rebuild(self) -> str:
        """
        Force a full rebuild of the FAISS index, even if the hash matches.

        Returns the new version hash.
        """
        logger.info("Force-rebuilding FAISS index…")
        result = self._ingest.run()
        self._version_hash = result.version_hash
        self._was_rebuilt = result.was_rebuilt
        # Re-wire retriever to the fresh store
        self._retriever = SemanticRetriever(
            store=result.store,
            embedder=self._embedder,
            top_k=self._top_k,
            threshold=self._threshold,
        )
        return self._version_hash

    def test_groq_connection(self, api_key: str) -> tuple[bool, str]:
        """Ping the Groq API to verify credentials."""
        return self._generator.test_connection(api_key)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def version(self) -> str:
        return self._version_hash

    @property
    def was_rebuilt(self) -> bool:
        return self._was_rebuilt

    @property
    def version_manager(self) -> VersionManager:
        return self._ingest.version_manager
