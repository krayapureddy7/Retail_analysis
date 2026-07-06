"""
config.py — Central configuration for the vector_rag package.

All tunable values live here so nothing is hard-coded elsewhere.
Override individual values at startup by modifying this module or
by injecting environment variables before importing.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project root (two levels up from this file: src/vector_rag/ → src/ → root)
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]

# Load Retail_analysis/.env (if present) regardless of the process's current
# working directory, so GROQ_API_KEY etc. can be set once and picked up by
# the app, scripts, and tests alike.
load_dotenv(_ROOT / ".env")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Cleaned retail dataset used to generate business-summary documents.
CLEANED_DATA_CSV: Path = _ROOT / "data" / "cleaned" / "retail_store_cleaned.csv"
# Auto-generated aggregate summaries (revenue, regions, months, top products).
BUSINESS_SUMMARY_DIR: Path = _ROOT / "outputs" / "business_summaries"
# All directories ingested into the semantic knowledge base.
KNOWLEDGE_BASE_DIRS: list[Path] = [
    _ROOT / "outputs" / "ml_results",
    _ROOT / "knowledge_base",
    BUSINESS_SUMMARY_DIR,
]
# Backward-compatible alias (first/primary source).
KNOWLEDGE_BASE_DIR: Path = KNOWLEDGE_BASE_DIRS[0]
VECTOR_DB_DIR: Path = _ROOT / "vector_db"
VERSIONS_DIR: Path = VECTOR_DB_DIR / "versions"
LATEST_JSON: Path = VECTOR_DB_DIR / "latest.json"

# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
# Deterministic, project-local cache so the model is downloaded once and
# reused regardless of the OS-default HuggingFace cache location.
EMBEDDING_CACHE_DIR: Path = _ROOT / ".cache" / "embeddings"

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 500       # characters
CHUNK_OVERLAP: int = 100    # characters

# ---------------------------------------------------------------------------
# CSV ingestion
# ---------------------------------------------------------------------------
# CSV files with more rows than this, where every value is numeric, are
# summarized into a single Document instead of one Document per row (avoids
# flooding the knowledge base with near-duplicate parameter-sweep rows).
CSV_ROW_SUMMARY_THRESHOLD: int = 10

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K: int = 5
SIMILARITY_THRESHOLD: float = 0.0   # minimum cosine similarity to include

# ---------------------------------------------------------------------------
# Groq
# ---------------------------------------------------------------------------
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")  # from .env, or pass api_key= at call-time.
GROQ_MODEL: str = "llama-3.1-8b-instant"
GROQ_CHAT_COMPLETIONS_URL: str = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MAX_TOKENS: int = 200
GROQ_TEMPERATURE: float = 0.2
GROQ_REQUEST_USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"
