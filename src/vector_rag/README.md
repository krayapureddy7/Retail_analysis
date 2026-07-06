# vector_rag — Semantic RAG Pipeline

A self-contained, versioned Retrieval-Augmented Generation pipeline that answers
natural-language questions about the project's ML results using semantic
(embedding-based) search + Groq LLM generation. Powers the "🧠 Semantic RAG" tab
in `streamlit_app/app.py`.

## How it works end-to-end

```
outputs/ml_results/*.{csv,txt,json}
        │
        ▼
DocumentLoader.load_all()          document_loader.py
  → list[Document]
        │
        ▼
clean_documents()                  preprocessing.py
  → normalized text
        │
        ▼
DocumentChunker.chunk_documents()  chunking.py
  → list[Chunk]  (sliding window, size=500, overlap=100 chars)
        │
        ▼
compute_corpus_hash(chunks)        versioning.py
  → 8-char SHA-256 of sorted chunk texts
        │
        ├── hash already in vector_db/versions/<hash>/ ──► load FAISS from disk (fast path)
        │
        └── new hash ──► SentenceTransformerEmbedder.encode(chunks)   embeddings.py
                            → VectorStore.build()                     vector_store.py
                            → VectorStore.save() + manifest.json      versioning.py
                            → latest.json updated to <hash>
        │
        ▼
VectorRAGPipeline.ask(question)    pipeline.py
        │
        ├─ 1. SemanticRetriever.retrieve(question)   retriever.py
        │       embed question → FAISS search (cosine via IndexFlatIP)
        │       → top_k RetrievedChunk, filtered by SIMILARITY_THRESHOLD
        │
        ├─ 2. PromptBuilder.build(question, chunks)  prompt_builder.py
        │       → (system_prompt, user_prompt) — strict "answer only from context" instructions
        │
        └─ 3. GroqGenerator.generate(...)            generator.py
                → calls Groq chat-completions API → answer string

  → PipelineResult(answer, chunks, scores, version, was_rebuilt)
```

## Module map

| File | Responsibility |
|---|---|
| `config.py` | Single source of truth for every path/constant (KB dir, vector DB dir, embedding model name, chunk size/overlap, top-k, Groq settings). |
| `document_loader.py` | Reads `.txt` / `.md` / `.csv` / `.json` from the knowledge-base directory into `Document` objects. `CsvLoader` branches on shape (see below). Skips any file with "predictions" in its name (too large/noisy). |
| `preprocessing.py` | Whitespace/line-ending normalization on document text. |
| `chunking.py` | Character-level sliding window → `Chunk` objects with full provenance metadata (source file, doc index, chunk index). |
| `embeddings.py` | Wraps `sentence_transformers.SentenceTransformer` (`BAAI/bge-small-en-v1.5`). Lazily loaded, L2-normalized output vectors. |
| `vector_store.py` | FAISS `IndexFlatIP` wrapper — build / save / load / search. Cosine similarity via inner product on unit vectors. |
| `versioning.py` | SHA-256 corpus hashing + on-disk version management (`vector_db/versions/<hash>/`, `vector_db/latest.json`). |
| `ingest.py` | Orchestrates load → clean → chunk → hash → (reuse cached index or embed + build + save). |
| `retriever.py` | Embeds a query and searches the FAISS store for the most similar chunks. |
| `prompt_builder.py` | Builds a grounded `(system_prompt, user_prompt)` pair from retrieved chunks + chat history. |
| `generator.py` | Calls the Groq chat-completions API (plain `urllib`, no extra HTTP dependency). |
| `pipeline.py` | `VectorRAGPipeline` — the public entry point wiring all of the above together (`ask()`, `rebuild()`). |

## Knowledge base sources & CSV handling

`config.KNOWLEDGE_BASE_DIRS` lists **three** ingested sources:

1. `outputs/ml_results/` — ML metrics artifacts written by `src/ML.py`
   (model comparison tables, classification report, regression fit results).
2. `knowledge_base/` — hand-written business docs (inventory policy, supplier
   context, promotion planning, holiday calendar, forecasting objectives,
   retail best practices).
3. `outputs/business_summaries/` — **auto-generated** on every ingest run by
   `business_summary.py` from the cleaned dataset
   (`data/cleaned/retail_store_cleaned.csv`): total revenue, regional
   performance, monthly sales, category performance, top/highest-priced
   products per region, and holiday/promotion uplift. Generation is
   deterministic, so the corpus hash (and therefore the FAISS index) only
   changes when the underlying data changes. If the cleaned CSV is missing,
   this source is skipped with a warning.

`CsvLoader` (in `document_loader.py`) handles three distinct CSV shapes so the
retrieved text is always readable, not garbled:

1. **Transposed key-value file** (e.g. `regression_best_fit_result.csv`,
   written by `DataFrame.T.to_csv()` — header `,0`) — merged into **one**
   Document of clean `metric: value` pairs, e.g.
   `"best_slope: 0.9942 | best_intercept: -4.2477 | MAE: 7.43 | RMSE: 8.6"`.
2. **Bulk numeric sweep file** (more rows than `config.CSV_ROW_SUMMARY_THRESHOLD`
   and every value numeric, e.g. `regression_best_fit_trial_error.csv`'s 30
   brute-force trials) — collapsed into **one summarized** Document (min/max/mean
   per column + the best/lowest-error trial called out explicitly), instead of
   30 near-duplicate documents that would dominate retrieval.
3. **Everything else** (small comparison tables like
   `classification_model_comparison.csv`) — one Document per row, as before.

## Versioning & the "don't re-embed every time" behavior

Every ingest run computes `compute_corpus_hash()` over the cleaned/chunked
corpus. If a `vector_db/versions/<hash>/` directory already exists (matching
`faiss.index` + `metadata.pkl`), the pipeline **loads it straight from disk** —
no re-embedding, no model call. A new version is only built when the knowledge
base content actually changes (new/edited files under `outputs/ml_results/`).
Old versions are never deleted automatically — they're harmless, safe to
remove manually from `vector_db/versions/` if you want to reclaim space.

## Embedding model loading & caching

- The model (`BAAI/bge-small-en-v1.5`, ~33 MB) downloads to a **project-local**
  cache directory, `Retail_analysis/.cache/embeddings/`, set explicitly via
  `cache_folder=` on `SentenceTransformer(...)` in `embeddings.py` — deterministic
  regardless of the OS-default HuggingFace cache location.
- `embeddings.get_default_embedder()` is a **process-wide singleton** — every
  `VectorRAGPipeline()` / `IngestPipeline()` / `SemanticRetriever()` created in
  the same process (e.g. a new Streamlit browser session re-using the same
  server process) shares the one already-loaded model instead of reloading it.
  The model is loaded from disk into memory only once per running process.

## Usage

```python
from vector_rag.pipeline import VectorRAGPipeline

pipeline = VectorRAGPipeline()   # auto-loads or builds the FAISS index
result = pipeline.ask(
    "What was the best regression fit?",
    api_key="gsk_…",   # Groq API key
)
print(result.answer)
for chunk in result.chunks:
    print(round(chunk.score, 3), chunk.text[:100])

# Force a rebuild even if the corpus hash hasn't changed:
pipeline.rebuild()
```

Without a Groq API key, `ask()` still returns retrieved chunks/scores — only
the final `answer` field falls back to a "no API key configured" message.

## Configuration reference (`config.py`)

| Constant | Default | Purpose |
|---|---|---|
| `KNOWLEDGE_BASE_DIR` | `outputs/ml_results` | Source documents for ingestion. |
| `VECTOR_DB_DIR` / `VERSIONS_DIR` / `LATEST_JSON` | `vector_db/…` | FAISS index storage + version pointer. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-Transformers model name. |
| `EMBEDDING_CACHE_DIR` | `.cache/embeddings` | Project-local on-disk model cache. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | Sliding-window chunking (characters). |
| `CSV_ROW_SUMMARY_THRESHOLD` | `10` | Row count above which a numeric CSV is summarized instead of exploded per-row. |
| `TOP_K` / `SIMILARITY_THRESHOLD` | `5` / `0.0` | Retrieval defaults. |
| `GROQ_API_KEY` / `GROQ_MODEL` / `GROQ_MAX_TOKENS` / `GROQ_TEMPERATURE` | — | Groq generation settings. |

## Relationship to the other chatbot

This package is independent from `src/rag_chatbot.py`, an older TF-IDF
(`scikit-learn`) based system that powers the separate "GenAI Assistant" tab.
The two do not share code, data, or caching.
