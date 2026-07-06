"""Shared fixtures for the vector_rag test suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vector_rag import config


@pytest.fixture
def tmp_kb_dir(tmp_path: Path) -> Path:
    """
    A small synthetic knowledge-base directory covering every CsvLoader shape:
    a normal per-row CSV, a transposed key-value CSV, a large numeric sweep
    CSV, plain text/markdown files, a JSON file, and a "predictions" file
    that must be skipped.
    """
    kb = tmp_path / "kb"
    kb.mkdir()

    (kb / "model_comparison.csv").write_text(
        "model,Accuracy,F1 Score\n"
        "Logistic Regression,0.48,0.47\n"
        "Random Forest,0.49,0.48\n",
        encoding="utf-8",
    )

    (kb / "best_fit_result.csv").write_text(
        ",0\nbest_slope,0.99\nbest_intercept,-4.2\nRMSE,8.6\n",
        encoding="utf-8",
    )

    sweep_rows = "\n".join(f"{i},{i * 2},{100 - i}" for i in range(15))
    (kb / "trial_sweep.csv").write_text(
        f"slope,intercept,RMSE\n{sweep_rows}\n", encoding="utf-8"
    )

    (kb / "notes.txt").write_text("Plain text knowledge base note.", encoding="utf-8")
    (kb / "policy.md").write_text("# Policy\nSome markdown content.", encoding="utf-8")

    (kb / "items.json").write_text(
        json.dumps([{"name": "widget", "risk": "low"}]), encoding="utf-8"
    )

    # Must be skipped by DocumentLoader regardless of content.
    (kb / "classification_predictions.csv").write_text(
        "store_id,predicted\nS001,Normal\n", encoding="utf-8"
    )

    return kb


@pytest.fixture
def groq_api_key() -> str:
    """The configured Groq API key (from .env / environment), or ''."""
    return config.GROQ_API_KEY
