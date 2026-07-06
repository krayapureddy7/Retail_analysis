"""Tests for document_loader.py — CsvLoader shape branching + DocumentLoader dispatch."""

from __future__ import annotations

from pathlib import Path

from vector_rag.document_loader import CsvLoader, DocumentLoader


def test_csv_loader_per_row_default(tmp_path: Path) -> None:
    csv_path = tmp_path / "model_comparison.csv"
    csv_path.write_text("model,Accuracy\nLogistic Regression,0.48\nRandom Forest,0.49\n", encoding="utf-8")

    docs = CsvLoader().load(csv_path)

    assert len(docs) == 2
    assert docs[0].text == "model: Logistic Regression | Accuracy: 0.48"
    assert docs[0].metadata["document_type"] == "csv"
    assert docs[0].metadata["row"] == 0
    assert docs[1].metadata["row"] == 1


def test_csv_loader_transposed_merges_into_one_document(tmp_path: Path) -> None:
    csv_path = tmp_path / "best_fit_result.csv"
    csv_path.write_text(",0\nbest_slope,0.99\nbest_intercept,-4.2\nRMSE,8.6\n", encoding="utf-8")

    docs = CsvLoader().load(csv_path)

    assert len(docs) == 1
    assert docs[0].text == "best_slope: 0.99 | best_intercept: -4.2 | RMSE: 8.6"
    assert docs[0].metadata["document_type"] == "csv"
    assert docs[0].metadata["row"] == "all"


def test_csv_loader_numeric_bulk_collapses_to_summary(tmp_path: Path) -> None:
    csv_path = tmp_path / "trial_sweep.csv"
    rows = "\n".join(f"{i},{i * 2},{100 - i}" for i in range(15))
    csv_path.write_text(f"slope,intercept,RMSE\n{rows}\n", encoding="utf-8")

    docs = CsvLoader().load(csv_path)

    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata["document_type"] == "csv_summary"
    assert doc.metadata["row_count"] == 15
    # Lowest RMSE (last column) is at row i=14: RMSE=86, slope=14, intercept=28.
    assert "Best trial (lowest RMSE): slope: 14" in doc.text
    assert "RMSE: 86" in doc.text


def test_csv_loader_small_numeric_file_stays_per_row(tmp_path: Path) -> None:
    """Below CSV_ROW_SUMMARY_THRESHOLD, even all-numeric rows stay one-per-row."""
    csv_path = tmp_path / "threshold_trials.csv"
    csv_path.write_text("threshold,accuracy\n0.3,0.9\n0.4,0.91\n", encoding="utf-8")

    docs = CsvLoader().load(csv_path)

    assert len(docs) == 2
    assert docs[0].metadata["document_type"] == "csv"


def test_document_loader_skips_predictions_files(tmp_kb_dir: Path) -> None:
    loader = DocumentLoader(tmp_kb_dir)
    docs = loader.load_all()

    sources = [d.metadata["source"] for d in docs]
    assert not any("predictions" in s.lower() for s in sources)


def test_document_loader_dispatches_all_formats(tmp_kb_dir: Path) -> None:
    loader = DocumentLoader(tmp_kb_dir)
    docs = loader.load_all()

    types_by_source = {Path(d.metadata["source"]).name: d.metadata["document_type"] for d in docs}

    assert types_by_source["notes.txt"] == "txt"
    assert types_by_source["policy.md"] == "markdown"
    assert types_by_source["items.json"] == "json"
    assert types_by_source["best_fit_result.csv"] == "csv"  # transposed, merged
    assert types_by_source["trial_sweep.csv"] == "csv_summary"  # 15-row numeric sweep


def test_document_loader_missing_directory_returns_empty(tmp_path: Path) -> None:
    loader = DocumentLoader(tmp_path / "does_not_exist")
    assert loader.load_all() == []
