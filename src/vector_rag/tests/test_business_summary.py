"""Tests for business_summary.py — aggregate document generation from the cleaned dataset."""

from __future__ import annotations

from pathlib import Path

import pytest

from vector_rag.business_summary import generate_business_summaries


@pytest.fixture
def tiny_cleaned_csv(tmp_path: Path) -> Path:
    """A minimal cleaned-dataset CSV: 2 regions, 2 months, known revenue values."""
    path = tmp_path / "retail_store_cleaned.csv"
    header = (
        "date,store_id,product_id,category,region,inventory_level,units_sold,"
        "units_ordered,demand_forecast,price,discount,weather_condition,"
        "holiday_promotion,competitor_pricing,seasonality,demand_forecast_original,"
        "year,month,month_name,day_of_week,week_of_year,sales_revenue,"
        "inventory_gap,stockout_risk,overstock_risk"
    )
    rows = [
        # West, Jan 2023: revenue 1000 (units 10) — holiday day
        "2023-01-05,S001,P0001,Toys,West,100,10,5,10,100.0,0,Sunny,1,95.0,Winter,10,2023,1,January,Thursday,1,1000.0,0,Normal,Normal",
        # West, Feb 2023: revenue 500 (units 5), pricier product — normal day
        "2023-02-10,S001,P0002,Furniture,West,100,5,5,5,250.0,0,Sunny,0,240.0,Winter,5,2023,2,February,Friday,6,500.0,0,Normal,Normal",
        # East, Jan 2023: revenue 200 (units 4) — normal day
        "2023-01-06,S002,P0003,Clothing,East,100,4,5,4,50.0,0,Rainy,0,48.0,Winter,4,2023,1,January,Friday,1,200.0,0,Normal,Normal",
    ]
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_missing_csv_returns_empty_without_raising(tmp_path: Path) -> None:
    result = generate_business_summaries(
        csv_path=tmp_path / "nope.csv", output_dir=tmp_path / "out"
    )
    assert result == []
    assert not (tmp_path / "out").exists()


def test_generates_expected_files_with_correct_totals(tiny_cleaned_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "summaries"
    written = generate_business_summaries(csv_path=tiny_cleaned_csv, output_dir=out)

    names = {p.name for p in written}
    assert {
        "overall_sales_summary.md",
        "regional_performance.md",
        "monthly_sales.md",
        "category_performance.md",
        "top_products.md",
        "holiday_promotion_impact.md",
    } <= names

    overall = (out / "overall_sales_summary.md").read_text(encoding="utf-8")
    assert "$1,700.00" in overall  # 1000 + 500 + 200
    assert "19" in overall  # 10 + 5 + 4 units

    regional = (out / "regional_performance.md").read_text(encoding="utf-8")
    assert "West region generated $1,500.00" in regional
    assert "East region generated $200.00" in regional
    assert "West region has the highest revenue" in regional

    monthly = (out / "monthly_sales.md").read_text(encoding="utf-8")
    assert "January 2023: $1,200.00 revenue" in monthly
    assert "best-selling month was January 2023" in monthly

    products = (out / "top_products.md").read_text(encoding="utf-8")
    assert "In the West region, the highest-priced product is P0002 (Furniture) at $250.00." in products


def test_output_is_deterministic(tiny_cleaned_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "summaries"
    generate_business_summaries(csv_path=tiny_cleaned_csv, output_dir=out)
    first = {p.name: p.read_bytes() for p in out.iterdir()}

    generate_business_summaries(csv_path=tiny_cleaned_csv, output_dir=out)
    second = {p.name: p.read_bytes() for p in out.iterdir()}

    assert first == second
