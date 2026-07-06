"""
business_summary.py — Generate aggregate business documents from the cleaned
retail dataset for semantic-RAG ingestion.

The raw dataset (~73k daily rows) is far too large to index row-by-row, so
this module precomputes the aggregates users actually ask about — total
revenue, regional performance, monthly sales, top products, category
performance, holiday/promotion impact — and writes them as small,
self-contained markdown files under ``config.BUSINESS_SUMMARY_DIR``.

Output is deterministic (sorted groupbys, fixed rounding) so the ingest
corpus hash only changes when the underlying data changes.
"""

from __future__ import annotations

from pathlib import Path

from vector_rag import config
from vector_rag.utils import get_logger

logger = get_logger(__name__)


def _fmt_money(value: float) -> str:
    return f"${value:,.2f}"


def _fmt_int(value: float) -> str:
    return f"{int(value):,}"


def generate_business_summaries(
    csv_path: Path = config.CLEANED_DATA_CSV,
    output_dir: Path = config.BUSINESS_SUMMARY_DIR,
) -> list[Path]:
    """
    Compute aggregates from *csv_path* and write markdown summaries to
    *output_dir*. Returns the list of files written; returns ``[]`` (with a
    warning) if the cleaned dataset is missing so ingest can proceed with
    the other knowledge-base sources.
    """
    if not csv_path.exists():
        logger.warning("Cleaned dataset not found, skipping business summaries: %s", csv_path)
        return []

    import pandas as pd  # deferred: keep package import light

    logger.info("Generating business summaries from %s…", csv_path)
    df = pd.read_csv(csv_path, parse_dates=["date"])

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def _write(name: str, lines: list[str]) -> None:
        path = output_dir / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(path)

    date_min = df["date"].min().date()
    date_max = df["date"].max().date()
    total_revenue = df["sales_revenue"].sum()
    total_units = df["units_sold"].sum()

    # ---- overall_sales_summary.md --------------------------------------
    _write(
        "overall_sales_summary.md",
        [
            "# Overall Sales Summary",
            "",
            f"The retail dataset covers {date_min} to {date_max}.",
            f"Total revenue across all stores and regions: {_fmt_money(total_revenue)}.",
            f"Total units sold: {_fmt_int(total_units)}.",
            f"Average product price: {_fmt_money(df['price'].mean())}.",
            f"The data includes {df['store_id'].nunique()} stores, "
            f"{df['product_id'].nunique()} products, "
            f"{df['category'].nunique()} categories, and "
            f"{df['region'].nunique()} regions ({', '.join(sorted(df['region'].unique()))}).",
        ],
    )

    # ---- regional_performance.md ----------------------------------------
    regional = (
        df.groupby("region")
        .agg(revenue=("sales_revenue", "sum"), units=("units_sold", "sum"), avg_price=("price", "mean"))
        .sort_values("revenue", ascending=False)
    )
    region_lines = ["# Regional Sales Performance", ""]
    for region, row in regional.iterrows():
        region_lines.append(
            f"The {region} region generated {_fmt_money(row['revenue'])} in total revenue "
            f"from {_fmt_int(row['units'])} units sold, at an average price of {_fmt_money(row['avg_price'])}."
        )
    top_region, bottom_region = regional.index[0], regional.index[-1]
    region_lines += [
        "",
        f"The {top_region} region has the highest revenue ({_fmt_money(regional.iloc[0]['revenue'])}); "
        f"the {bottom_region} region has the lowest ({_fmt_money(regional.iloc[-1]['revenue'])}).",
    ]
    _write("regional_performance.md", region_lines)

    # ---- monthly_sales.md ------------------------------------------------
    monthly = (
        df.groupby(["year", "month", "month_name"])
        .agg(revenue=("sales_revenue", "sum"), units=("units_sold", "sum"))
        .reset_index()
        .sort_values(["year", "month"])
    )
    month_lines = ["# Monthly Sales", ""]
    for _, row in monthly.iterrows():
        month_lines.append(
            f"{row['month_name']} {int(row['year'])}: {_fmt_money(row['revenue'])} revenue, "
            f"{_fmt_int(row['units'])} units sold."
        )
    best = monthly.loc[monthly["revenue"].idxmax()]
    worst = monthly.loc[monthly["revenue"].idxmin()]
    month_lines += [
        "",
        f"The best-selling month was {best['month_name']} {int(best['year'])} "
        f"with {_fmt_money(best['revenue'])} in revenue.",
        f"The lowest-selling month was {worst['month_name']} {int(worst['year'])} "
        f"with {_fmt_money(worst['revenue'])} in revenue.",
    ]
    _write("monthly_sales.md", month_lines)

    # ---- category_performance.md ----------------------------------------
    categories = (
        df.groupby("category")
        .agg(revenue=("sales_revenue", "sum"), units=("units_sold", "sum"))
        .sort_values("revenue", ascending=False)
    )
    cat_lines = ["# Category Performance", ""]
    for category, row in categories.iterrows():
        cat_lines.append(
            f"The {category} category generated {_fmt_money(row['revenue'])} in revenue "
            f"from {_fmt_int(row['units'])} units sold."
        )
    cat_lines += ["", f"The top-performing category by revenue is {categories.index[0]}."]
    _write("category_performance.md", cat_lines)

    # ---- top_products.md -------------------------------------------------
    product_revenue = (
        df.groupby(["product_id", "category"])
        .agg(revenue=("sales_revenue", "sum"), units=("units_sold", "sum"))
        .sort_values("revenue", ascending=False)
        .head(5)
    )
    prod_lines = ["# Top Products", "", "Top 5 products by total revenue:"]
    for rank, ((product_id, category), row) in enumerate(product_revenue.iterrows(), start=1):
        prod_lines.append(
            f"{rank}. Product {product_id} ({category}): {_fmt_money(row['revenue'])} revenue, "
            f"{_fmt_int(row['units'])} units sold."
        )
    prod_lines += ["", "Highest-priced product in each region:"]
    priciest = df.loc[df.groupby("region")["price"].idxmax()].sort_values("region")
    for _, row in priciest.iterrows():
        prod_lines.append(
            f"In the {row['region']} region, the highest-priced product is {row['product_id']} "
            f"({row['category']}) at {_fmt_money(row['price'])}."
        )
    _write("top_products.md", prod_lines)

    # ---- holiday_promotion_impact.md --------------------------------------
    if "holiday_promotion" in df.columns:
        by_flag = df.groupby("holiday_promotion")["units_sold"].mean()
        if 0 in by_flag.index and 1 in by_flag.index and by_flag[0] > 0:
            uplift = (by_flag[1] - by_flag[0]) / by_flag[0] * 100
            _write(
                "holiday_promotion_impact.md",
                [
                    "# Holiday and Promotion Impact",
                    "",
                    f"On holiday/promotion days, products sell an average of {by_flag[1]:.1f} units per day, "
                    f"compared with {by_flag[0]:.1f} units on normal days — "
                    f"a {uplift:+.1f}% change in average daily units sold.",
                    "Use this uplift when planning inventory for holidays and promotional events "
                    "such as Black Friday, together with the holiday calendar and promotion planning guides.",
                ],
            )

    logger.info("Wrote %d business summary file(s) to %s", len(written), output_dir)
    return written
