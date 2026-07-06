from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "retail_store.csv"
CLEANED_DIR = ROOT_DIR / "data" / "cleaned"
DATABASE_DIR = ROOT_DIR / "data" / "database"
CLEANED_DATA_PATH = CLEANED_DIR / "retail_store_cleaned.csv"
DATABASE_PATH = DATABASE_DIR / "retail_store.db"


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace("/", "_", regex=False)
        .str.replace(" ", "_", regex=False)
    )
    return df


def clean_retail_data(raw_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    df = standardize_columns(df)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    text_columns = [
        "store_id",
        "product_id",
        "category",
        "region",
        "weather_condition",
        "seasonality",
    ]
    for column in text_columns:
        df[column] = df[column].astype(str).str.strip()

    numeric_columns = [
        "inventory_level",
        "units_sold",
        "units_ordered",
        "demand_forecast",
        "price",
        "discount",
        "holiday_promotion",
        "competitor_pricing",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.drop_duplicates()

    non_negative_columns = [
        "inventory_level",
        "units_sold",
        "units_ordered",
        "price",
        "discount",
        "holiday_promotion",
        "competitor_pricing",
    ]
    for column in non_negative_columns:
        df[column] = df[column].clip(lower=0)

    df["demand_forecast_original"] = df["demand_forecast"]
    df["demand_forecast"] = df["demand_forecast"].clip(lower=0)

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.month_name()
    df["day_of_week"] = df["date"].dt.day_name()
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["sales_revenue"] = df["units_sold"] * df["price"] * (1 - df["discount"] / 100)
    df["inventory_gap"] = df["inventory_level"] - df["units_sold"]
    df["stockout_risk"] = np.where(df["inventory_level"] < df["demand_forecast"], "High", "Normal")
    df["overstock_risk"] = np.where(df["inventory_level"] > df["demand_forecast"] * 2, "High", "Normal")

    df = df.sort_values(["date", "store_id", "product_id"]).reset_index(drop=True)
    return df


def save_outputs(df: pd.DataFrame) -> None:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(CLEANED_DATA_PATH, index=False)

    with sqlite3.connect(DATABASE_PATH) as conn:
        df.to_sql("retail_sales", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retail_date ON retail_sales(date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retail_category ON retail_sales(category)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retail_region ON retail_sales(region)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retail_store_product ON retail_sales(store_id, product_id)")


def main() -> None:
    df = clean_retail_data()
    save_outputs(df)
    print(f"Cleaned rows: {len(df):,}")
    print(f"Cleaned data saved to: {CLEANED_DATA_PATH}")
    print(f"SQLite database saved to: {DATABASE_PATH}")


if __name__ == "__main__":
    main()
