from pathlib import Path
import sqlite3

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = ROOT_DIR / "data" / "database" / "retail_store.db"


SQL_QUERIES = {
    "sql_monthly_sales": """
        SELECT
            strftime('%Y-%m', date) AS month,
            SUM(units_sold) AS total_units_sold,
            ROUND(SUM(sales_revenue), 2) AS total_revenue,
            ROUND(AVG(inventory_level), 2) AS avg_inventory,
            ROUND(AVG(demand_forecast), 2) AS avg_demand_forecast
        FROM retail_sales
        GROUP BY strftime('%Y-%m', date)
        ORDER BY month;
    """,
    "sql_category_performance": """
        SELECT
            category,
            SUM(units_sold) AS total_units_sold,
            ROUND(SUM(sales_revenue), 2) AS total_revenue,
            ROUND(AVG(discount), 2) AS avg_discount,
            ROUND(AVG(price), 2) AS avg_price
        FROM retail_sales
        GROUP BY category
        ORDER BY total_revenue DESC;
    """,
    "sql_region_performance": """
        SELECT
            region,
            SUM(units_sold) AS total_units_sold,
            ROUND(SUM(sales_revenue), 2) AS total_revenue,
            ROUND(AVG(inventory_level), 2) AS avg_inventory
        FROM retail_sales
        GROUP BY region
        ORDER BY total_revenue DESC;
    """,
    "sql_inventory_risk": """
        SELECT
            category,
            region,
            SUM(CASE WHEN stockout_risk = 'High' THEN 1 ELSE 0 END) AS stockout_risk_records,
            SUM(CASE WHEN overstock_risk = 'High' THEN 1 ELSE 0 END) AS overstock_risk_records,
            ROUND(AVG(inventory_gap), 2) AS avg_inventory_gap
        FROM retail_sales
        GROUP BY category, region
        ORDER BY stockout_risk_records DESC, overstock_risk_records DESC;
    """,
    "sql_top_products": """
        SELECT
            product_id,
            category,
            SUM(units_sold) AS total_units_sold,
            ROUND(SUM(sales_revenue), 2) AS total_revenue,
            ROUND(AVG(demand_forecast), 2) AS avg_demand_forecast
        FROM retail_sales
        GROUP BY product_id, category
        ORDER BY total_units_sold DESC
        LIMIT 20;
    """,
}


def main() -> None:
    with sqlite3.connect(DATABASE_PATH) as conn:
        for name, query in SQL_QUERIES.items():
            result = pd.read_sql_query(query, conn)
            print(f"\n{name}")
            print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
