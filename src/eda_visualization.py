from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT_DIR = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = ROOT_DIR / "data" / "cleaned" / "retail_store_cleaned.csv"
CHARTS_DIR = ROOT_DIR / "outputs" / "charts"

COLORS = ["#2563eb", "#16a34a", "#f97316", "#dc2626", "#7c3aed", "#0891b2", "#0f766e", "#be123c"]
TEXT = "#111827"
GRID = "#d1d5db"


def font(size=18, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def text(draw, xy, value, size=18, fill=TEXT, anchor=None, bold=False):
    draw.text(xy, str(value), fill=fill, font=font(size, bold), anchor=anchor)


def new_canvas(width=1200, height=720, title=""):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    text(draw, (width / 2, 36), title, 30, anchor="mm", bold=True)
    return image, draw


def save(image, filename):
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    image.save(CHARTS_DIR / filename, "PNG")


def clear_old_charts():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    for chart_file in CHARTS_DIR.glob("*.*"):
        if chart_file.suffix.lower() in {".png", ".svg"}:
            chart_file.unlink()


def monthly_sales_line_chart(monthly):
    image, draw = new_canvas(title="Monthly Units Sold Trend")

    left, top, right, bottom = 100, 95, 1140, 610
    values = monthly["total_units_sold"].astype(float).tolist()
    dates = pd.to_datetime(monthly["date"]).dt.strftime("%Y-%m").tolist()

    min_y, max_y = min(values), max(values)
    span_y = max(max_y - min_y, 1)

    draw.line((left, top, left, bottom), fill=GRID, width=2)
    draw.line((left, bottom, right, bottom), fill=GRID, width=2)

    for i in range(5):
        y = bottom - i * (bottom - top) / 4
        label = min_y + i * span_y / 4
        draw.line((left, y, right, y), fill="#eef2f7", width=1)
        text(draw, (left - 12, y), f"{label:,.0f}", 14, anchor="rm")

    points = []
    for i, value in enumerate(values):
        x = left + i * (right - left) / max(len(values) - 1, 1)
        y = bottom - (value - min_y) / span_y * (bottom - top)
        points.append((x, y))

    draw.line(points, fill=COLORS[0], width=4)

    for x, y in points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=COLORS[0])

    label_step = max(len(dates) // 8, 1)

    for i, label in enumerate(dates):
        if i % label_step == 0 or i == len(dates) - 1:
            text(draw, (points[i][0], bottom + 28), label, 14, anchor="mm")

    text(draw, ((left + right) / 2, 680), "Month", 17, anchor="mm", bold=True)
    text(draw, (left, 72), "Units Sold", 16, anchor="lm", bold=True)

    save(image, "01_monthly_sales_trend_line.png")


def revenue_by_category_bar_chart(category_revenue):
    image, draw = new_canvas(title="Revenue by Product Category")

    left, top, right, bottom = 230, 100, 1120, 610
    max_value = float(category_revenue["sales_revenue"].max())

    bar_h = 58
    gap = 32

    for i, row in category_revenue.reset_index(drop=True).iterrows():
        y = top + i * (bar_h + gap)
        value = float(row["sales_revenue"])
        width = (right - left) * value / max(max_value, 1)

        draw.rounded_rectangle(
            (left, y, left + width, y + bar_h),
            radius=8,
            fill=COLORS[i % len(COLORS)]
        )

        text(draw, (left - 16, y + bar_h / 2), row["category"], 18, anchor="rm", bold=True)
        text(draw, (left + width + 12, y + bar_h / 2), f"${value/1_000_000:.1f}M", 17, anchor="lm")

    text(draw, ((left + right) / 2, 680), "Sales Revenue", 17, anchor="mm", bold=True)

    save(image, "02_revenue_by_category_bar.png")


def stockout_risk_by_category_chart(df):
    image, draw = new_canvas(title="Stockout Risk Rate by Product Category")

    left, top, right, bottom = 230, 100, 1120, 610

    risk_by_category = (
        df.groupby("category")
        .agg(
            total_records=("stockout_risk", "count"),
            high_risk_records=("stockout_risk", lambda x: (x == "High").sum())
        )
        .reset_index()
    )

    risk_by_category["stockout_risk_rate"] = (
        risk_by_category["high_risk_records"] / risk_by_category["total_records"] * 100
    )

    risk_by_category = risk_by_category.sort_values("stockout_risk_rate", ascending=False)

    max_value = risk_by_category["stockout_risk_rate"].max()
    bar_h = 58
    gap = 32

    for i, row in risk_by_category.reset_index(drop=True).iterrows():
        y = top + i * (bar_h + gap)
        value = float(row["stockout_risk_rate"])
        width = (right - left) * value / max(max_value, 1)

        draw.rounded_rectangle(
            (left, y, left + width, y + bar_h),
            radius=8,
            fill=COLORS[i % len(COLORS)]
        )

        text(draw, (left - 16, y + bar_h / 2), row["category"], 18, anchor="rm", bold=True)
        text(draw, (left + width + 12, y + bar_h / 2), f"{value:.1f}% ({row['high_risk_records']:,.0f})", 17, anchor="lm")

    text(draw, ((left + right) / 2, 680), "Stockout Risk Rate", 17, anchor="mm", bold=True)

    save(image, "03_stockout_risk_by_category_bar.png")


def inventory_vs_demand_scatter_chart(df):
    image, draw = new_canvas(title="Inventory vs Demand Forecast by Category")

    left, top, right, bottom = 100, 100, 1060, 610

    category_inventory = (
        df.groupby("category")
        .agg(
            avg_inventory=("inventory_level", "mean"),
            avg_demand_forecast=("demand_forecast", "mean"),
            avg_inventory_gap=("inventory_gap", "mean")
        )
        .reset_index()
    )

    x_min = category_inventory["avg_inventory"].min()
    x_max = category_inventory["avg_inventory"].max()
    y_min = category_inventory["avg_demand_forecast"].min()
    y_max = category_inventory["avg_demand_forecast"].max()

    draw.line((left, top, left, bottom), fill=GRID, width=2)
    draw.line((left, bottom, right, bottom), fill=GRID, width=2)

    for i in range(5):
        x = left + i * (right - left) / 4
        y = bottom - i * (bottom - top) / 4

        draw.line((x, top, x, bottom), fill="#eef2f7", width=1)
        draw.line((left, y, right, y), fill="#eef2f7", width=1)

        text(draw, (x, bottom + 28), f"{x_min + i * (x_max - x_min) / 4:.0f}", 14, anchor="mm")
        text(draw, (left - 12, y), f"{y_min + i * (y_max - y_min) / 4:.0f}", 14, anchor="rm")

    for i, row in category_inventory.iterrows():
        x = left + (row["avg_inventory"] - x_min) / max(x_max - x_min, 1) * (right - left)
        y = bottom - (row["avg_demand_forecast"] - y_min) / max(y_max - y_min, 1) * (bottom - top)

        radius = 9 + min(abs(row["avg_inventory_gap"]) / 10, 18)

        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=COLORS[i % len(COLORS)])
        text(draw, (x + radius + 6, y), row["category"], 14, anchor="lm")

    text(draw, ((left + right) / 2, 680), "Average Inventory", 17, anchor="mm", bold=True)
    text(draw, (35, (top + bottom) / 2), "Average Demand Forecast", 17, anchor="mm", bold=True)

    save(image, "04_inventory_vs_demand_scatter.png")


def units_sold_boxplot(df):
    image, draw = new_canvas(title="Units Sold Distribution by Product Category")

    left, top, right, bottom = 150, 100, 1120, 610

    categories = sorted(df["category"].unique())
    max_value = df["units_sold"].max()
    min_value = df["units_sold"].min()
    span = max(max_value - min_value, 1)

    draw.line((left, top, left, bottom), fill=GRID, width=2)
    draw.line((left, bottom, right, bottom), fill=GRID, width=2)

    for i in range(5):
        y = bottom - i * (bottom - top) / 4
        label = min_value + i * span / 4
        draw.line((left, y, right, y), fill="#eef2f7", width=1)
        text(draw, (left - 12, y), f"{label:.0f}", 14, anchor="rm")

    box_width = 70
    spacing = (right - left) / max(len(categories), 1)

    for i, category in enumerate(categories):
        values = df[df["category"] == category]["units_sold"].dropna()

        q1 = values.quantile(0.25)
        median = values.quantile(0.50)
        q3 = values.quantile(0.75)
        min_whisker = values.quantile(0.05)
        max_whisker = values.quantile(0.95)

        x = left + spacing * i + spacing / 2

        def y_pos(value):
            return bottom - (value - min_value) / span * (bottom - top)

        y_q1 = y_pos(q1)
        y_median = y_pos(median)
        y_q3 = y_pos(q3)
        y_min = y_pos(min_whisker)
        y_max = y_pos(max_whisker)

        color = COLORS[i % len(COLORS)]

        draw.line((x, y_min, x, y_max), fill=color, width=3)
        draw.line((x - 18, y_min, x + 18, y_min), fill=color, width=3)
        draw.line((x - 18, y_max, x + 18, y_max), fill=color, width=3)

        draw.rectangle((x - box_width / 2, y_q3, x + box_width / 2, y_q1), outline=color, width=3)
        draw.line((x - box_width / 2, y_median, x + box_width / 2, y_median), fill=color, width=4)

        text(draw, (x, bottom + 28), category, 13, anchor="mm")

    text(draw, ((left + right) / 2, 680), "Product Category", 17, anchor="mm", bold=True)
    text(draw, (left, 72), "Units Sold", 16, anchor="lm", bold=True)

    save(image, "05_units_sold_distribution_boxplot.png")


def correlation_heatmap(corr):
    labels = list(corr.columns)
    cell = 82
    left, top = 270, 115

    image, draw = new_canvas(width=1180, height=850, title="Inventory and Sales Correlation Heatmap")

    for i, row_label in enumerate(labels):
        text(draw, (left - 14, top + i * cell + cell / 2), row_label, 14, anchor="rm")
        text(draw, (left + i * cell + cell / 2, top - 18), row_label[:12], 12, anchor="mm")

        for j, col_label in enumerate(labels):
            value = float(corr.loc[row_label, col_label])
            intensity = int(150 * abs(value))

            if value >= 0:
                fill = (255, 240 - intensity // 3, 220 - intensity)
            else:
                fill = (220 - intensity, 235 - intensity // 3, 255)

            x0 = left + j * cell
            y0 = top + i * cell

            draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=fill, outline="white")
            text(draw, (x0 + cell / 2, y0 + cell / 2), f"{value:.2f}", 14, anchor="mm", bold=True)

    save(image, "06_correlation_heatmap.png")


def build_charts(df):
    clear_old_charts()

    daily_counts = (
        df.assign(day=df["date"].dt.date)
        .groupby(pd.Grouper(key="date", freq="MS"))["day"]
        .nunique()
        .reset_index(name="days")
    )

    complete_months = daily_counts[daily_counts["days"] >= 20]["date"]

    monthly = (
        df.groupby(pd.Grouper(key="date", freq="MS"))
        .agg(total_units_sold=("units_sold", "sum"))
        .reset_index()
    )

    monthly = monthly[monthly["date"].isin(complete_months)]

    monthly_sales_line_chart(monthly)

    category_revenue = (
        df.groupby("category")["sales_revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    revenue_by_category_bar_chart(category_revenue)
    stockout_risk_by_category_chart(df)
    inventory_vs_demand_scatter_chart(df)
    units_sold_boxplot(df)

    numeric_columns = [
        "inventory_level",
        "units_sold",
        "units_ordered",
        "demand_forecast",
        "price",
        "discount",
        "competitor_pricing",
        "sales_revenue",
        "inventory_gap",
    ]

    correlation_heatmap(df[numeric_columns].corr())


def main():
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["date"])
    build_charts(df)
    print(f"Created 6 PNG visualization files in: {CHARTS_DIR}")


if __name__ == "__main__":
    main()