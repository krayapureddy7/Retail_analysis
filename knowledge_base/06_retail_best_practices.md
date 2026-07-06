# Retail Inventory Best Practices

## Overview
This document summarizes industry best practices for retail inventory management,
demand planning, and loss prevention that guide decision-making in this system.

## ABC Classification

Classify products into three tiers based on revenue contribution:

| Tier | Criteria                         | Recommended Strategy                              |
|------|----------------------------------|---------------------------------------------------|
| A    | Top 20% of products by revenue   | Tight inventory control; weekly review; low safety stock variance |
| B    | Next 30% of products by revenue  | Bi-weekly review; standard safety stock policy    |
| C    | Bottom 50% of products by revenue| Monthly review; minimize inventory; high service level not required |

## Demand Sensing

- Use the most recent 7–14 days of sales data as the primary signal for short-term forecasts.
- Apply exponential smoothing for products with stable demand (electronics, staples).
- Apply moving-average with seasonality adjustment for products with high seasonal variability.
- Always compare the system-generated demand_forecast against recent actual units_sold before trusting the forecast blindly.

## Safety Stock Formula

The standard safety stock formula:

```
Safety Stock = Z × σ_demand × √Lead_Time
```

Where:
- Z = service level factor (1.28 for 90%, 1.65 for 95%, 2.05 for 98%)
- σ_demand = standard deviation of daily demand
- Lead_Time = supplier lead time in days

## Inventory Turnover Ratio

```
Inventory Turnover = Cost of Goods Sold / Average Inventory Value
```

- A ratio below 3 indicates slow-moving inventory (consider clearance).
- A ratio above 12 indicates very fast-moving inventory (increase safety stock).
- Target ratio varies by category: Electronics 6–10; Clothing 4–6; Books 2–4; Food/Perishables 20+.

## Key Performance Indicators (KPIs)

| KPI                  | Description                                       | Target            |
|----------------------|---------------------------------------------------|-------------------|
| Fill Rate            | % of demand fulfilled from existing stock         | > 95%             |
| Stockout Rate        | % of time a product is out of stock               | < 5%              |
| Carrying Cost        | Annual cost to hold inventory (% of inventory value) | 20%–30%        |
| Order Accuracy       | % of orders fulfilled correctly                   | > 99%             |
| Days of Supply       | Current inventory / average daily demand          | 14–30 days typical|
| Overstock Ratio      | Inventory above max level / total inventory       | < 10%             |

## Regional Inventory Balancing

- Perform monthly inter-store and inter-region inventory balancing reviews.
- Identify stores with Overstock Risk High in the same category where another store has Stockout Risk High.
- Prioritize regional transfers over new supplier orders to reduce lead time and transportation cost.
- Maximum recommended transfer quantity: 30% of source store's available excess to avoid creating a new shortage at the source.

## Technology and Data Quality

- Inventory data should be refreshed daily from POS (point-of-sale) systems.
- Demand forecast should be recalculated weekly using updated sales history.
- Data anomalies (e.g., negative inventory, units_sold > inventory_level) should be flagged and reviewed before being used in forecasting models.
- Missing values in key features (price, inventory_level, demand_forecast) should never be imputed with zero — use the 7-day median for the product-store combination.

## Sustainability Considerations

- Minimizing overstock reduces waste and environmental impact, particularly for perishable and short-lifecycle products.
- Prefer regional suppliers with shorter lead times to reduce transportation emissions.
- End-of-season clearance is preferable to destruction for excess inventory.
