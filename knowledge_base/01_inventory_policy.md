# Inventory Policy

## Purpose
This document defines the inventory management policy for the retail demand forecasting system.
It establishes safety stock thresholds, replenishment triggers, and risk classification rules.

## Safety Stock Rules

- **Normal products**: Maintain safety stock between 15% and 25% above expected demand at all times.
- **High stockout risk products**: Prioritize replenishment immediately when inventory falls below forecast demand.
- **Possible overstock products**: Reduce new purchase orders and consider discounts or stock redistribution to other stores.

## Replenishment Triggers

A replenishment order should be placed when:
1. Current inventory level drops below the demand forecast for the next 7 days.
2. The stockout risk flag is marked "High" for three or more consecutive records.
3. Inventory gap (inventory level minus demand forecast) falls below -50 units.

## Stockout Risk Classification

| Risk Level | Condition |
|------------|-----------|
| High       | Inventory level < demand forecast AND units ordered < units sold last period |
| Medium     | Inventory level between 100% and 120% of demand forecast |
| Low        | Inventory level > 120% of demand forecast |

## Overstock Risk Classification

| Risk Level | Condition |
|------------|-----------|
| High       | Inventory level > 150% of demand forecast AND units sold declining |
| Medium     | Inventory level between 130% and 150% of demand forecast |
| Low        | Inventory level within 130% of demand forecast |

## Action Guidelines

- Do not increase purchase orders for products flagged as High overstock risk.
- Transfer excess inventory from overstocked stores to understocked stores in the same region before placing new orders.
- For fast-moving products, set safety stock at the upper bound (25%) to account for demand variability.
- For slow-moving products, set safety stock at the lower bound (15%) to minimize holding costs.

## Review Frequency

- Inventory policy parameters should be reviewed quarterly.
- Thresholds may be adjusted during holiday seasons or promotional periods.
