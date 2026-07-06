# Demand Forecasting Objectives

## System Goal

The retail demand forecasting system aims to reduce both overstocking and stock shortages
by analyzing historical sales, seasonality patterns, product categories, holiday effects,
regional trends, and current inventory levels.

## Core Forecasting Objectives

1. **Minimize stockouts**: Ensure high-demand products are available when customers want them.
2. **Minimize overstock**: Prevent excess inventory that ties up capital and increases holding costs.
3. **Improve order efficiency**: Place replenishment orders at the right time and in the right quantity.
4. **Enable data-driven decisions**: Replace gut-feel restocking with evidence-based forecasting.

## Machine Learning Models Used

### Regression Models (for demand quantity forecasting)
- **Linear Regression**: Baseline model; interpretable; suitable for products with stable, linear demand.
- **Random Forest Regressor**: Handles non-linear patterns and feature interactions; best for seasonally complex products.
- **Gradient Boosting Regressor**: Often achieves the lowest RMSE; suitable for products with complex demand drivers.
- **XGBoost**: Similar to Gradient Boosting; faster training with large datasets.
- **Ridge Regression**: Regularized linear model; useful when many features are correlated.

### Classification Models (for inventory risk classification)
- **Logistic Regression**: Predicts Normal / Stockout Risk / Overstock Risk labels.
- **Random Forest Classifier**: Robust to class imbalance; suitable for risk detection.
- **Gradient Boosting Classifier**: High F1 score for risk detection.
- **Support Vector Machine**: Effective for high-dimensional feature spaces.
- **K-Nearest Neighbors**: Simple; works well when similar products have similar risk profiles.

## Key Features Used in Forecasting

| Feature               | Description                                         |
|-----------------------|-----------------------------------------------------|
| units_sold            | Historical units sold (target variable for regression) |
| inventory_level       | Current stock level                                 |
| demand_forecast       | System-generated demand forecast                    |
| inventory_gap         | Inventory level minus demand forecast               |
| price                 | Current selling price                               |
| discount              | Active discount percentage                          |
| competitor_pricing    | Competitor's price for the same product             |
| holiday_promotion     | Binary flag for holiday or promotion period         |
| region                | Geographic sales region                             |
| category              | Product category                                    |
| stockout_risk         | Risk classification (High / Medium / Low)           |
| overstock_risk        | Risk classification (High / Medium / Low)           |

## Evaluation Metrics

| Metric   | Better When | Used For          |
|----------|-------------|-------------------|
| MAE      | Lower       | Regression models |
| RMSE     | Lower       | Regression models |
| R² Score | Higher      | Regression models |
| Accuracy | Higher      | Classification    |
| F1 Score | Higher      | Classification    |
| Precision| Higher      | Classification    |
| Recall   | Higher      | Classification    |

## Forecasting Horizons

- **Next Day**: Short-term replenishment decisions; uses the most recent 30-day rolling window.
- **Next Month**: Medium-term order planning; incorporates seasonality and holiday flags.

## System Limitations

- The model is trained on synthetic retail data designed for educational purposes.
- Real-world deployment would require retraining on actual transactional data.
- Demand_forecast and units_sold have a near 1-to-1 synthetic relationship in the current dataset, which inflates R² scores in single-feature demos.
- Class imbalance in stockout risk can cause classification models to underperform on minority classes.
