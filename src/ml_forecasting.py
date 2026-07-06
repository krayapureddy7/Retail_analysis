from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


REGRESSION_TARGET = "units_sold"
CLASSIFICATION_TARGET = "inventory_risk"


LEAKAGE_COLUMNS = {
    "units_sold",
    "sales_revenue",
    "inventory_gap",
    "stockout_risk",
    "overstock_risk",
    "inventory_risk",
    # demand_forecast is near-identical to units_sold in this dataset, and it is
    # also one of the two inputs of the stockout/overstock risk rule.
    "demand_forecast",
    "demand_forecast_original",
}

# inventory_level is a legitimate regression feature, but the inventory_risk
# label is a deterministic rule over inventory_level and demand_forecast, so
# the classification task must not see it.
CLASSIFICATION_ONLY_LEAKAGE_COLUMNS = {"inventory_level"}


REGRESSION_MODEL_OPTIONS = [
    "Linear Regression",
    "Decision Tree Regressor",
    "Random Forest Regressor",
    "Gradient Boosting Regressor",
    "AdaBoost Regressor",
]


CLASSIFICATION_MODEL_OPTIONS = [
    "Logistic Regression",
    "Decision Tree Classifier",
    "Random Forest Classifier",
    "Gradient Boosting Classifier",
    "AdaBoost Classifier",
]


REGRESSION_MODEL_FACTORIES = {
    "Linear Regression": lambda: LinearRegression(),
    "Decision Tree Regressor": lambda: DecisionTreeRegressor(
        random_state=42,
        max_depth=12,
    ),
    "Random Forest Regressor": lambda: RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        max_depth=18,
    ),
    "Gradient Boosting Regressor": lambda: GradientBoostingRegressor(random_state=42),
    "AdaBoost Regressor": lambda: AdaBoostRegressor(random_state=42, n_estimators=80),
}


CLASSIFICATION_MODEL_FACTORIES = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Decision Tree Classifier": lambda: DecisionTreeClassifier(
        random_state=42,
        max_depth=12,
    ),
    "Random Forest Classifier": lambda: RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        max_depth=18,
    ),
    "Gradient Boosting Classifier": lambda: GradientBoostingClassifier(random_state=42),
    "AdaBoost Classifier": lambda: AdaBoostClassifier(
        random_state=42,
        n_estimators=80,
        algorithm="SAMME",
    ),
}


# Backward-compatible name used by the existing Streamlit app.
MODEL_FACTORIES = REGRESSION_MODEL_FACTORIES


@dataclass
class ForecastExperiment:
    metrics: pd.DataFrame
    models: dict[str, Pipeline]
    feature_columns: list[str]
    best_model_name: str
    test_predictions: pd.DataFrame
    training_rows: int


@dataclass
class ClassificationExperiment:
    metrics: pd.DataFrame
    models: dict[str, Pipeline]
    feature_columns: list[str]
    best_model_name: str
    test_predictions: pd.DataFrame
    training_rows: int


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()
    model_df["date"] = pd.to_datetime(model_df["date"])
    model_df = add_date_features(model_df)
    model_df = add_inventory_risk_target(model_df)
    model_df = model_df.dropna(subset=[REGRESSION_TARGET])
    return model_df


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["year"] = result["date"].dt.year
    result["month"] = result["date"].dt.month
    result["month_name"] = result["date"].dt.month_name()
    result["day_of_week"] = result["date"].dt.day_name()
    result["week_of_year"] = result["date"].dt.isocalendar().week.astype(int)
    return result


def add_inventory_risk_target(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    stockout_high = (
        result["stockout_risk"].eq("High")
        if "stockout_risk" in result.columns
        else pd.Series(False, index=result.index)
    )
    overstock_high = (
        result["overstock_risk"].eq("High")
        if "overstock_risk" in result.columns
        else pd.Series(False, index=result.index)
    )
    result[CLASSIFICATION_TARGET] = np.select(
        [stockout_high, overstock_high],
        ["Stockout Risk", "Overstock Risk"],
        default="Normal",
    )
    return result


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if column not in LEAKAGE_COLUMNS and column != "date"
    ]


def chronological_split(
    model_df: pd.DataFrame,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Date-cutoff split so the test set lies strictly after the train set.

    A shuffled random split leaks future rows into training on this daily
    panel data and inflates every reported metric.
    """
    cutoff_date = model_df["date"].quantile(1 - test_size)
    train_df = model_df[model_df["date"] <= cutoff_date]
    test_df = model_df[model_df["date"] > cutoff_date]
    if train_df.empty or test_df.empty:
        ordered = model_df.sort_values("date")
        split_at = max(1, int(len(ordered) * (1 - test_size)))
        train_df = ordered.iloc[:split_at]
        test_df = ordered.iloc[split_at:]
    return train_df, test_df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_features = X.select_dtypes(include=["int64", "int32", "float64", "float32"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("number", StandardScaler(), numeric_features),
        ],
        remainder="drop",
    )


def run_forecast_experiment(
    df: pd.DataFrame,
    selected_models: list[str] | None = None,
    test_size: float = 0.2,
    max_rows: int | None = None,
) -> ForecastExperiment:
    model_df = prepare_model_frame(df)
    model_df = limit_training_rows(model_df, max_rows)
    feature_columns = get_feature_columns(model_df)

    train_df, test_df = chronological_split(model_df, test_size)
    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = train_df[REGRESSION_TARGET]
    y_test = test_df[REGRESSION_TARGET]

    selected_models = selected_models or list(REGRESSION_MODEL_FACTORIES)
    metrics_rows = []
    trained_models: dict[str, Pipeline] = {}
    prediction_frame = X_test.copy()
    prediction_frame["actual_units_sold"] = y_test.values

    for model_name in selected_models:
        model = REGRESSION_MODEL_FACTORIES[model_name]()
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = np.maximum(pipeline.predict(X_test), 0)

        mae = mean_absolute_error(y_test, predictions)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        r2 = r2_score(y_test, predictions)
        mape = _safe_mape(y_test, predictions)
        accuracy_like = max(0, 100 - mape)

        metrics_rows.append(
            {
                "Model": model_name,
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
                "R2 Score": round(r2, 4),
                "MAPE %": round(mape, 2),
                "Accuracy %": round(accuracy_like, 2),
            }
        )
        trained_models[model_name] = pipeline
        prediction_frame[f"{model_name} Prediction"] = np.round(predictions, 2)

    metrics = pd.DataFrame(metrics_rows).sort_values(
        ["RMSE", "MAE"],
        ascending=[True, True],
    )
    best_model_name = str(metrics.iloc[0]["Model"])

    return ForecastExperiment(
        metrics=metrics,
        models=trained_models,
        feature_columns=feature_columns,
        best_model_name=best_model_name,
        test_predictions=prediction_frame,
        training_rows=len(model_df),
    )


def run_classification_experiment(
    df: pd.DataFrame,
    selected_models: list[str] | None = None,
    test_size: float = 0.2,
    max_rows: int | None = None,
) -> ClassificationExperiment:
    model_df = prepare_model_frame(df)
    model_df = limit_training_rows(model_df, max_rows)
    feature_columns = [
        column
        for column in get_feature_columns(model_df)
        if column not in CLASSIFICATION_ONLY_LEAKAGE_COLUMNS
    ]

    label_encoder = LabelEncoder()
    label_encoder.fit(model_df[CLASSIFICATION_TARGET])
    train_df, test_df = chronological_split(model_df, test_size)
    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = label_encoder.transform(train_df[CLASSIFICATION_TARGET])
    y_test = label_encoder.transform(test_df[CLASSIFICATION_TARGET])

    selected_models = selected_models or list(CLASSIFICATION_MODEL_FACTORIES)
    metrics_rows = []
    trained_models: dict[str, Pipeline] = {}
    prediction_frame = X_test.copy()
    prediction_frame["actual_inventory_risk"] = label_encoder.inverse_transform(y_test)

    for model_name in selected_models:
        model = CLASSIFICATION_MODEL_FACTORIES[model_name]()
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        decoded_predictions = label_encoder.inverse_transform(predictions.astype(int))

        metrics_rows.append(
            {
                "Model": model_name,
                "Accuracy": round(accuracy_score(y_test, predictions), 4),
                "Precision": round(
                    precision_score(y_test, predictions, average="weighted", zero_division=0),
                    4,
                ),
                "Recall": round(
                    recall_score(y_test, predictions, average="weighted", zero_division=0),
                    4,
                ),
                "F1 Score": round(
                    f1_score(y_test, predictions, average="weighted", zero_division=0),
                    4,
                ),
            }
        )
        trained_models[model_name] = pipeline
        prediction_frame[f"{model_name} Prediction"] = decoded_predictions

    metrics = pd.DataFrame(metrics_rows).sort_values(
        ["F1 Score", "Accuracy"],
        ascending=[False, False],
    )
    best_model_name = str(metrics.iloc[0]["Model"])

    return ClassificationExperiment(
        metrics=metrics,
        models=trained_models,
        feature_columns=feature_columns,
        best_model_name=best_model_name,
        test_predictions=prediction_frame,
        training_rows=len(model_df),
    )


def limit_training_rows(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=42).reset_index(drop=True)


def forecast_inventory(
    df: pd.DataFrame,
    model: Pipeline,
    feature_columns: list[str],
    horizon_days: int,
    safety_stock_percent: float,
    max_items: int,
) -> pd.DataFrame:
    model_df = prepare_model_frame(df)
    latest_rows = (
        model_df.sort_values("date")
        .groupby(["store_id", "product_id"], as_index=False)
        .tail(1)
        .sort_values(["store_id", "product_id"])
        .head(max_items)
    )

    if latest_rows.empty:
        return pd.DataFrame()

    future_rows = []
    for day_offset in range(1, horizon_days + 1):
        future = latest_rows.copy()
        future["date"] = future["date"] + pd.to_timedelta(day_offset, unit="D")
        future = add_date_features(future)
        future = add_inventory_risk_target(future)
        if "holiday_promotion" in future.columns:
            future["holiday_promotion"] = 0
        future_rows.append(future)

    future_df = pd.concat(future_rows, ignore_index=True)
    X_future = future_df.reindex(columns=feature_columns)
    future_df["predicted_units_sold"] = np.maximum(model.predict(X_future), 0)

    summary = (
        future_df.groupby(["store_id", "product_id", "category", "region"], as_index=False)
        .agg(
            forecast_start=("date", "min"),
            forecast_end=("date", "max"),
            current_inventory=("inventory_level", "last"),
            predicted_demand=("predicted_units_sold", "sum"),
            avg_daily_demand=("predicted_units_sold", "mean"),
        )
    )
    summary["safety_stock"] = summary["predicted_demand"] * (safety_stock_percent / 100)
    summary["recommended_inventory"] = summary["predicted_demand"] + summary["safety_stock"]
    summary["recommended_order_qty"] = (
        summary["recommended_inventory"] - summary["current_inventory"]
    ).clip(lower=0)
    summary["inventory_status"] = np.select(
        [
            summary["current_inventory"] < summary["predicted_demand"],
            summary["current_inventory"] > summary["recommended_inventory"] * 1.5,
        ],
        ["Stockout risk", "Possible overstock"],
        default="Balanced",
    )

    rounded_columns = [
        "predicted_demand",
        "avg_daily_demand",
        "safety_stock",
        "recommended_inventory",
        "recommended_order_qty",
    ]
    summary[rounded_columns] = summary[rounded_columns].round(2)
    return summary.sort_values("recommended_order_qty", ascending=False)


def _safe_mape(actual: pd.Series, predicted: np.ndarray) -> float:
    actual_values = np.asarray(actual)
    mask = actual_values != 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((actual_values[mask] - predicted[mask]) / actual_values[mask])) * 100)
