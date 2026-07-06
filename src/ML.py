# ============================================================
# ML.py
# Retail Demand Forecasting - Supervised Learning Module
#
# This file adds Machine Learning to the project:
# 1. Regression: Predict units_sold
# 2. Classification: Predict inventory risk
# 3. Concept charts: best-fit line, model comparison,
#    threshold testing, confusion matrix
# 4. MLflow tracking for full experiment traceability
#    (params, metrics, charts, model artifacts, run lineage)
# ============================================================

from pathlib import Path
import sqlite3
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

import mlflow
import mlflow.sklearn

# Shared schema and helpers live in ml_forecasting.py (the module the
# Streamlit app trains from) so the two pipelines cannot drift apart.
from data_cleaning import DATABASE_PATH as DB_PATH
from ml_forecasting import (
    CLASSIFICATION_ONLY_LEAKAGE_COLUMNS,
    LEAKAGE_COLUMNS,
    add_inventory_risk_target,
    chronological_split,
)

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CLEANED_CSV = ROOT / "data" / "cleaned" / "retail_store_cleaned.csv"

MODEL_DIR = ROOT / "models"
CHART_DIR = ROOT / "outputs" / "ml_charts"
RESULT_DIR = ROOT / "outputs" / "ml_results"

# MLflow files are kept separate from the retail database.
# retail.db stores business data.
# mlflow/mlflow.db stores ML experiment tracking metadata.
MLFLOW_DIR = ROOT / "mlflow"
MLFLOW_DB_PATH = MLFLOW_DIR / "mlflow.db"
MLRUNS_DIR = MLFLOW_DIR / "mlruns"

MODEL_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MLFLOW_DIR.mkdir(exist_ok=True)
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1b. MLFLOW SETUP
# ------------------------------------------------------------
# Every run, metric, parameter, chart and model in this script
# is logged to a local MLflow tracking store so the whole
# experiment is reproducible and inspectable later.
#
# A SQLite backend is used (rather than the plain "file:" store)
# because the plain filesystem store is in maintenance mode in
# current MLflow versions and no longer receives new features.
#
# To browse results in the UI, run from the project root:
#     mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
#
# and open http://127.0.0.1:5000

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH}")
mlflow.set_experiment("retail-demand-forecasting")


def log_model_params(model):
    """
    Logs a model's hyperparameters to the active MLflow run.

    Only simple, serializable values (str/int/float/bool/None)
    are logged as MLflow params -- everything else is skipped.
    """
    params = model.get_params()
    safe_params = {
        key: value
        for key, value in params.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }
    mlflow.log_params(safe_params)


def log_artifacts(paths):
    """Logs a list of files (charts/csv/txt) as MLflow artifacts."""
    for path in paths:
        if Path(path).exists():
            mlflow.log_artifact(str(path))


# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

def load_data():
    """
    Loads cleaned retail data.

    First it tries SQLite database.
    If database is not available, it loads cleaned CSV.
    """

    if DB_PATH.exists():
        print("Loading data from SQLite database...")
        with sqlite3.connect(DB_PATH) as conn:
            df = pd.read_sql_query("SELECT * FROM retail_sales", conn)

    elif CLEANED_CSV.exists():
        print("Loading data from cleaned CSV...")
        df = pd.read_csv(CLEANED_CSV)

    else:
        raise FileNotFoundError("Cleaned CSV or database not found.")

    df["date"] = pd.to_datetime(df["date"])
    return df


# ------------------------------------------------------------
# 3. CREATE CLASSIFICATION TARGET
# ------------------------------------------------------------

def create_inventory_risk_target(df):
    """
    Creates classification labels.

    Regression target:
        units_sold

    Classification target:
        inventory_risk

    inventory_risk has 3 classes:
        Stockout Risk
        Overstock Risk
        Normal
    """

    df = add_inventory_risk_target(df)

    # Binary column only for threshold concept learning
    df["stockout_binary"] = np.where(df["stockout_risk"] == "High", 1, 0)

    return df


# ------------------------------------------------------------
# 4. REGRESSION CONCEPT: BEST-FIT LINE
# ------------------------------------------------------------

def regression_best_fit_line_demo(df):
    """
    Beginner concept:
    A regression line predicts a number.

    Formula:
        predicted_units_sold = slope * demand_forecast + intercept

    The code manually tries different slopes/intercepts.
    Then Linear Regression finds the real best-fit line automatically.

    Tracked in MLflow as a nested run: "regression_best_fit_line_concept".
    """

    with mlflow.start_run(run_name="regression_best_fit_line_concept", nested=True):

        demo_df = df[["demand_forecast", "units_sold"]].dropna()

        X = demo_df["demand_forecast"].values
        y = demo_df["units_sold"].values

        slopes = [-1, 0, 0.5, 1, 1.5, 2]
        intercepts = [-50, 0, 25, 50, 100]

        trial_results = []

        for slope in slopes:
            for intercept in intercepts:
                predictions = slope * X + intercept
                rmse = np.sqrt(np.mean((y - predictions) ** 2))

                trial_results.append({
                    "slope": slope,
                    "intercept": intercept,
                    "RMSE": round(rmse, 2)
                })

        trial_df = pd.DataFrame(trial_results).sort_values("RMSE")
        trial_path = RESULT_DIR / "regression_best_fit_trial_error.csv"
        trial_df.to_csv(trial_path, index=False)

        # Actual Linear Regression best-fit line
        model = LinearRegression()
        model.fit(X.reshape(-1, 1), y)

        best_slope = model.coef_[0]
        best_intercept = model.intercept_

        predicted_line = model.predict(X.reshape(-1, 1))

        result = {
            "best_slope": round(best_slope, 4),
            "best_intercept": round(best_intercept, 4),
            "MAE": round(mean_absolute_error(y, predicted_line), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y, predicted_line)), 2),
            "R2 Score": round(r2_score(y, predicted_line), 4)
        }

        result_path = RESULT_DIR / "regression_best_fit_result.csv"
        pd.Series(result).to_csv(result_path)

        # Chart: best-fit line
        chart_path = CHART_DIR / "01_regression_best_fit_line.png"
        plt.figure(figsize=(9, 5))
        plt.scatter(X, y, alpha=0.3, label="Actual Data")
        plt.plot(X, predicted_line, linewidth=3, label="Best-Fit Line")
        plt.title("Regression Concept: Best-Fit Line")
        plt.xlabel("Demand Forecast")
        plt.ylabel("Units Sold")
        plt.legend()
        plt.tight_layout()
        plt.savefig(chart_path, dpi=160)
        plt.close()

        # --- MLflow logging ---
        mlflow.log_param("manual_slopes_tried", str(slopes))
        mlflow.log_param("manual_intercepts_tried", str(intercepts))
        mlflow.log_metric("best_slope", float(best_slope))
        mlflow.log_metric("best_intercept", float(best_intercept))
        mlflow.log_metric("MAE", result["MAE"])
        mlflow.log_metric("RMSE", result["RMSE"])
        mlflow.log_metric("R2", result["R2 Score"])
        log_artifacts([trial_path, result_path, chart_path])
        mlflow.sklearn.log_model(model, name="best_fit_line_model")

    return trial_df.head(10), result


# ------------------------------------------------------------
# 5. FEATURE PREPARATION
# ------------------------------------------------------------

def build_features(df, target_column, extra_leakage=()):
    """
    ML needs:
        X = input features
        y = target/output

    We remove leakage columns.

    Leakage means columns that already contain the answer.
    Example:
        net_revenue = units_sold * price

    If we use net_revenue to predict units_sold,
    the model is cheating.
    """

    leakage_columns = LEAKAGE_COLUMNS | {"stockout_binary"} | set(extra_leakage)

    feature_columns = [
        col for col in df.columns
        if col not in leakage_columns and col != "date"
    ]

    X = df[feature_columns]
    y = df[target_column]

    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("number", StandardScaler(), numeric_features),
        ]
    )

    return X, y, preprocessor


# ------------------------------------------------------------
# 6. REGRESSION MODEL TRAINING
# ------------------------------------------------------------

def train_regression_models(df):
    """
    Regression predicts a number.

    Here target is:
        units_sold

    Models:
        Linear Regression
        Random Forest Regressor
        Gradient Boosting Regressor

    Tracked in MLflow as a nested run: "regression_model_training",
    with one child run per model so each model's params/metrics/
    artifact are individually comparable in the MLflow UI.
    """

    X, y, preprocessor = build_features(df, "units_sold")

    train_df, test_df = chronological_split(df, test_size=0.2)
    X_train, X_test = X.loc[train_df.index], X.loc[test_df.index]
    y_train, y_test = y.loc[train_df.index], y.loc[test_df.index]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            random_state=42
        )
    }

    results = []
    best_model = None
    best_name = None
    best_rmse = float("inf")
    best_predictions = None

    with mlflow.start_run(run_name="regression_model_training", nested=True):
        mlflow.log_param("target", "units_sold")
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("n_train_rows", len(X_train))
        mlflow.log_param("n_test_rows", len(X_test))

        for name, model in models.items():
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            with mlflow.start_run(run_name=name, nested=True):
                pipeline.fit(X_train, y_train)
                predictions = pipeline.predict(X_test)

                mae = mean_absolute_error(y_test, predictions)
                rmse = np.sqrt(mean_squared_error(y_test, predictions))
                r2 = r2_score(y_test, predictions)

                results.append({
                    "model": name,
                    "MAE": round(mae, 2),
                    "RMSE": round(rmse, 2),
                    "R2 Score": round(r2, 4)
                })

                mlflow.log_param("model_type", name)
                log_model_params(model)
                mlflow.log_metric("MAE", mae)
                mlflow.log_metric("RMSE", rmse)
                mlflow.log_metric("R2", r2)
                mlflow.sklearn.log_model(pipeline, name="model")

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = pipeline
                    best_name = name
                    best_predictions = predictions

        results_df = pd.DataFrame(results)
        comparison_path = RESULT_DIR / "regression_model_comparison.csv"
        results_df.to_csv(comparison_path, index=False)

        joblib.dump(best_model, MODEL_DIR / "best_regression_model.pkl")

        predictions_df = X_test.copy()
        predictions_df["actual_units_sold"] = y_test.values
        predictions_df["predicted_units_sold"] = np.round(best_predictions).astype(int)
        predictions_path = RESULT_DIR / "regression_predictions.csv"
        predictions_df.to_csv(predictions_path, index=False)

        # Chart: model comparison
        chart1_path = CHART_DIR / "02_regression_model_comparison.png"
        plt.figure(figsize=(9, 5))
        plt.bar(results_df["model"], results_df["RMSE"])
        plt.title("Regression Model Comparison - RMSE")
        plt.xlabel("Model")
        plt.ylabel("RMSE")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(chart1_path, dpi=160)
        plt.close()

        # Chart: actual vs predicted
        chart2_path = CHART_DIR / "03_regression_actual_vs_predicted.png"
        plt.figure(figsize=(8, 5))
        plt.scatter(y_test, best_predictions, alpha=0.4)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linewidth=3)
        plt.title(f"Actual vs Predicted Units Sold - {best_name}")
        plt.xlabel("Actual Units Sold")
        plt.ylabel("Predicted Units Sold")
        plt.tight_layout()
        plt.savefig(chart2_path, dpi=160)
        plt.close()

        # --- MLflow logging (parent run summary) ---
        mlflow.log_param("best_model", best_name)
        mlflow.log_metric("best_RMSE", best_rmse)
        log_artifacts([comparison_path, predictions_path, chart1_path, chart2_path])
        mlflow.sklearn.log_model(best_model, name="best_model")
        mlflow.set_tag("best_model", best_name)

    return results_df, best_name


# ------------------------------------------------------------
# 7. CLASSIFICATION THRESHOLD DEMO
# ------------------------------------------------------------

def classification_threshold_demo(df):
    """
    Classification predicts a category.

    Logistic Regression first predicts probability.

    Example:
        Probability of stockout = 0.72

    Threshold converts probability into class.

    If threshold = 0.50:
        0.72 >= 0.50 means stockout risk = Yes

    If threshold = 0.80:
        0.72 < 0.80 means stockout risk = No

    Tracked in MLflow as a nested run: "classification_threshold_concept".
    """

    X, y, preprocessor = build_features(
        df,
        "stockout_binary",
        extra_leakage=CLASSIFICATION_ONLY_LEAKAGE_COLUMNS,
    )

    train_df, test_df = chronological_split(df, test_size=0.2)
    X_train, X_test = X.loc[train_df.index], X.loc[test_df.index]
    y_train, y_test = y.loc[train_df.index], y.loc[test_df.index]

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    with mlflow.start_run(run_name="classification_threshold_concept", nested=True):
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

        threshold_results = []

        for threshold in thresholds:
            predictions = np.where(probabilities >= threshold, 1, 0)

            threshold_results.append({
                "threshold": threshold,
                "accuracy": round(accuracy_score(y_test, predictions), 4),
                "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
                "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
                "f1_score": round(f1_score(y_test, predictions, zero_division=0), 4),
            })

        threshold_df = pd.DataFrame(threshold_results)
        threshold_path = RESULT_DIR / "classification_threshold_trials.csv"
        threshold_df.to_csv(threshold_path, index=False)

        best_threshold = threshold_df.sort_values("f1_score", ascending=False).iloc[0]

        # Chart: threshold vs F1 score
        chart_path = CHART_DIR / "04_classification_threshold_trial.png"
        plt.figure(figsize=(8, 5))
        plt.plot(threshold_df["threshold"], threshold_df["f1_score"], marker="o")
        plt.title("Classification Concept: Threshold vs F1 Score")
        plt.xlabel("Threshold")
        plt.ylabel("F1 Score")
        plt.tight_layout()
        plt.savefig(chart_path, dpi=160)
        plt.close()

        # --- MLflow logging ---
        mlflow.log_param("thresholds_tested", str(thresholds))
        mlflow.log_metric("best_threshold", float(best_threshold["threshold"]))
        mlflow.log_metric("best_f1_score", float(best_threshold["f1_score"]))
        mlflow.log_metric("best_threshold_accuracy", float(best_threshold["accuracy"]))
        mlflow.log_metric("best_threshold_precision", float(best_threshold["precision"]))
        mlflow.log_metric("best_threshold_recall", float(best_threshold["recall"]))
        log_artifacts([threshold_path, chart_path])
        mlflow.sklearn.log_model(model, name="logistic_model")

    return threshold_df, best_threshold


# ------------------------------------------------------------
# 8. CLASSIFICATION MODEL TRAINING
# ------------------------------------------------------------

def train_classification_models(df):
    """
    Classification predicts labels.

    Target:
        inventory_risk

    Classes:
        Stockout Risk
        Overstock Risk
        Normal

    Tracked in MLflow as a nested run: "classification_model_training",
    with one child run per model.
    """

    X, y, preprocessor = build_features(
        df,
        "inventory_risk",
        extra_leakage=CLASSIFICATION_ONLY_LEAKAGE_COLUMNS,
    )

    train_df, test_df = chronological_split(df, test_size=0.2)
    X_train, X_test = X.loc[train_df.index], X.loc[test_df.index]
    y_train, y_test = y.loc[train_df.index], y.loc[test_df.index]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            random_state=42
        )
    }

    results = []
    best_model = None
    best_name = None
    best_f1 = -1
    best_predictions = None

    with mlflow.start_run(run_name="classification_model_training", nested=True):
        mlflow.log_param("target", "inventory_risk")
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("n_train_rows", len(X_train))
        mlflow.log_param("n_test_rows", len(X_test))

        for name, model in models.items():
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            with mlflow.start_run(run_name=name, nested=True):
                pipeline.fit(X_train, y_train)
                predictions = pipeline.predict(X_test)

                accuracy = accuracy_score(y_test, predictions)
                precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
                recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
                f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

                results.append({
                    "model": name,
                    "Accuracy": round(accuracy, 4),
                    "Precision": round(precision, 4),
                    "Recall": round(recall, 4),
                    "F1 Score": round(f1, 4)
                })

                mlflow.log_param("model_type", name)
                log_model_params(model)
                mlflow.log_metric("Accuracy", accuracy)
                mlflow.log_metric("Precision", precision)
                mlflow.log_metric("Recall", recall)
                mlflow.log_metric("F1_Score", f1)
                mlflow.sklearn.log_model(pipeline, name="model")

                if f1 > best_f1:
                    best_f1 = f1
                    best_model = pipeline
                    best_name = name
                    best_predictions = predictions

        results_df = pd.DataFrame(results)
        comparison_path = RESULT_DIR / "classification_model_comparison.csv"
        results_df.to_csv(comparison_path, index=False)

        joblib.dump(best_model, MODEL_DIR / "best_classification_model.pkl")

        predictions_df = X_test.copy()
        predictions_df["actual_inventory_risk"] = y_test.values
        predictions_df["predicted_inventory_risk"] = best_predictions
        predictions_path = RESULT_DIR / "classification_predictions.csv"
        predictions_df.to_csv(predictions_path, index=False)

        report = classification_report(y_test, best_predictions, zero_division=0)
        report_path = RESULT_DIR / "classification_report.txt"
        with open(report_path, "w") as file:
            file.write(report)

        # Chart: classification model comparison
        chart1_path = CHART_DIR / "05_classification_model_comparison.png"
        plt.figure(figsize=(9, 5))
        plt.bar(results_df["model"], results_df["F1 Score"])
        plt.title("Classification Model Comparison - F1 Score")
        plt.xlabel("Model")
        plt.ylabel("F1 Score")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(chart1_path, dpi=160)
        plt.close()

        # Chart: confusion matrix
        cm = confusion_matrix(y_test, best_predictions, labels=best_model.classes_)
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=best_model.classes_
        )

        chart2_path = CHART_DIR / "06_classification_confusion_matrix.png"
        fig, ax = plt.subplots(figsize=(8, 6))
        display.plot(ax=ax, xticks_rotation=30)
        plt.title(f"Confusion Matrix - {best_name}")
        plt.tight_layout()
        plt.savefig(chart2_path, dpi=160)
        plt.close()

        # --- MLflow logging (parent run summary) ---
        mlflow.log_param("best_model", best_name)
        mlflow.log_metric("best_F1_Score", best_f1)
        log_artifacts([comparison_path, predictions_path, report_path, chart1_path, chart2_path])
        mlflow.sklearn.log_model(best_model, name="best_model")
        mlflow.set_tag("best_model", best_name)

    return results_df, best_name


# ------------------------------------------------------------
# 9. MAIN PROGRAM
# ------------------------------------------------------------

def main():
    df = load_data()
    df = create_inventory_risk_target(df)

    print("\n====================================")
    print("SUPERVISED MACHINE LEARNING STARTED")
    print("====================================")

    with mlflow.start_run(run_name="retail_supervised_ml_pipeline") as run:
        mlflow.set_tag("project", "retail-demand-forecasting")
        mlflow.log_param("n_rows", len(df))
        mlflow.log_param("n_columns", df.shape[1])
        mlflow.log_param("date_min", str(df["date"].min().date()))
        mlflow.log_param("date_max", str(df["date"].max().date()))

        print("\n1. Regression Best-Fit Line Concept")
        trial_lines, best_line = regression_best_fit_line_demo(df)
        print("\nTop 10 Manual Trial Lines:")
        print(trial_lines)
        print("\nAutomatic Best-Fit Line:")
        print(best_line)

        print("\n2. Regression Model Training")
        regression_results, best_regression = train_regression_models(df)
        print(regression_results)
        print(f"Best Regression Model: {best_regression}")

        print("\n3. Classification Threshold Concept")
        threshold_results, best_threshold = classification_threshold_demo(df)
        print(threshold_results)
        print("\nBest Threshold:")
        print(best_threshold)

        print("\n4. Classification Model Training")
        classification_results, best_classification = train_classification_models(df)
        print(classification_results)
        print(f"Best Classification Model: {best_classification}")

        mlflow.set_tag("best_regression_model", best_regression)
        mlflow.set_tag("best_classification_model", best_classification)

        print(f"\nMLflow run ID: {run.info.run_id}")
        print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
        print("View results with: mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db")

    print("\n====================================")
    print("SUPERVISED MACHINE LEARNING COMPLETED")
    print("====================================")

    print("\nCharts saved in:")
    print(CHART_DIR)

    print("\nResults saved in:")
    print(RESULT_DIR)

    print("\nModels saved in:")
    print(MODEL_DIR)

    print("\nMLflow tracking data saved in:")
    print(MLFLOW_DB_PATH)
    print("(model/artifact files saved in:", MLRUNS_DIR, ")")


if __name__ == "__main__":
    main()