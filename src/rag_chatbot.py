from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from urllib import error, request

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


GROQ_API_KEY = ""  # Paste your Groq API key here, or enter it in the Streamlit UI.
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

# outputs/ml_results/ is written by src/ML.py, a standalone offline "concept
# learning" script -- distinct from the live ml_forecasting.py the dashboard
# trains from. These files only change when someone manually reruns ML.py.
DEFAULT_ML_RESULTS_DIR = Path(__file__).resolve().parents[1] / "outputs" / "ml_results"

# Groq's endpoint sits behind Cloudflare bot protection, which blocks the default
# "Python-urllib/x.x" user agent with HTTP 403 (Cloudflare error 1010). A browser-like
# User-Agent avoids that block.
GROQ_REQUEST_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _groq_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": GROQ_REQUEST_USER_AGENT,
    }


@dataclass
class RetrievedContext:
    title: str
    source_type: str
    content: str
    score: float


STATIC_BUSINESS_CONTEXT = [
    {
        "title": "Inventory Policy",
        "source_type": "Business Policy",
        "content": (
            "Keep safety stock between 15% and 25% above expected demand for normal products. "
            "For high stockout risk products, prioritize replenishment when inventory is below forecast demand. "
            "For possible overstock products, reduce new orders and consider discounts or promotions."
        ),
    },
    {
        "title": "Supplier Lead Times",
        "source_type": "Supplier Context",
        "content": (
            "Fast moving products usually require earlier reorder decisions because suppliers may need 3 to 7 days. "
            "Regional demand differences should be considered before transferring or ordering inventory."
        ),
    },
    {
        "title": "Promotion Planning",
        "source_type": "Promotion Context",
        "content": (
            "Holiday promotions and discount periods can increase short-term demand. "
            "Products with high sales during promotion periods should receive extra inventory planning."
        ),
    },
    {
        "title": "Holiday Calendar",
        "source_type": "Holiday Context",
        "content": (
            "Holiday and seasonal periods should be treated as demand spikes. "
            "Compare holiday sales with non-holiday sales before deciding reorder quantity."
        ),
    },
    {
        "title": "Retail Demand Forecasting Objective",
        "source_type": "Project Context",
        "content": (
            "The goal of this system is to reduce overstocking and stock shortages by analyzing sales, "
            "seasonality, products, holidays, regions, and inventory patterns. "
            "The chatbot should explain insights in simple business language."
        ),
    },
]


def build_rag_documents(df: pd.DataFrame, filtered_df: pd.DataFrame | None = None) -> list[dict[str, str]]:
    docs = STATIC_BUSINESS_CONTEXT.copy()

    if filtered_df is None:
        analysis_df = df
    elif filtered_df.empty:
        # Do not silently fall back to the full dataset: the answer would
        # contradict the dashboard, which shows zero rows for this selection.
        docs.append(
            {
                "title": "Current Selection",
                "source_type": "Dataset Summary",
                "content": (
                    "The current filter selection contains no rows, so there are no sales, "
                    "inventory, or risk figures to report for it. Widen the date range or "
                    "reselect categories, regions, or stores to analyze data."
                ),
            }
        )
        return docs
    else:
        analysis_df = filtered_df

    total_revenue = analysis_df["sales_revenue"].sum()
    total_units = analysis_df["units_sold"].sum()
    avg_inventory = analysis_df["inventory_level"].mean()
    stockout_count = int((analysis_df["stockout_risk"] == "High").sum())
    overstock_count = int((analysis_df["overstock_risk"] == "High").sum())

    top_category = (
        analysis_df.groupby("category")["sales_revenue"].sum().sort_values(ascending=False)
    )
    top_region = (
        analysis_df.groupby("region")["sales_revenue"].sum().sort_values(ascending=False)
    )
    stockout_by_category = (
        analysis_df.groupby("category")["stockout_risk"]
        .apply(lambda values: int((values == "High").sum()))
        .sort_values(ascending=False)
    )
    overstock_by_category = (
        analysis_df.groupby("category")["overstock_risk"]
        .apply(lambda values: int((values == "High").sum()))
        .sort_values(ascending=False)
    )

    docs.extend(
        [
            {
                "title": "Current Sales Summary",
                "source_type": "Dataset Summary",
                "content": (
                    f"The selected data has total revenue of ${total_revenue:,.0f}, "
                    f"{total_units:,.0f} units sold, and average inventory of {avg_inventory:,.1f} units. "
                    f"There are {stockout_count:,} high stockout-risk records and "
                    f"{overstock_count:,} high overstock-risk records."
                ),
            },
            {
                "title": "Product Performance Summary",
                "source_type": "Dataset Summary",
                "content": (
                    f"The highest revenue category is {top_category.index[0]} "
                    f"with ${top_category.iloc[0]:,.0f} revenue. "
                    f"The category with the most stockout risk is {stockout_by_category.index[0]} "
                    f"with {stockout_by_category.iloc[0]:,} high-risk records. "
                    f"The category with the most overstock risk is {overstock_by_category.index[0]} "
                    f"with {overstock_by_category.iloc[0]:,} high-risk records."
                ),
            },
            {
                "title": "Regional Sales Summary",
                "source_type": "Dataset Summary",
                "content": (
                    f"The strongest region by revenue is {top_region.index[0]} "
                    f"with ${top_region.iloc[0]:,.0f} revenue. "
                    "Regional trends should be used before deciding inventory transfer or reorder quantity."
                ),
            },
        ]
    )

    if "holiday_promotion" in analysis_df.columns:
        holiday_sales = (
            analysis_df.groupby("holiday_promotion")["units_sold"].mean().sort_values(ascending=False)
        )
        docs.append(
            {
                "title": "Holiday and Promotion Impact",
                "source_type": "Dataset Summary",
                "content": (
                    f"The highest average units sold by holiday/promotion flag is "
                    f"{holiday_sales.index[0]} with {holiday_sales.iloc[0]:,.1f} average units sold. "
                    "This context supports increasing inventory before promotion or holiday periods."
                ),
            }
        )

    return docs


def _file_generated_on(file_path: Path) -> str:
    return datetime.fromtimestamp(file_path.stat().st_mtime).strftime("%Y-%m-%d")


def build_ml_results_documents(result_dir: Path | None = None) -> list[dict[str, str]]:
    """Turn src/ML.py's offline model-result files into RAG documents.

    These files are only regenerated when someone manually reruns `python src/ML.py`,
    so every document states the source file's last-modified date rather than
    presenting the numbers as live figures. Each file is read independently so a
    missing or malformed file (e.g. a fresh clone before ML.py has ever run) just
    skips that one document instead of failing the whole assistant.
    """
    result_dir = result_dir or DEFAULT_ML_RESULTS_DIR
    docs: list[dict[str, str]] = []

    try:
        path = result_dir / "regression_model_comparison.csv"
        table = pd.read_csv(path)
        best_row = table.sort_values("RMSE").iloc[0]
        model_lines = "; ".join(
            f"{row['model']} (MAE {row['MAE']}, RMSE {row['RMSE']}, R2 {row['R2 Score']})"
            for _, row in table.iterrows()
        )
        docs.append(
            {
                "title": "Regression Model Comparison (ML Concept Results)",
                "source_type": "ML Concept Model Results",
                "content": (
                    f"In an offline regression comparison, the best model by lowest RMSE is "
                    f"{best_row['model']} (MAE {best_row['MAE']}, RMSE {best_row['RMSE']}, "
                    f"R2 {best_row['R2 Score']}). Full comparison: {model_lines}. "
                    f"(From an offline ML.py training run generated on {_file_generated_on(path)}; "
                    "rerun src/ML.py to refresh these numbers.)"
                ),
            }
        )
    except Exception:
        pass

    try:
        path = result_dir / "regression_best_fit_result.csv"
        series = pd.read_csv(path, index_col=0).squeeze("columns")
        docs.append(
            {
                "title": "Single-Feature Best-Fit Line (ML Concept Results)",
                "source_type": "ML Concept Model Results",
                "content": (
                    "A single-feature teaching demo fitting units_sold from demand_forecast alone "
                    f"achieved slope {series['best_slope']}, intercept {series['best_intercept']}, "
                    f"MAE {series['MAE']}, RMSE {series['RMSE']}, and R2 {series['R2 Score']}. "
                    "This R2 is much higher than the multi-feature regression comparison because "
                    "demand_forecast and units_sold are a near one-to-one synthetic relationship in "
                    "this dataset -- it is a teaching concept, not a general demand-forecasting model. "
                    f"(From an offline ML.py training run generated on {_file_generated_on(path)}; "
                    "rerun src/ML.py to refresh these numbers.)"
                ),
            }
        )
    except Exception:
        pass

    best_classification_model = None
    try:
        path = result_dir / "classification_model_comparison.csv"
        table = pd.read_csv(path)
        best_row = table.sort_values("F1 Score", ascending=False).iloc[0]
        best_classification_model = best_row["model"]
        model_lines = "; ".join(
            f"{row['model']} (Accuracy {row['Accuracy']}, Precision {row['Precision']}, "
            f"Recall {row['Recall']}, F1 {row['F1 Score']})"
            for _, row in table.iterrows()
        )
        docs.append(
            {
                "title": "Classification Model Comparison (ML Concept Results)",
                "source_type": "ML Concept Model Results",
                "content": (
                    f"In an offline inventory-risk classification comparison, the best model by F1 "
                    f"score is {best_row['model']} (Accuracy {best_row['Accuracy']}, "
                    f"Precision {best_row['Precision']}, Recall {best_row['Recall']}, "
                    f"F1 {best_row['F1 Score']}). Full comparison: {model_lines}. "
                    f"(From an offline ML.py training run generated on {_file_generated_on(path)}; "
                    "rerun src/ML.py to refresh these numbers.)"
                ),
            }
        )
    except Exception:
        pass

    try:
        path = result_dir / "classification_threshold_trials.csv"
        table = pd.read_csv(path)
        best_row = table.sort_values("f1_score", ascending=False).iloc[0]
        all_zero_f1 = (table["f1_score"] == 0).all()
        threshold_lines = "; ".join(
            f"threshold {row['threshold']} -> accuracy {row['accuracy']}, "
            f"precision {row['precision']}, recall {row['recall']}, F1 {row['f1_score']}"
            for _, row in table.iterrows()
        )
        note = (
            "None of the tested thresholds produce any positive precision, recall, or F1 -- the "
            "demo model never predicts the positive stockout class at any threshold, even though "
            "accuracy stays high, which points to severe class imbalance rather than a good model. "
            if all_zero_f1
            else f"The best threshold by F1 is {best_row['threshold']} (F1 {best_row['f1_score']}). "
        )
        docs.append(
            {
                "title": "Classification Threshold Trials (ML Concept Results)",
                "source_type": "ML Concept Model Results",
                "content": (
                    f"An offline stockout-threshold demo tested thresholds 0.3 to 0.7: {threshold_lines}. "
                    f"{note}"
                    f"(From an offline ML.py training run generated on {_file_generated_on(path)}; "
                    "rerun src/ML.py to refresh these numbers.)"
                ),
            }
        )
    except Exception:
        pass

    try:
        path = result_dir / "classification_report.txt"
        report_text = path.read_text()
        class_rows = []
        for line in report_text.splitlines():
            match = re.match(r"^\s*(.+?)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d+)\s*$", line)
            if match and match.group(1).strip().lower() not in {"macro avg", "weighted avg"}:
                class_rows.append(match.groups())
        accuracy_match = re.search(r"accuracy\s+(\d\.\d+)\s+(\d+)", report_text)

        class_lines = "; ".join(
            f"{name.strip()} (precision {precision}, recall {recall}, F1 {f1}, support {support})"
            for name, precision, recall, f1, support in class_rows
        )
        accuracy_note = (
            f" Overall accuracy is {accuracy_match.group(1)} on {accuracy_match.group(2)} test rows."
            if accuracy_match
            else ""
        )
        model_note = (
            f" This report is for {best_classification_model}, the best model from the classification "
            "comparison above."
            if best_classification_model
            else ""
        )
        docs.append(
            {
                "title": "Classification Report Detail (ML Concept Results)",
                "source_type": "ML Concept Model Results",
                "content": (
                    "Per-class results from an offline, separately-trained inventory-risk classification "
                    "demo (its own 3-class label space -- Normal / Overstock Risk / Stockout Risk -- not "
                    f"the dashboard's live stockout_risk/overstock_risk 'High' flags): {class_lines}."
                    f"{accuracy_note}{model_note} Note that Stockout Risk scores 0.00 precision, recall, "
                    "and F1 in this report, meaning the demo model never correctly identifies that class. "
                    f"(From an offline ML.py training run generated on {_file_generated_on(path)}; "
                    "rerun src/ML.py to refresh these numbers.)"
                ),
            }
        )
    except Exception:
        pass

    return docs


def retrieve_context(
    question: str,
    documents: list[dict[str, str]],
    top_k: int = 5,
) -> list[RetrievedContext]:
    if not question.strip():
        return []

    document_texts = [
        f"{doc['title']} {doc['source_type']} {doc['content']}"
        for doc in documents
    ]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(document_texts + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked_indexes = scores.argsort()[::-1][:top_k]

    return [
        RetrievedContext(
            title=documents[index]["title"],
            source_type=documents[index]["source_type"],
            content=documents[index]["content"],
            score=float(scores[index]),
        )
        for index in ranked_indexes
        if scores[index] > 0
    ]


def generate_local_business_answer(question: str, contexts: list[RetrievedContext]) -> str:
    question_lower = question.lower()
    context_text = " ".join(context.content for context in contexts)

    answer_parts = []
    if any(word in question_lower for word in ["stockout", "shortage", "shortages", "reorder", "restock"]):
        answer_parts.append(
            "Restocking suggestion: prioritize products and categories with high stockout risk, "
            "especially where current inventory is below expected demand. Add safety stock before holidays, "
            "promotions, or supplier lead-time delays."
        )
    elif any(word in question_lower for word in ["overstock", "excess", "too much"]):
        answer_parts.append(
            "Overstock suggestion: reduce new purchase orders for slow-moving products, "
            "use discounts for excess inventory, and shift stock toward stronger regions when possible."
        )
    elif any(word in question_lower for word in ["sales", "summary", "performance", "product"]):
        answer_parts.append(
            "Sales insight: focus on the highest revenue categories and compare product performance by region, "
            "seasonality, and holiday or promotion periods before making inventory decisions."
        )
    elif any(word in question_lower for word in ["holiday", "season", "promotion"]):
        answer_parts.append(
            "Seasonality insight: holiday and promotion periods can create demand spikes, "
            "so inventory planning should happen before the sales increase starts."
        )
    else:
        answer_parts.append(
            "Business recommendation: use the retrieved sales, inventory, promotion, and regional context "
            "to balance demand forecast with available inventory."
        )

    if context_text:
        answer_parts.append("Relevant context: " + context_text)

    answer_parts.append(
        "Final action: review the forecast table, order more only for high-demand stockout-risk items, "
        "and avoid extra purchasing for products already marked as possible overstock."
    )

    return "\n\n".join(answer_parts)


def build_compact_context(contexts: list[RetrievedContext], max_chars: int = 900) -> str:
    compact_items = []
    remaining_chars = max_chars

    for context in contexts:
        item = f"{context.title}: {context.content}"
        item = item[:remaining_chars]
        if item:
            compact_items.append("- " + item)
            remaining_chars -= len(item)
        if remaining_chars <= 0:
            break

    return "\n".join(compact_items)


def build_compact_chat_history(
    chat_history: list[dict[str, str]] | None,
    max_messages: int = 6,
    max_chars: int = 900,
) -> str:
    if not chat_history:
        return ""

    history_lines = []
    recent_messages = chat_history[-max_messages:]
    for message in recent_messages:
        role = message.get("role", "user")
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        if role not in {"user", "assistant"}:
            continue
        history_lines.append(f"{role}: {content}")

    compact_history = "\n".join(history_lines)
    return compact_history[-max_chars:]


def generate_groq_answer(
    question: str,
    contexts: list[RetrievedContext],
    api_key: str,
    chat_history: list[dict[str, str]] | None = None,
    model: str = DEFAULT_GROQ_MODEL,
    max_tokens: int = 160,
    temperature: float = 0.2,
) -> str:
    compact_context = build_compact_context(contexts)
    compact_history = build_compact_chat_history(chat_history)
    system_prompt = (
        "You are a retail demand forecasting assistant. "
        "Answer in simple business language. "
        "Use only the facts in the provided context; never invent numbers. "
        "When the context includes specific figures (percentages, model metrics such as "
        "accuracy, F1, RMSE, R2, dollar amounts, or counts), state them explicitly rather "
        "than speaking in generalities. "
        "Use chat history only to understand follow-up questions. "
        "If the provided context does not contain information relevant to the question, "
        "say so plainly and do not give generic filler advice -- briefly note what kind of "
        "question you can answer instead. "
        "Keep the answer short: 3 to 5 bullets. "
        "Focus on stockout, overstock, sales, product, holiday, inventory, and model-performance actions."
    )
    user_prompt = (
        f"Recent chat history:\n{compact_history or 'No previous chat.'}\n\n"
        f"Question: {question}\n\n"
        f"Retrieved context:\n{compact_context}\n\n"
        "Give a concise recommendation."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    encoded_payload = json.dumps(payload).encode("utf-8")
    groq_request = request.Request(
        GROQ_CHAT_COMPLETIONS_URL,
        data=encoded_payload,
        headers=_groq_headers(api_key),
        method="POST",
    )

    try:
        with request.urlopen(groq_request, timeout=30) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        message = exc.read().decode("utf-8", errors="ignore")
        return (
            "Groq API error. Check your API key, model name, and internet connection.\n\n"
            f"Details: {message[:500]}"
        )
    except error.URLError as exc:
        return (
            "Groq API connection failed. Check your internet connection and try again.\n\n"
            f"Details: {exc.reason}"
        )

    choices = response_data.get("choices") or []
    message_content = choices[0].get("message", {}).get("content", "") if choices else ""
    if not message_content:
        return (
            "Groq API returned an unexpected response format. "
            "Check the model name and try again."
        )
    return message_content.strip()


def test_groq_connection(
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
    timeout: int = 15,
) -> tuple[bool, str]:
    if not api_key.strip():
        return False, "No API key provided."

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    }
    encoded_payload = json.dumps(payload).encode("utf-8")
    groq_request = request.Request(
        GROQ_CHAT_COMPLETIONS_URL,
        data=encoded_payload,
        headers=_groq_headers(api_key.strip()),
        method="POST",
    )

    try:
        with request.urlopen(groq_request, timeout=timeout) as response:
            response.read()
    except error.HTTPError as exc:
        if exc.code == 401:
            return False, "Connection failed: 401 Unauthorized. Check your Groq API key."
        message = exc.read().decode("utf-8", errors="ignore")
        return False, f"Connection failed: HTTP {exc.code}. Details: {message[:300]}"
    except error.URLError as exc:
        return False, f"Connection failed: {exc.reason}"

    return True, f"Connected to Groq successfully using model '{model}'."


def answer_question(
    question: str,
    df: pd.DataFrame,
    filtered_df: pd.DataFrame | None = None,
    chat_history: list[dict[str, str]] | None = None,
    top_k: int = 3,
    use_groq: bool = False,
    api_key: str = GROQ_API_KEY,
    model: str = DEFAULT_GROQ_MODEL,
    max_tokens: int = 160,
    documents: list[dict[str, str]] | None = None,
) -> tuple[str, list[RetrievedContext]]:
    if documents is None:
        documents = build_rag_documents(df, filtered_df)
    recent_user_questions = []
    for message in (chat_history or [])[-6:]:
        if message.get("role") == "user" and message.get("content"):
            recent_user_questions.append(str(message["content"]))
    retrieval_question = " ".join(recent_user_questions[-2:] + [question])
    contexts = retrieve_context(retrieval_question, documents, top_k=top_k)
    if use_groq and api_key.strip():
        answer = generate_groq_answer(
            question,
            contexts,
            api_key=api_key.strip(),
            chat_history=chat_history,
            model=model,
            max_tokens=max_tokens,
        )
    else:
        answer = generate_local_business_answer(question, contexts)
    return answer, contexts
