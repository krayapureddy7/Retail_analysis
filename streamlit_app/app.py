from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = ROOT_DIR / "data" / "cleaned" / "retail_store_cleaned.csv"
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from ml_forecasting import (
    CLASSIFICATION_MODEL_OPTIONS,
    CLASSIFICATION_MODEL_FACTORIES,
    REGRESSION_MODEL_OPTIONS,
    REGRESSION_MODEL_FACTORIES,
    forecast_inventory,
    run_classification_experiment,
    run_forecast_experiment,
)
from rag_chatbot import (
    DEFAULT_GROQ_MODEL,
    GROQ_API_KEY,
    answer_question,
    build_ml_results_documents,
    build_rag_documents,
    test_groq_connection,
)

# --- Vector RAG (semantic) --------------------------------------------------
try:
    from vector_rag.pipeline import VectorRAGPipeline, PipelineResult
    _VECTOR_RAG_AVAILABLE = True
except ImportError:
    _VECTOR_RAG_AVAILABLE = False


st.set_page_config(
    page_title="Retail Demand Forecasting System",
    page_icon="📦",
    layout="wide",
)


# ---------------- GLOBAL THEME ----------------

# One shared color system so every chart in the app reads as one design.
CHART_SEQUENCE = [
    "#2563EB", "#F59E0B", "#10B981", "#EF4444",
    "#8B5CF6", "#EC4899", "#14B8A6", "#F97316",
]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = CHART_SEQUENCE
px.defaults.color_continuous_scale = "Blues"

ASSISTANT_AVATAR = "✨"
USER_AVATAR = "🧑‍💼"

SECTION_OPTIONS = [
    "📈 Sales Trends",
    "🏷️ Product Performance",
    "⚠️ Inventory Risk",
    "🗓️ Seasonality & Holidays",
    "🌍 Regional Trends",
    "🤖 ML Forecasting",
    "✨ GenAI Assistant",
    "🧠 Semantic RAG",
]

st.markdown(
    """
    <style>
      /* ---- App shell ---- */
      .block-container { padding-top: 2.2rem; max-width: 1400px; }
      section[data-testid="stSidebar"] { background: #0f172a; }
      section[data-testid="stSidebar"] * { color: #e2e8f0; }
      section[data-testid="stSidebar"] h1,
      section[data-testid="stSidebar"] h2,
      section[data-testid="stSidebar"] h3 { color: #ffffff; }

      /* ---- Hero header ---- */
      .app-hero {
        background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 55%, #0ea5e9 100%);
        border-radius: 18px;
        padding: 26px 32px;
        color: #ffffff;
        box-shadow: 0 12px 30px rgba(37, 99, 235, 0.25);
        margin-bottom: 22px;
      }
      .app-hero h1 { font-size: 1.9rem; font-weight: 800; margin: 0 0 6px 0; color:#fff; }
      .app-hero p  { font-size: 0.98rem; opacity: 0.92; margin: 0; max-width: 900px; }

      /* ---- KPI metric cards ---- */
      div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        transition: transform .12s ease, box-shadow .12s ease;
      }
      div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.10);
      }
      div[data-testid="stMetricLabel"] p {
        font-size: 0.8rem; font-weight: 600; color: #64748b;
        text-transform: uppercase; letter-spacing: .04em;
      }
      div[data-testid="stMetricValue"] { font-weight: 800; color: #0f172a; }

      /* ---- Section nav (segmented control) ---- */
      .st-key-selected_section div[role="radiogroup"],
      .st-key-selected_section [data-baseweb="button-group"] {
        gap: 6px;
        flex-wrap: wrap;
      }
      .st-key-selected_section button {
        background: #f1f5f9 !important;
        border-radius: 10px !important;
        padding: 10px 18px !important;
        font-weight: 600 !important;
        border: none !important;
      }
      .st-key-selected_section button[aria-checked="true"],
      .st-key-selected_section button[aria-pressed="true"] {
        background: #2563eb !important;
        color: #ffffff !important;
      }

      /* ---- Chat window (Claude-style) ---- */
      .chat-header {
        display: flex; align-items: center; gap: 12px;
        background: linear-gradient(120deg, #111827 0%, #1f2937 100%);
        color: #f9fafb; padding: 14px 18px;
        border-radius: 14px 14px 0 0; margin-bottom: -8px;
      }
      .chat-header .avatar {
        width: 34px; height: 34px; border-radius: 9px;
        background: #c96442; color: #fff; font-size: 1.1rem;
        display: flex; align-items: center; justify-content: center; font-weight: 700;
      }
      .chat-header .title { font-weight: 700; font-size: 1.02rem; line-height: 1.1; }
      .chat-header .subtitle { font-size: 0.78rem; opacity: 0.7; }
      .status-pill {
        margin-left: auto; font-size: 0.74rem; font-weight: 600;
        padding: 4px 12px; border-radius: 999px;
      }
      .status-live { background: rgba(16,185,129,.18); color: #34d399; }
      .status-local { background: rgba(148,163,184,.18); color: #cbd5e1; }

      /* Chat bubbles */
      div[data-testid="stChatMessage"] {
        background: transparent;
        padding: 6px 2px;
      }
      div[data-testid="stChatMessageContent"] {
        border-radius: 14px;
        padding: 12px 16px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["date"])
    return df


df = load_data()

# Cheap cache key for the expensive cached computations below: keying on this
# instead of the dataframe itself avoids hashing all 73k rows on every rerun
# (the dataframe arguments are underscore-prefixed so Streamlit skips them).
DATA_VERSION = (CLEANED_DATA_PATH.stat().st_mtime_ns, len(df))

# src/ML.py's offline result files only change when someone manually reruns it.
# This mtime-based version tuple is recomputed on every script rerun (it's plain
# top-level code, not cached), so if the files change, the cache below misses and
# picks up fresh numbers on the very next chat interaction -- no stale-forever risk.
ML_RESULTS_DIR = ROOT_DIR / "outputs" / "ml_results"
ML_RESULT_FILENAMES = (
    "regression_model_comparison.csv",
    "regression_best_fit_result.csv",
    "classification_model_comparison.csv",
    "classification_threshold_trials.csv",
    "classification_report.txt",
)


def _ml_results_version(result_dir: Path) -> tuple:
    return tuple(
        (name, (result_dir / name).stat().st_mtime_ns)
        for name in ML_RESULT_FILENAMES
        if (result_dir / name).exists()
    )


ML_RESULTS_VERSION = _ml_results_version(ML_RESULTS_DIR)


st.markdown(
    """
    <div class="app-hero">
      <h1>📦 Retail Demand Forecasting System</h1>
      <p>Interactive analysis of sales trends, product performance, inventory risk,
      seasonality, and regional trends &mdash; with machine-learning forecasting and a
      GenAI inventory assistant.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------- SECTION NAV ----------------
# Computed before the sidebar (and everything else) so both the sidebar and the
# section body below reference this single already-resolved value -- never a
# session_state guess about what the widget "should" return.

selected_section = st.segmented_control(
    "Dashboard Section",
    SECTION_OPTIONS,
    selection_mode="single",
    default=SECTION_OPTIONS[0],
    required=True,
    label_visibility="collapsed",
    key="selected_section",
)


# ---------------- SIDEBAR: FILTERS + ML + ASSISTANT ----------------

with st.sidebar:
    is_genai_section = selected_section in {"✨ GenAI Assistant", "🧠 Semantic RAG"}

    if not is_genai_section:
        st.header("🎛️ Dashboard Filters")

        date_range = st.date_input(
            "Date Range",
            value=(df["date"].min().date(), df["date"].max().date()),
            min_value=df["date"].min().date(),
            max_value=df["date"].max().date(),
            key="filter_date_range",
        )

        categories = st.multiselect(
            "Product Category",
            sorted(df["category"].unique()),
            default=sorted(df["category"].unique()),
            key="filter_categories",
        )

        regions = st.multiselect(
            "Region",
            sorted(df["region"].unique()),
            default=sorted(df["region"].unique()),
            key="filter_regions",
        )

        stores = st.multiselect(
            "Store",
            sorted(df["store_id"].unique()),
            default=sorted(df["store_id"].unique()),
            key="filter_stores",
        )

        st.divider()
        st.header("🤖 ML Model Controls")

        ml_task = st.selectbox(
            "ML Problem Type",
            ["Regression", "Classification"],
            help=(
                "Regression predicts numeric future sales demand. "
                "Classification predicts inventory risk classes."
            ),
        )

        model_options = (
            REGRESSION_MODEL_OPTIONS
            if ml_task == "Regression"
            else CLASSIFICATION_MODEL_OPTIONS
        )

        selected_ml_model = st.selectbox(
            "Select ML Model",
            model_options,
        )

        test_size = st.slider(
            "Test Data %",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
        )

        max_training_rows = st.slider(
            "Max Training Rows",
            min_value=min(3000, len(df)),
            max_value=len(df),
            value=min(15000, len(df)),
            step=1000,
            help="Use fewer rows for faster Streamlit experiments; increase for a fuller comparison.",
        )

        if ml_task == "Regression":
            forecast_horizon = st.selectbox(
                "Forecast Horizon",
                ["Next Day", "Next Month"],
            )

            safety_stock_percent = st.slider(
                "Safety Stock %",
                min_value=0,
                max_value=100,
                value=20,
                step=5,
            )

            max_forecast_items = st.number_input(
                "Max Forecast Items",
                min_value=10,
                max_value=500,
                value=100,
                step=10,
            )
    elif selected_section == "✨ GenAI Assistant":
        st.header("✨ GenAI Assistant")
        st.caption("Settings for the Inventory Assistant chat section.")

        use_groq = st.toggle(
            "Use Groq API",
            value=True,
            help="If off or no key is provided, the app uses the local fallback answer.",
        )

        groq_api_key = st.text_input(
            "Groq API Key",
            value=GROQ_API_KEY,
            type="password",
            help="Paste your Groq API key, or set GROQ_API_KEY in src/rag_chatbot.py.",
        )

        if st.button("🔌 Test Connection", use_container_width=True):
            success, message = test_groq_connection(groq_api_key.strip(), model=DEFAULT_GROQ_MODEL)
            st.session_state["groq_test_result"] = {"success": success, "message": message}

        test_result = st.session_state.get("groq_test_result")
        if test_result:
            if test_result["success"]:
                st.success(test_result["message"])
            else:
                st.error(test_result["message"])

        with st.expander("Advanced content settings", expanded=False):
            groq_model = st.text_input(
                "Groq Model",
                value=DEFAULT_GROQ_MODEL,
            )

            top_k_context = st.slider(
                "Retrieved Context Items",
                min_value=3,
                max_value=5,
                value=3,
                step=1,
                help="Lower values send less context to Groq and reduce token usage.",
            )

            max_answer_tokens = st.slider(
                "Max Answer Tokens",
                min_value=80,
                max_value=300,
                value=160,
                step=20,
                help="Lower token limits keep Groq usage smaller and answers shorter.",
            )

    elif selected_section == "🧠 Semantic RAG":
        st.header("🧠 Semantic RAG")
        st.caption("FAISS + Sentence Transformers — versioned semantic retrieval.")

        vrag_api_key = st.text_input(
            "Groq API Key",
            value=GROQ_API_KEY,
            type="password",
            key="vrag_groq_api_key",
            help="Paste your Groq API key for AI-powered answers.",
        )

        if st.button("🔌 Test Groq", key="vrag_test_btn", use_container_width=True):
            if "vrag_pipeline" in st.session_state and st.session_state.vrag_pipeline is not None:
                ok, msg = st.session_state.vrag_pipeline.test_groq_connection(vrag_api_key.strip())
                st.session_state["vrag_test_result"] = {"success": ok, "message": msg}

        vrag_test = st.session_state.get("vrag_test_result")
        if vrag_test:
            if vrag_test["success"]:
                st.success(vrag_test["message"])
            else:
                st.error(vrag_test["message"])

        with st.expander("Advanced settings", expanded=False):
            vrag_model = st.text_input(
                "Groq Model",
                value="llama-3.1-8b-instant",
                key="vrag_model",
            )
            vrag_top_k = st.slider(
                "Top-K Chunks",
                min_value=1, max_value=10, value=5, step=1,
                key="vrag_top_k",
                help="Number of semantic chunks to retrieve per question.",
            )
            vrag_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.0, max_value=1.0, value=0.0, step=0.05,
                key="vrag_threshold",
                help="Minimum cosine similarity to include a chunk (0 = all results).",
            )
            vrag_max_tokens = st.slider(
                "Max Answer Tokens",
                min_value=80, max_value=400, value=200, step=20,
                key="vrag_max_tokens",
            )

        if st.button("🔄 Rebuild Index", key="vrag_rebuild_btn", use_container_width=True):
            st.session_state.pop("vrag_pipeline", None)
            st.session_state["vrag_force_rebuild"] = True
            st.rerun()

        # Ensure TF-IDF variables always exist (used in the GenAI section body)
        use_groq = False
        groq_api_key = GROQ_API_KEY
        groq_model = DEFAULT_GROQ_MODEL
        top_k_context = 3
        max_answer_tokens = 160

    else:
        # Fallback defaults so variables exist when GenAI section is not active
        use_groq = False
        groq_api_key = GROQ_API_KEY
        groq_model = DEFAULT_GROQ_MODEL
        top_k_context = 3
        max_answer_tokens = 160


default_date_range = (df["date"].min().date(), df["date"].max().date())
default_categories = sorted(df["category"].unique())
default_regions = sorted(df["region"].unique())
default_stores = sorted(df["store_id"].unique())

active_date_range = st.session_state.get("filter_date_range", default_date_range)
active_categories = st.session_state.get("filter_categories", default_categories)
active_regions = st.session_state.get("filter_regions", default_regions)
active_stores = st.session_state.get("filter_stores", default_stores)

if len(active_date_range) == 2:
    start_date = pd.to_datetime(active_date_range[0])
    end_date = pd.to_datetime(active_date_range[1])
else:
    start_date = df["date"].min()
    end_date = df["date"].max()


filtered = df[
    (df["date"].between(start_date, end_date))
    & (df["category"].isin(active_categories))
    & (df["region"].isin(active_regions))
    & (df["store_id"].isin(active_stores))
].copy()

FILTER_KEY = (
    str(start_date.date()),
    str(end_date.date()),
    tuple(active_categories),
    tuple(active_regions),
    tuple(active_stores),
)

if filtered.empty:
    st.warning(
        "No data for the selected filters. Adjust the date range or reselect "
        "categories, regions, and stores in the sidebar."
    )
    st.stop()


# ---------------- KPI SECTION ----------------

total_revenue = filtered["sales_revenue"].sum()
total_units = filtered["units_sold"].sum()
avg_inventory = filtered["inventory_level"].mean()
stockout_count = (filtered["stockout_risk"] == "High").sum()
overstock_count = (filtered["overstock_risk"] == "High").sum()

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

kpi1.metric("Total Revenue", f"${total_revenue:,.0f}", border=True)
kpi2.metric("Units Sold", f"{total_units:,.0f}", border=True)
kpi3.metric("Avg Inventory", f"{avg_inventory:,.1f}", border=True)
kpi4.metric("Stockout Risk", f"{stockout_count:,}", border=True)
kpi5.metric("Overstock Risk", f"{overstock_count:,}", border=True)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_rag_documents(filter_key, data_version, _df, _filtered):
    # The RAG documents only depend on the filter selection and the dataset,
    # so rebuild the full-dataframe aggregations once per filter state instead
    # of on every chat message.
    return build_rag_documents(_df, _filtered)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_ml_results_documents(ml_results_version):
    return build_ml_results_documents()


def render_context_sources(contexts):
    """Show retrieved RAG context in a compact popover, like source citations."""
    with st.popover(f"📚 {len(contexts)} sources", use_container_width=False):
        context_rows = [
            {
                "Title": context.title,
                "Source Type": context.source_type,
                "Relevance Score": round(context.score, 4),
                "Context": context.content,
            }
            for context in contexts
        ]
        st.dataframe(
            pd.DataFrame(context_rows),
            use_container_width=True,
            hide_index=True,
        )


# ---------------- SECTION: SALES TRENDS ----------------

if selected_section == "📈 Sales Trends":
    st.subheader("Sales Trends")

    monthly_sales = (
        filtered.groupby(pd.Grouper(key="date", freq="MS"))
        .agg(
            total_units_sold=("units_sold", "sum"),
            total_revenue=("sales_revenue", "sum")
        )
        .reset_index()
    )

    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.line(
            monthly_sales,
            x="date",
            y="total_units_sold",
            markers=True,
            title="Monthly Units Sold Trend",
            labels={
                "date": "Month",
                "total_units_sold": "Units Sold"
            }
        ),
        use_container_width=True
    )

    col2.plotly_chart(
        px.line(
            monthly_sales,
            x="date",
            y="total_revenue",
            markers=True,
            title="Monthly Revenue Trend",
            labels={
                "date": "Month",
                "total_revenue": "Revenue"
            }
        ),
        use_container_width=True
    )


# ---------------- SECTION: PRODUCT PERFORMANCE ----------------

elif selected_section == "🏷️ Product Performance":
    st.subheader("Product Performance")

    category_performance = (
        filtered.groupby("category", as_index=False)
        .agg(
            total_units_sold=("units_sold", "sum"),
            total_revenue=("sales_revenue", "sum"),
            avg_price=("price", "mean")
        )
        .sort_values("total_revenue", ascending=False)
    )

    top_products = (
        filtered.groupby(["product_id", "category"], as_index=False)
        .agg(
            total_units_sold=("units_sold", "sum"),
            total_revenue=("sales_revenue", "sum")
        )
        .sort_values("total_units_sold", ascending=False)
        .head(20)
    )

    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.bar(
            category_performance,
            x="total_revenue",
            y="category",
            orientation="h",
            title="Revenue by Product Category",
            labels={
                "total_revenue": "Revenue",
                "category": "Category"
            }
        ),
        use_container_width=True
    )

    col2.plotly_chart(
        px.bar(
            top_products,
            x="product_id",
            y="total_units_sold",
            color="category",
            title="Top 20 Products by Units Sold",
            labels={
                "product_id": "Product ID",
                "total_units_sold": "Units Sold",
                "category": "Category"
            }
        ),
        use_container_width=True
    )


# ---------------- SECTION: INVENTORY RISK ----------------

elif selected_section == "⚠️ Inventory Risk":
    st.subheader("Inventory Risk and Forecasting Readiness")

    stockout_by_category = (
        filtered.groupby("category", as_index=False)
        .agg(
            total_records=("stockout_risk", "count"),
            high_stockout_records=("stockout_risk", lambda x: (x == "High").sum())
        )
    )

    stockout_by_category["stockout_risk_rate"] = (
        stockout_by_category["high_stockout_records"]
        / stockout_by_category["total_records"]
        * 100
    )

    stockout_by_category = stockout_by_category.sort_values(
        "stockout_risk_rate",
        ascending=False
    )

    inventory_by_category = (
        filtered.groupby("category", as_index=False)
        .agg(
            avg_inventory=("inventory_level", "mean"),
            avg_demand_forecast=("demand_forecast", "mean"),
            avg_inventory_gap=("inventory_gap", "mean")
        )
    )

    monthly_inventory_gap = (
        filtered.groupby(pd.Grouper(key="date", freq="MS"))
        .agg(avg_inventory_gap=("inventory_gap", "mean"))
        .reset_index()
    )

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

    corr_data = filtered[numeric_columns].corr()

    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.bar(
            stockout_by_category,
            x="stockout_risk_rate",
            y="category",
            orientation="h",
            text="high_stockout_records",
            title="Stockout Risk Rate by Product Category",
            labels={
                "stockout_risk_rate": "Stockout Risk Rate (%)",
                "category": "Product Category",
                "high_stockout_records": "High Risk Records"
            }
        ),
        use_container_width=True
    )

    col2.plotly_chart(
        px.scatter(
            inventory_by_category,
            x="avg_inventory",
            y="avg_demand_forecast",
            size="avg_inventory_gap",
            color="category",
            hover_name="category",
            title="Inventory vs Demand Forecast by Category",
            labels={
                "avg_inventory": "Average Inventory",
                "avg_demand_forecast": "Average Demand Forecast",
                "avg_inventory_gap": "Average Inventory Gap",
                "category": "Product Category"
            }
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.box(
            filtered,
            x="category",
            y="units_sold",
            color="category",
            title="Units Sold Distribution by Product Category",
            labels={
                "category": "Product Category",
                "units_sold": "Units Sold"
            }
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.line(
            monthly_inventory_gap,
            x="date",
            y="avg_inventory_gap",
            markers=True,
            title="Average Inventory Gap Trend Over Time",
            labels={
                "date": "Month",
                "avg_inventory_gap": "Average Inventory Gap"
            }
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.imshow(
            corr_data,
            text_auto=True,
            aspect="auto",
            title="Inventory and Sales Correlation Heatmap"
        ),
        use_container_width=True
    )

    st.dataframe(
        stockout_by_category[
            [
                "category",
                "total_records",
                "high_stockout_records",
                "stockout_risk_rate"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ---------------- SECTION: SEASONALITY & HOLIDAYS ----------------

elif selected_section == "🗓️ Seasonality & Holidays":
    st.subheader("Seasonality and Holiday/Promotion Impact")

    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    ]

    monthly_pattern = (
        filtered.groupby("month_name", as_index=False)
        .agg(total_units_sold=("units_sold", "sum"))
    )
    monthly_pattern["month_name"] = pd.Categorical(
        monthly_pattern["month_name"], categories=month_order, ordered=True
    )
    monthly_pattern = monthly_pattern.sort_values("month_name")

    weekday_pattern = (
        filtered.groupby("day_of_week", as_index=False)
        .agg(total_units_sold=("units_sold", "sum"))
    )
    weekday_pattern["day_of_week"] = pd.Categorical(
        weekday_pattern["day_of_week"], categories=weekday_order, ordered=True
    )
    weekday_pattern = weekday_pattern.sort_values("day_of_week")

    holiday_impact = (
        filtered.groupby("holiday_promotion", as_index=False)
        .agg(
            total_units_sold=("units_sold", "sum"),
            total_revenue=("sales_revenue", "sum")
        )
    )

    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.bar(
            monthly_pattern,
            x="month_name",
            y="total_units_sold",
            color="total_units_sold",
            title="Sales by Month",
            labels={
                "month_name": "Month",
                "total_units_sold": "Units Sold"
            }
        ),
        use_container_width=True
    )

    col2.plotly_chart(
        px.bar(
            weekday_pattern,
            x="day_of_week",
            y="total_units_sold",
            color="total_units_sold",
            title="Sales by Day of Week",
            labels={
                "day_of_week": "Day of Week",
                "total_units_sold": "Units Sold"
            }
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.bar(
            holiday_impact,
            x="holiday_promotion",
            y="total_units_sold",
            color="holiday_promotion",
            title="Holiday/Promotion Impact on Units Sold",
            labels={
                "holiday_promotion": "Holiday/Promotion",
                "total_units_sold": "Units Sold"
            }
        ),
        use_container_width=True
    )


# ---------------- SECTION: REGIONAL TRENDS ----------------

elif selected_section == "🌍 Regional Trends":
    st.subheader("Regional Sales and Inventory Trends")

    region_performance = (
        filtered.groupby("region", as_index=False)
        .agg(
            total_units_sold=("units_sold", "sum"),
            total_revenue=("sales_revenue", "sum"),
            avg_inventory=("inventory_level", "mean"),
            stockout_risk_records=("stockout_risk", lambda x: (x == "High").sum()),
            overstock_risk_records=("overstock_risk", lambda x: (x == "High").sum())
        )
        .sort_values("total_revenue", ascending=False)
    )

    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.bar(
            region_performance,
            x="region",
            y="total_revenue",
            title="Revenue by Region",
            labels={
                "region": "Region",
                "total_revenue": "Revenue"
            }
        ),
        use_container_width=True
    )

    col2.plotly_chart(
        px.bar(
            region_performance,
            x="region",
            y="total_units_sold",
            title="Units Sold by Region",
            labels={
                "region": "Region",
                "total_units_sold": "Units Sold"
            }
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.bar(
            region_performance,
            x="region",
            y=["stockout_risk_records", "overstock_risk_records"],
            barmode="group",
            title="Stockout vs Overstock Risk by Region",
            labels={
                "region": "Region",
                "value": "Risk Records",
                "variable": "Risk Type"
            }
        ),
        use_container_width=True
    )


# ---------------- SECTION: ML FORECASTING ----------------

elif selected_section == "🤖 ML Forecasting":
    st.subheader("Machine Learning Forecasting")

    st.caption(
        "Use the sidebar controls to select the prediction type and ML model."
    )

    if ml_task == "Regression":
        @st.cache_resource(show_spinner=False, max_entries=4)
        def train_cached_model_experiment(
            data_version,
            model_names,
            cached_test_size,
            cached_max_rows,
            _data,
        ):
            return run_forecast_experiment(
                _data,
                selected_models=list(model_names),
                test_size=cached_test_size,
                max_rows=cached_max_rows,
            )

        with st.spinner("Training five sales forecasting models..."):
            experiment = train_cached_model_experiment(
                DATA_VERSION,
                tuple(REGRESSION_MODEL_FACTORIES.keys()),
                test_size / 100,
                int(max_training_rows),
                _data=df,
            )

        chosen_model = experiment.models[selected_ml_model]
        best_row = experiment.metrics.iloc[0]
        horizon_days = 1 if forecast_horizon == "Next Day" else 30

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Best Future Prediction Model", experiment.best_model_name, border=True)
        metric2.metric("Best RMSE", f"{best_row['RMSE']:,.2f}", border=True)
        metric3.metric("Selected Model", selected_ml_model, border=True)
        st.caption(f"Experiment trained and tested on {experiment.training_rows:,} rows.")

        st.info(
            f"For future sales prediction, **{experiment.best_model_name}** is best in this experiment "
            f"because it has the lowest RMSE ({best_row['RMSE']:,.2f}) and MAE ({best_row['MAE']:,.2f})."
        )

        st.subheader("Regression Model Comparison")
        st.caption(
            "Regression predicts numeric demand (`units_sold`). Lower MAE/RMSE is better, "
            "higher R2 and Accuracy % are better."
        )
        st.dataframe(
            experiment.metrics,
            use_container_width=True,
            hide_index=True,
        )

        st.plotly_chart(
            px.bar(
                experiment.metrics,
                x="Model",
                y=["MAE", "RMSE"],
                barmode="group",
                title="Sales Forecasting Error Comparison",
                labels={"value": "Error", "variable": "Metric"},
            ),
            use_container_width=True,
        )

        pred_cols = [
            "store_id",
            "product_id",
            "category",
            "region",
            "actual_units_sold",
            f"{selected_ml_model} Prediction",
        ]
        available_pred_cols = [
            column
            for column in pred_cols
            if column in experiment.test_predictions.columns
        ]

        st.subheader("Selected Model Predictions")
        st.dataframe(
            experiment.test_predictions[available_pred_cols].head(100),
            use_container_width=True,
            hide_index=True,
        )

        @st.cache_data(show_spinner=False, max_entries=32)
        def cached_forecast_inventory(
            filter_key,
            data_version,
            model_name,
            cached_test_size,
            cached_max_rows,
            cached_horizon_days,
            cached_safety_stock,
            cached_max_items,
            _data,
            _model,
            _feature_columns,
        ):
            return forecast_inventory(
                _data,
                _model,
                _feature_columns,
                horizon_days=cached_horizon_days,
                safety_stock_percent=cached_safety_stock,
                max_items=cached_max_items,
            )

        demand_forecast = cached_forecast_inventory(
            FILTER_KEY,
            DATA_VERSION,
            selected_ml_model,
            test_size / 100,
            int(max_training_rows),
            horizon_days,
            safety_stock_percent,
            int(max_forecast_items),
            _data=filtered,
            _model=chosen_model,
            _feature_columns=experiment.feature_columns,
        )

        st.subheader(f"{forecast_horizon} Inventory Recommendation")
        if demand_forecast.empty:
            st.info("No inventory recommendations available for the current selection.")
        else:
            st.dataframe(
                demand_forecast,
                use_container_width=True,
                hide_index=True,
            )

            st.plotly_chart(
                px.bar(
                    demand_forecast.head(20),
                    x="product_id",
                    y="recommended_order_qty",
                    color="inventory_status",
                    title=f"Top {forecast_horizon} Restocking Suggestions",
                    labels={
                        "product_id": "Product",
                        "recommended_order_qty": "Recommended Order Qty",
                    },
                ),
                use_container_width=True,
            )
    else:
        @st.cache_resource(show_spinner=False, max_entries=4)
        def train_cached_classification_experiment(
            data_version,
            model_names,
            cached_test_size,
            cached_max_rows,
            _data,
        ):
            return run_classification_experiment(
                _data,
                selected_models=list(model_names),
                test_size=cached_test_size,
                max_rows=cached_max_rows,
            )

        with st.spinner("Training five inventory-risk classification models..."):
            experiment = train_cached_classification_experiment(
                DATA_VERSION,
                tuple(CLASSIFICATION_MODEL_FACTORIES.keys()),
                test_size / 100,
                int(max_training_rows),
                _data=df,
            )

        best_row = experiment.metrics.iloc[0]
        best_accuracy_row = experiment.metrics.sort_values(
            ["Accuracy", "F1 Score"],
            ascending=[False, False],
        ).iloc[0]
        selected_prediction_col = f"{selected_ml_model} Prediction"

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Best Classification Model", experiment.best_model_name, border=True)
        metric2.metric(
            "Highest Accuracy Model",
            f"{best_accuracy_row['Model']} ({best_accuracy_row['Accuracy']:.4f})",
            border=True,
        )
        metric3.metric("Selected Model", selected_ml_model, border=True)
        st.caption(f"Experiment trained and tested on {experiment.training_rows:,} rows.")

        st.info(
            f"For inventory risk classification, **{experiment.best_model_name}** is best in this experiment "
            f"because it has the strongest F1 score ({best_row['F1 Score']:.4f}) "
            f"with accuracy of {best_row['Accuracy']:.4f}. The highest raw accuracy is "
            f"**{best_accuracy_row['Model']}** at {best_accuracy_row['Accuracy']:.4f}."
        )

        classification_metrics_table = experiment.metrics[
            ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
        ].copy()

        st.subheader("Metrics Table: Accuracy, Precision, Recall, F1 Score")
        st.caption(
            "Classification predicts `Normal`, `Stockout Risk`, or `Overstock Risk`. "
            "Accuracy, precision, recall, and F1 score are calculated from the confusion matrix."
        )
        st.dataframe(
            classification_metrics_table,
            use_container_width=True,
            hide_index=True,
        )

        st.plotly_chart(
            px.bar(
                classification_metrics_table,
                x="Model",
                y=["Accuracy", "Precision", "Recall", "F1 Score"],
                barmode="group",
                title="Inventory Risk Classification Metrics",
                labels={"value": "Score", "variable": "Metric"},
            ),
            use_container_width=True,
        )

        confusion_table = pd.crosstab(
            experiment.test_predictions["actual_inventory_risk"],
            experiment.test_predictions[selected_prediction_col],
            rownames=["Actual"],
            colnames=["Predicted"],
        )

        st.subheader(f"Confusion Matrix Table - {selected_ml_model}")
        st.dataframe(confusion_table, use_container_width=True)

        pred_cols = [
            "store_id",
            "product_id",
            "category",
            "region",
            "actual_inventory_risk",
            selected_prediction_col,
        ]
        available_pred_cols = [
            column
            for column in pred_cols
            if column in experiment.test_predictions.columns
        ]

        st.subheader("Selected Model Prediction Sample")
        st.dataframe(
            experiment.test_predictions[available_pred_cols].head(150),
            use_container_width=True,
            hide_index=True,
        )


# ---------------- SECTION: GENAI INVENTORY ASSISTANT ----------------

elif selected_section == "✨ GenAI Assistant":
    if "inventory_chat_messages" not in st.session_state:
        st.session_state.inventory_chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi 👋 I'm your **Inventory Assistant**. Ask me about stockouts, overstock, "
                    "sales summaries, product performance, holidays, regions, or restocking suggestions."
                ),
                "contexts": [],
            }
        ]

    # ---- Chat window header (Claude-style) ----
    mode_live = bool(use_groq and groq_api_key.strip())
    if mode_live:
        pill = f'<span class="status-pill status-live">● Groq · {groq_model}</span>'
    else:
        pill = '<span class="status-pill status-local">● Local mode</span>'

    st.markdown(
        f"""
        <div class="chat-header">
          <div class="avatar">✨</div>
          <div>
            <div class="title">Inventory Assistant</div>
            <div class="subtitle">Retrieval-augmented answers over your filtered retail data</div>
          </div>
          {pill}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Scrollable conversation area ----
    chat_window = st.container(height=440, border=True)
    with chat_window:
        for message in st.session_state.inventory_chat_messages:
            avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("contexts"):
                    render_context_sources(message["contexts"])

    # ---- Quick-prompt chips + clear ----
    quick_prompts = [
        "What should I restock?",
        "How can we reduce overstock?",
        "Summarize sales performance",
        "Which region needs attention?",
    ]
    chip_cols = st.columns(len(quick_prompts) + 1)
    for chip_col, prompt_text in zip(chip_cols[:-1], quick_prompts):
        if chip_col.button(prompt_text, use_container_width=True):
            st.session_state.pending_prompt = prompt_text
            st.rerun()
    if chip_cols[-1].button("🗑️ Clear", use_container_width=True):
        st.session_state.inventory_chat_messages = [
            {
                "role": "assistant",
                "content": "Chat cleared. Ask me a new inventory question.",
                "contexts": [],
            }
        ]
        st.rerun()

    # ---- Input (from chat box or a quick-prompt chip) ----
    typed_question = st.chat_input("Ask an inventory question...")
    user_question = st.session_state.pop("pending_prompt", None) or typed_question

    if user_question:
        chat_history_for_model = [
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.inventory_chat_messages
            if message["role"] in {"user", "assistant"}
        ]

        st.session_state.inventory_chat_messages.append(
            {"role": "user", "content": user_question, "contexts": []}
        )

        with st.spinner("Thinking with retrieved inventory context..."):
            rag_answer, retrieved_contexts = answer_question(
                user_question,
                df,
                filtered,
                chat_history=chat_history_for_model,
                top_k=top_k_context,
                use_groq=use_groq,
                api_key=groq_api_key,
                model=groq_model,
                max_tokens=max_answer_tokens,
                documents=(
                    cached_rag_documents(FILTER_KEY, DATA_VERSION, df, filtered)
                    + cached_ml_results_documents(ML_RESULTS_VERSION)
                ),
            )

        st.session_state.inventory_chat_messages.append(
            {
                "role": "assistant",
                "content": rag_answer,
                "contexts": retrieved_contexts,
            }
        )
        st.rerun()


# ---------------- SECTION: SEMANTIC RAG ----------------

elif selected_section == "🧠 Semantic RAG":
    if not _VECTOR_RAG_AVAILABLE:
        st.error(
            "**vector_rag package not available.** "
            "Install dependencies with: `pip install faiss-cpu sentence-transformers`"
        )
        st.stop()

    # ---- Load / build pipeline (cached in session_state) -------------------
    if "vrag_pipeline" not in st.session_state or st.session_state.vrag_pipeline is None:
        with st.spinner(
            "🔍 Initializing Semantic RAG… "
            "(first run downloads the embedding model ~33 MB)"
        ):
            try:
                st.session_state.vrag_pipeline = VectorRAGPipeline()
                st.session_state.pop("vrag_force_rebuild", None)
            except Exception as exc:
                st.error(f"Failed to initialize Semantic RAG: {exc}")
                st.stop()

    pipeline: VectorRAGPipeline = st.session_state.vrag_pipeline

    # ---- Read sidebar values (defined in sidebar block above) ---------------
    _vrag_api_key  = st.session_state.get("vrag_groq_api_key", GROQ_API_KEY)
    _vrag_model    = st.session_state.get("vrag_model", "llama-3.1-8b-instant")
    _vrag_top_k    = st.session_state.get("vrag_top_k", 5)
    _vrag_threshold = st.session_state.get("vrag_threshold", 0.0)
    _vrag_max_tokens = st.session_state.get("vrag_max_tokens", 200)

    # ---- Version badge + manifest info -------------------------------------
    manifest = pipeline.version_manager.get_manifest(pipeline.version)
    v_col1, v_col2, v_col3, v_col4 = st.columns(4)
    v_col1.metric("Index Version", pipeline.version, border=True)
    v_col2.metric("Documents", manifest.get("documents", "—"), border=True)
    v_col3.metric("Chunks", manifest.get("chunks", "—"), border=True)
    v_col4.metric(
        "Embedding Model",
        manifest.get("embedding_model", "—").split("/")[-1],
        border=True,
    )
    if pipeline.was_rebuilt:
        st.success("✅ New index built from knowledge base.")
    else:
        st.info("⚡ Loaded existing FAISS index from cache — no rebuild needed.")

    # ---- Chat window header ------------------------------------------------
    st.markdown(
        """
        <div class="chat-header">
          <div class="avatar">🧠</div>
          <div>
            <div class="title">Semantic RAG Assistant</div>
            <div class="subtitle">FAISS · Sentence Transformers · Versioned vector index</div>
          </div>
          <span class="status-pill status-live">● Semantic Search</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Init chat history -------------------------------------------------
    if "vrag_chat_messages" not in st.session_state:
        st.session_state.vrag_chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi 👋 I'm your **Semantic RAG Assistant** powered by FAISS vector search. "
                    "I retrieve answers from the knowledge base using semantic similarity — "
                    "not keyword matching. Ask me about inventory policy, stockouts, overstock, "
                    "suppliers, promotions, holidays, or forecasting best practices."
                ),
                "chunks": [],
            }
        ]

    # ---- Scrollable chat window --------------------------------------------
    vrag_chat_window = st.container(height=440, border=True)
    with vrag_chat_window:
        for msg in st.session_state.vrag_chat_messages:
            avatar = ASSISTANT_AVATAR if msg["role"] == "assistant" else USER_AVATAR
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("chunks"):
                    with st.popover(
                        f"📚 {len(msg['chunks'])} semantic sources",
                        use_container_width=False,
                    ):
                        import pandas as _pd
                        chunk_rows = [
                            {
                                "Rank": i + 1,
                                "Score": round(c["score"], 4),
                                "Source": c["source"],
                                "Chunk ID": c["chunk_id"],
                                "Text": c["text"][:200] + "…" if len(c["text"]) > 200 else c["text"],
                            }
                            for i, c in enumerate(msg["chunks"])
                        ]
                        st.dataframe(
                            _pd.DataFrame(chunk_rows),
                            use_container_width=True,
                            hide_index=True,
                        )

    # ---- Quick-prompt chips ------------------------------------------------
    vrag_prompts = [
        "What is the stockout safety stock policy?",
        "How should I plan for Black Friday?",
        "What are supplier lead times?",
        "Explain the ABC classification system",
    ]
    vchip_cols = st.columns(len(vrag_prompts) + 1)
    for vcol, vprompt in zip(vchip_cols[:-1], vrag_prompts):
        if vcol.button(vprompt, use_container_width=True, key=f"vchip_{vprompt[:20]}"):
            st.session_state.vrag_pending_prompt = vprompt
            st.rerun()
    if vchip_cols[-1].button("🗑️ Clear", use_container_width=True, key="vrag_clear"):
        st.session_state.vrag_chat_messages = [
            {
                "role": "assistant",
                "content": "Chat cleared. Ask a new question about inventory or retail operations.",
                "chunks": [],
            }
        ]
        st.rerun()

    # ---- Input -------------------------------------------------------------
    vrag_typed = st.chat_input("Ask a semantic inventory question…", key="vrag_chat_input")
    vrag_question = st.session_state.pop("vrag_pending_prompt", None) or vrag_typed

    if vrag_question:
        vrag_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.vrag_chat_messages
            if m["role"] in {"user", "assistant"}
        ]
        st.session_state.vrag_chat_messages.append(
            {"role": "user", "content": vrag_question, "chunks": []}
        )

        with st.spinner("🔍 Searching vectors and generating answer…"):
            try:
                vrag_result: PipelineResult = pipeline.ask(
                    question=vrag_question,
                    api_key=_vrag_api_key,
                    chat_history=vrag_history,
                    top_k=_vrag_top_k,
                    threshold=_vrag_threshold,
                    model=_vrag_model,
                    max_tokens=_vrag_max_tokens,
                )
                serialized_chunks = [
                    {
                        "text":     c.text,
                        "score":    c.score,
                        "source":   c.source,
                        "chunk_id": c.chunk_id,
                    }
                    for c in vrag_result.chunks
                ]
                st.session_state.vrag_chat_messages.append(
                    {
                        "role":    "assistant",
                        "content": vrag_result.answer,
                        "chunks":  serialized_chunks,
                    }
                )
            except Exception as exc:
                st.session_state.vrag_chat_messages.append(
                    {
                        "role":    "assistant",
                        "content": f"⚠️ Error: {exc}",
                        "chunks":  [],
                    }
                )
        st.rerun()


# ---------------- DATA PREVIEW ----------------

st.divider()
st.subheader("Filtered Cleaned Data")

st.dataframe(filtered.head(1000), use_container_width=True, hide_index=True)

st.download_button(
    "Download Filtered CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_retail_data.csv",
    mime="text/csv"
)
