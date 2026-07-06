# Retail Demand Forecasting System

This project currently covers the Python and SQL portion of a Retail Demand Forecasting System:

- Data cleaning and feature preparation
- Exploratory data analysis
- SQL database creation and SQL summary outputs
- Five visualization charts saved as PNG files
- Streamlit dashboard for interactive analysis
- Machine learning model comparison for retail demand forecasting
- Next-day and next-month inventory requirement recommendations
- GenAI Inventory Assistant for RAG-based inventory recommendations and business summaries

The GenAI Inventory Assistant retrieves business context and live dataset summaries, then can generate answers with the Groq API. A local fallback answer is also available when no API key is provided.

## Project Structure

```text
retail_store.csv              Raw dataset
requirements.txt              Python dependencies
src/
  data_cleaning.py            Cleans raw data and creates SQLite database
  eda_visualization.py        Creates EDA summaries and chart image files
  ml_forecasting.py           Trains and compares forecasting ML models
  rag_chatbot.py              Retrieves retail context and generates chatbot answers
  sql_analysis.py             Runs SQL analysis queries into CSV outputs
streamlit_app/
  app.py                      Streamlit dashboard with ML forecasting and GenAI Inventory Assistant tabs
data/
  cleaned/retail_store_cleaned.csv
  database/retail_store.db
outputs/
  charts/                     Five visualization PNG files
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the data pipeline:

```bash
python src/data_cleaning.py
python src/eda_visualization.py
python src/sql_analysis.py
```

Start the dashboard:

```bash
streamlit run streamlit_app/app.py
```

## Machine Learning

The Streamlit dashboard includes an `ML Forecasting` tab with two ML tasks.

The sidebar contains ML controls below the region and store filters:

- ML Problem Type: `Regression` or `Classification`
- Select ML Model
- Test Data %
- Max Training Rows
- Forecast Horizon
- Safety Stock %

The project uses five suitable classroom model families:

- Linear Regression for sales forecasting / Logistic Regression for inventory-risk classification
- Decision Tree
- Random Forest
- Gradient Boosting
- AdaBoost

These are the top five choices for this project from the supervised-learning list because retail demand needs interpretable baselines plus stronger tree/boosting models for nonlinear sales, seasonality, promotion, product, and region patterns. The dashboard includes a `Max Training Rows` control so classroom experiments run quickly while still showing reproducible model comparisons.

Regression predicts future `units_sold` for sales demand forecasting.

Regression metrics:

- MAE
- RMSE
- R2 Score
- MAPE %
- Accuracy % based on forecast error

The model with the lowest RMSE is marked as the best regression model for future prediction. In this project, that regression winner is the best model to use for next-day and next-month sales forecasting. You can also manually choose a model and generate:

- Next-day sales demand forecast
- Next-month sales demand forecast
- Recommended inventory level
- Recommended order quantity
- Stockout/overstock status

Classification predicts `inventory_risk` labels.

Classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score

The Streamlit app shows a metrics comparison table for all five classification models and a confusion matrix table for the selected model. It displays both the highest-accuracy model and the best overall classification model by F1 Score. F1 Score is recommended for this problem because stockout and overstock risk classes can be more important than raw accuracy alone.

## GenAI Inventory Assistant

The Streamlit dashboard includes a `GenAI Inventory Assistant` tab. It retrieves relevant context from:

- Inventory policy
- Supplier lead-time guidance
- Promotion planning notes
- Holiday and seasonality context
- Current filtered sales, product, inventory, and regional summaries

The chatbot can generate:

- Inventory recommendations
- Restocking suggestions
- Sales summaries
- Product insights
- Overstock and stockout explanations
- Holiday and promotion planning advice

Groq API setup:

1. Open `src/rag_chatbot.py`.
2. Paste your key here:

```python
GROQ_API_KEY = "your_groq_api_key_here"
```

You can also paste the key directly in the Streamlit `Groq API Key` field.

To keep token usage low, the chatbot:

- Retrieves only 3 context items by default
- Sends compact, truncated context to Groq
- Uses short prompts
- Limits answers to 160 tokens by default
- Lets you lower or raise `Max Answer Tokens` in Streamlit

## Current Deliverables

- Cleaned dataset: `data/cleaned/retail_store_cleaned.csv`
- SQLite database: `data/database/retail_store.db`
- Chart outputs: `outputs/charts/`
- Streamlit dashboard: `streamlit_app/app.py`
- ML forecasting module: `src/ml_forecasting.py`
