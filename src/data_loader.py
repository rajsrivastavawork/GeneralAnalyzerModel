from __future__ import annotations
import pandas as pd


def load_uploaded_file(uploaded_file):
    """Load CSV, Excel, JSON, or Parquet file uploaded through Streamlit."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith(".json"):
        return pd.read_json(uploaded_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    raise ValueError("Unsupported file type. Upload CSV, Excel, JSON, or Parquet.")
