from __future__ import annotations
import numpy as np
import pandas as pd


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace(r"[^a-zA-Z0-9_]", "", regex=True)
    )
    return df


def detect_and_convert_dates(df: pd.DataFrame, threshold: float = 0.70):
    df = df.copy()
    date_columns = []
    for col in df.columns:
        if df[col].dtype == "object":
            converted = pd.to_datetime(df[col], errors="coerce")
            if converted.notna().mean() >= threshold:
                df[col] = converted
                date_columns.append(col)
    return df, date_columns


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percent": (df.isna().mean() * 100).round(2).values,
        "unique_values": df.nunique(dropna=True).values,
    }).sort_values("missing_percent", ascending=False)


def clean_data(df: pd.DataFrame, missing_col_threshold: int = 70):
    """Basic universal cleaning: normalize names, remove duplicates, drop high-missing columns, convert dates, impute missing values."""
    original_shape = df.shape
    df_clean = clean_column_names(df)

    duplicate_count = int(df_clean.duplicated().sum())
    df_clean = df_clean.drop_duplicates()

    missing_percent = df_clean.isna().mean() * 100
    dropped_columns = missing_percent[missing_percent > missing_col_threshold].index.tolist()
    df_clean = df_clean.drop(columns=dropped_columns)

    df_clean, date_columns = detect_and_convert_dates(df_clean)

    numeric_cols = df_clean.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df_clean.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    for col in numeric_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    for col in categorical_cols:
        mode_value = df_clean[col].mode(dropna=True)
        fill_value = mode_value.iloc[0] if len(mode_value) else "Unknown"
        df_clean[col] = df_clean[col].fillna(fill_value)

    report = {
        "original_shape": original_shape,
        "cleaned_shape": df_clean.shape,
        "duplicate_rows_removed": duplicate_count,
        "columns_dropped_missing_threshold": dropped_columns,
        "date_columns_detected": date_columns,
        "remaining_missing_values": int(df_clean.isna().sum().sum()),
    }
    return df_clean, report
