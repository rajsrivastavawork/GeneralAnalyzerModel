from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def numeric_columns(df: pd.DataFrame):
    return df.select_dtypes(include=np.number).columns.tolist()


def categorical_columns(df: pd.DataFrame):
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


def plot_distribution(df: pd.DataFrame, column: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    df[column].hist(bins=30, ax=ax)
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")
    return fig


def plot_boxplot(df: pd.DataFrame, column: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(df[column].dropna(), vert=False)
    ax.set_title(f"Boxplot of {column}")
    ax.set_xlabel(column)
    return fig


def plot_category_counts(df: pd.DataFrame, column: str, top_n: int = 10):
    fig, ax = plt.subplots(figsize=(7, 4))
    df[column].value_counts().head(top_n).plot(kind="bar", ax=ax)
    ax.set_title(f"Top {top_n} categories: {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    return fig


def correlation_matrix(df: pd.DataFrame):
    nums = numeric_columns(df)
    if len(nums) < 2:
        return pd.DataFrame()
    return df[nums].corr().round(3)


def plot_correlation_heatmap(df: pd.DataFrame):
    corr = correlation_matrix(df)
    if corr.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(corr.values, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.index)
    ax.set_title("Correlation Heatmap")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig
