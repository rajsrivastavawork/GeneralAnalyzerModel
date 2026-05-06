from __future__ import annotations
import io
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.data_loader import load_uploaded_file
from src.cleaning import clean_data, data_quality_report
from src.eda import (
    numeric_columns, categorical_columns, plot_distribution, plot_boxplot,
    plot_category_counts, correlation_matrix, plot_correlation_heatmap
)
from src.modeling import (
    get_problem_classes, available_splitting_techniques, get_models, available_metrics,
    train_selected_model, calculate_selected_metrics
)

st.set_page_config(page_title="Universal Cleaning + EDA + ML App", layout="wide")
st.title("Universal Cleaning + EDA + ML App")
st.write("Upload any tabular dataset, clean it, visualize it, choose splitting technique, train a selected model, and evaluate selected metrics.")

st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Browse file from your system", type=["csv", "xlsx", "xls", "json", "parquet"])
missing_threshold = st.sidebar.slider("Drop column if missing % is above", 10, 95, 70)

if uploaded_file is None:
    st.info("Upload a dataset to begin.")
    st.stop()

try:
    raw_df = load_uploaded_file(uploaded_file)
    st.success("Upload successful")
except Exception as exc:
    st.error(f"Could not load file: {exc}")
    st.stop()

st.subheader("Raw Dataset Preview")
st.write(f"Rows: {raw_df.shape[0]} | Columns: {raw_df.shape[1]}")
st.dataframe(raw_df.head(20), use_container_width=True)

with st.expander("Raw Data Quality Report", expanded=False):
    st.dataframe(data_quality_report(raw_df), use_container_width=True)

st.divider()
st.header("2. Cleaned Data")
if st.button("Cleaned Data", type="primary"):
    with st.spinner("Processing cleaning of the data..."):
        cleaned_df, cleaning_report = clean_data(raw_df, missing_threshold)
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["cleaning_report"] = cleaning_report
    st.success("Data cleaning completed")

if "cleaned_df" not in st.session_state:
    st.stop()

cleaned_df = st.session_state["cleaned_df"]
st.json(st.session_state["cleaning_report"])
st.dataframe(cleaned_df.head(50), use_container_width=True)
st.download_button(
    "Download Cleaned Data CSV",
    data=cleaned_df.to_csv(index=False).encode("utf-8"),
    file_name="cleaned_dataset.csv",
    mime="text/csv",
)

st.divider()
st.header("3. Visualization / EDA")
eda_options = st.multiselect(
    "Select multiple EDA visualizations",
    ["Summary Statistics", "Missing Values After Cleaning", "Correlation Matrix", "Correlation Heatmap", "Numeric Distribution", "Numeric Boxplot", "Categorical Count Plot"],
    default=["Summary Statistics"],
)

num_cols = numeric_columns(cleaned_df)
cat_cols = categorical_columns(cleaned_df)

if "Summary Statistics" in eda_options:
    st.subheader("Summary Statistics")
    st.dataframe(cleaned_df.describe(include="all").T, use_container_width=True)

if "Missing Values After Cleaning" in eda_options:
    st.subheader("Missing Values After Cleaning")
    st.dataframe(data_quality_report(cleaned_df), use_container_width=True)

if "Correlation Matrix" in eda_options:
    st.subheader("Correlation Matrix")
    corr = correlation_matrix(cleaned_df)
    if corr.empty:
        st.warning("Need at least two numeric columns for correlation.")
    else:
        st.dataframe(corr, use_container_width=True)

if "Correlation Heatmap" in eda_options:
    st.subheader("Correlation Heatmap")
    fig = plot_correlation_heatmap(cleaned_df)
    if fig is None:
        st.warning("Need at least two numeric columns for heatmap.")
    else:
        st.pyplot(fig)

if "Numeric Distribution" in eda_options:
    st.subheader("Numeric Distribution")
    if num_cols:
        col = st.selectbox("Select numeric column for distribution", num_cols, key="dist_col")
        st.pyplot(plot_distribution(cleaned_df, col))
    else:
        st.warning("No numeric columns available.")

if "Numeric Boxplot" in eda_options:
    st.subheader("Numeric Boxplot")
    if num_cols:
        col = st.selectbox("Select numeric column for boxplot", num_cols, key="box_col")
        st.pyplot(plot_boxplot(cleaned_df, col))
    else:
        st.warning("No numeric columns available.")

if "Categorical Count Plot" in eda_options:
    st.subheader("Categorical Count Plot")
    if cat_cols:
        col = st.selectbox("Select categorical column", cat_cols, key="cat_col")
        st.pyplot(plot_category_counts(cleaned_df, col))
    else:
        st.warning("No categorical columns available.")

st.divider()
st.header("4. Splitting Technique")
target_col = st.selectbox("Select target column", cleaned_df.columns)
problem_type = st.selectbox("Select problem class", get_problem_classes())
split_technique = st.selectbox("Select splitting technique", available_splitting_techniques(problem_type))

test_size = 0.2
cv_folds = 5
if "Train-Test" in split_technique:
    test_size = st.slider("Test size", 0.10, 0.40, 0.20, 0.05)
else:
    cv_folds = st.slider("CV folds", 3, 10, 5)

st.divider()
st.header("5. Model Selection")
model_options = list(get_models(problem_type).keys())
model_name = st.selectbox("Select model", model_options)
selected_metrics = st.multiselect("Select evaluation metrics", available_metrics(problem_type), default=available_metrics(problem_type)[:3])

if st.button("Train Selected Model", type="primary"):
    try:
        with st.spinner("Training model..."):
            result = train_selected_model(
                cleaned_df,
                target_col=target_col,
                problem_type=problem_type,
                split_technique=split_technique,
                model_name=model_name,
                test_size=test_size,
                cv_folds=cv_folds,
            )
            st.session_state["model_result"] = result
        st.success("Model has been trained")
    except Exception as exc:
        st.error(f"Model training failed: {exc}")

if "model_result" in st.session_state:
    result = st.session_state["model_result"]
    st.subheader("Training Summary")
    st.write(f"Problem class: **{result['problem_type']}**")
    st.write(f"Splitting technique: **{result['split_technique']}**")
    st.write(f"Model: **{result['model_name']}**")
    if result.get("datetime_columns_removed"):
        st.info(f"Datetime columns removed from modeling: {result['datetime_columns_removed']}")

    st.subheader("Selected Evaluation Metrics")
    metrics_df = calculate_selected_metrics(result, selected_metrics)
    st.dataframe(metrics_df, use_container_width=True)

    if result["problem_type"] == "classification" and "y_test" in result:
        if "Classification Report" in selected_metrics:
            from sklearn.metrics import classification_report
            st.text(classification_report(result["y_test"], result["preds"], zero_division=0))
        if "Confusion Matrix" in selected_metrics:
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(result["y_test"], result["preds"])
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(cm, aspect="auto")
            ax.set_title("Confusion Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

    if result["problem_type"] == "regression" and "Actual vs Predicted" in selected_metrics and "y_test" in result:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(result["y_test"], result["preds"], alpha=0.7)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title("Actual vs Predicted")
        st.pyplot(fig)

    model_buffer = io.BytesIO()
    joblib.dump(result["pipeline"], model_buffer)
    st.download_button(
        "Download Trained Model (.joblib)",
        data=model_buffer.getvalue(),
        file_name="trained_model.joblib",
        mime="application/octet-stream",
    )
