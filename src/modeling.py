from __future__ import annotations
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

RANDOM_STATE = 42


def get_problem_classes():
    return ["classification", "regression"]


def available_splitting_techniques(problem_type: str):
    if problem_type == "classification":
        return ["Simple Train-Test Split", "Stratified Train-Test Split", "K-Fold Cross Validation", "Stratified K-Fold Cross Validation"]
    return ["Simple Train-Test Split", "K-Fold Cross Validation"]


def get_models(problem_type: str):
    if problem_type == "classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "Decision Tree Classifier": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "Random Forest Classifier": RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE),
            "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "SVM Classifier": SVC(random_state=RANDOM_STATE),
            "KNN Classifier": KNeighborsClassifier(),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(random_state=RANDOM_STATE),
        "Lasso Regression": Lasso(random_state=RANDOM_STATE),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "SVM Regressor": SVR(),
        "KNN Regressor": KNeighborsRegressor(),
    }


def available_metrics(problem_type: str):
    if problem_type == "classification":
        return ["Accuracy", "Precision Weighted", "Recall Weighted", "F1 Weighted", "Classification Report", "Confusion Matrix"]
    return ["MAE", "MSE", "RMSE", "R2", "Actual vs Predicted"]


def build_preprocessor(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def prepare_xy(df: pd.DataFrame, target_col: str):
    df_model = df.dropna(subset=[target_col]).copy()
    X = df_model.drop(columns=[target_col])
    y = df_model[target_col]
    datetime_cols = X.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    X = X.drop(columns=datetime_cols)
    return X, y, datetime_cols


def train_selected_model(df: pd.DataFrame, target_col: str, problem_type: str, split_technique: str, model_name: str, test_size: float = 0.2, cv_folds: int = 5):
    X, y, datetime_cols = prepare_xy(df, target_col)
    models = get_models(problem_type)
    model = models[model_name]
    pipeline = Pipeline(steps=[("preprocessor", build_preprocessor(X)), ("model", model)])

    output = {
        "problem_type": problem_type,
        "split_technique": split_technique,
        "model_name": model_name,
        "datetime_columns_removed": datetime_cols,
    }

    if "K-Fold" in split_technique:
        if problem_type == "classification" and split_technique == "Stratified K-Fold Cross Validation":
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
            scoring = "f1_weighted"
        else:
            cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
            scoring = "r2" if problem_type == "regression" else "f1_weighted"
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring=scoring)
        pipeline.fit(X, y)
        output.update({"cv_scores": scores, "cv_mean_score": float(scores.mean()), "cv_scoring": scoring, "pipeline": pipeline})
        return output

    stratify = None
    if split_technique == "Stratified Train-Test Split" and problem_type == "classification":
        if y.value_counts().min() >= 2:
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    output.update({"pipeline": pipeline, "X_test": X_test, "y_test": y_test, "preds": preds})
    return output


def calculate_selected_metrics(result: dict, selected_metrics: list[str]):
    problem_type = result["problem_type"]
    if "cv_scores" in result:
        return pd.DataFrame([{
            "metric": result["cv_scoring"],
            "cv_mean_score": result["cv_mean_score"],
            "cv_scores": ", ".join([str(round(float(s), 4)) for s in result["cv_scores"]]),
        }])

    y_test, preds = result["y_test"], result["preds"]
    rows = []
    if problem_type == "classification":
        mapping = {
            "Accuracy": lambda: accuracy_score(y_test, preds),
            "Precision Weighted": lambda: precision_score(y_test, preds, average="weighted", zero_division=0),
            "Recall Weighted": lambda: recall_score(y_test, preds, average="weighted", zero_division=0),
            "F1 Weighted": lambda: f1_score(y_test, preds, average="weighted", zero_division=0),
        }
    else:
        mapping = {
            "MAE": lambda: mean_absolute_error(y_test, preds),
            "MSE": lambda: mean_squared_error(y_test, preds),
            "RMSE": lambda: np.sqrt(mean_squared_error(y_test, preds)),
            "R2": lambda: r2_score(y_test, preds),
        }
    for metric in selected_metrics:
        if metric in mapping:
            rows.append({"metric": metric, "value": mapping[metric]()})
    return pd.DataFrame(rows)
