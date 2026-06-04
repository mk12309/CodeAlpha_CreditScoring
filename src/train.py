from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import DatasetBundle, encode_target, engineer_features, load_credit_dataset


ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "credit_scoring_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def build_model_pipeline(model_name: str, preprocessor: ColumnTransformer) -> Pipeline:
    if model_name == "logistic_regression":
        estimator = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")
    elif model_name == "decision_tree":
        estimator = DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        )
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def main() -> None:
    bundle: DatasetBundle = load_credit_dataset()
    df = engineer_features(bundle.frame)

    if bundle.target_column not in df.columns:
        raise ValueError(f"Target column '{bundle.target_column}' not found in dataset.")

    y = encode_target(df[bundle.target_column])
    X = df.drop(columns=[bundle.target_column])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)

    candidates = {
        "logistic_regression": build_model_pipeline("logistic_regression", preprocessor),
        "decision_tree": build_model_pipeline("decision_tree", preprocessor),
        "random_forest": build_model_pipeline("random_forest", preprocessor),
    }

    results = {}
    best_name = None
    best_score = -1.0

    for name, pipeline in candidates.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        results[name] = metrics

        print(json.dumps(metrics, indent=2))

        score = metrics["roc_auc"]
        if score > best_score:
            best_score = score
            best_name = name

    best_model = candidates[best_name]

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "selected_model": best_name,
            "source": bundle.source,
            "feature_columns": X.columns.tolist(),
        },
        MODEL_PATH,
    )

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_source": bundle.source,
                "selected_model": best_name,
                "results": results,
            },
            f,
            indent=2,
        )

    print("\nTraining complete.")
    print(f"Best model: {best_name}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
