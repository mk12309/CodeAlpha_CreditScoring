from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml


@dataclass(frozen=True)
class DatasetBundle:
    frame: pd.DataFrame
    target_column: str
    source: str


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LOCAL_CREDIT_DATASET = DATA_DIR / "credit_g.csv"


def load_credit_dataset(random_state: int = 42) -> DatasetBundle:
    """
    Load a real credit dataset from OpenML.

    Prefer the local CSV copy if it exists, then fall back to OpenML.
    If the download is not available, fall back to a synthetic demo dataset
    so the project remains runnable offline.
    """

    try:
        if LOCAL_CREDIT_DATASET.exists():
            frame = pd.read_csv(LOCAL_CREDIT_DATASET)
            return DatasetBundle(frame=frame, target_column="class", source="local_credit_g_csv")

        dataset = fetch_openml(name="credit-g", version=1, as_frame=True)
        frame = dataset.frame.copy()
        target_column = dataset.target.name or "class"
        return DatasetBundle(frame=frame, target_column=target_column, source="openml_credit_g")
    except Exception:
        frame = build_synthetic_credit_data(random_state=random_state)
        return DatasetBundle(frame=frame, target_column="creditworthy", source="synthetic_fallback")


def build_synthetic_credit_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Build a realistic demo dataset with financial-style features.
    """

    rng = np.random.default_rng(random_state)
    income = rng.normal(6500, 1800, n_samples).clip(1200, 20000)
    debt = rng.normal(2200, 1300, n_samples).clip(0, 15000)
    loan_amount = rng.normal(6000, 2500, n_samples).clip(500, 25000)
    age = rng.integers(21, 68, n_samples)
    employment_years = rng.integers(0, 25, n_samples)
    late_payments = rng.integers(0, 8, n_samples)
    savings = rng.normal(3500, 2200, n_samples).clip(0, 25000)

    debt_to_income = debt / np.maximum(income, 1)
    loan_to_income = loan_amount / np.maximum(income, 1)

    score = (
        1.1 * (income / 10000)
        - 1.8 * debt_to_income
        - 1.2 * loan_to_income
        + 0.08 * employment_years
        + 0.04 * (age / 10)
        - 0.3 * late_payments
        + 0.00015 * savings
    )
    probability = 1 / (1 + np.exp(-score))
    creditworthy = (probability > 0.5).astype(int)

    return pd.DataFrame(
        {
            "income": income.round(2),
            "debt": debt.round(2),
            "loan_amount": loan_amount.round(2),
            "age": age,
            "employment_years": employment_years,
            "late_payments": late_payments,
            "savings": savings.round(2),
            "creditworthy": creditworthy,
        }
    )


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Add simple, interpretable feature engineering columns.
    """

    df = frame.copy()

    if "credit_amount" in df.columns and "duration" in df.columns:
        duration = pd.to_numeric(df["duration"], errors="coerce").replace(0, np.nan)
        credit_amount = pd.to_numeric(df["credit_amount"], errors="coerce")
        df["credit_amount_per_month"] = credit_amount / duration

    if "installment_commitment" in df.columns and "credit_amount" in df.columns:
        installment = pd.to_numeric(df["installment_commitment"], errors="coerce")
        credit_amount = pd.to_numeric(df["credit_amount"], errors="coerce").replace(0, np.nan)
        df["installment_to_credit_ratio"] = installment / credit_amount

    if "income" in df.columns and "debt" in df.columns:
        income = pd.to_numeric(df["income"], errors="coerce").replace(0, np.nan)
        debt = pd.to_numeric(df["debt"], errors="coerce")
        df["debt_to_income_ratio"] = debt / income

    if "income" in df.columns and "loan_amount" in df.columns:
        income = pd.to_numeric(df["income"], errors="coerce").replace(0, np.nan)
        loan_amount = pd.to_numeric(df["loan_amount"], errors="coerce")
        df["loan_to_income_ratio"] = loan_amount / income

    if "age" in df.columns:
        age = pd.to_numeric(df["age"], errors="coerce")
        df["age_band"] = pd.cut(
            age,
            bins=[0, 25, 35, 50, 120],
            labels=["18-25", "26-35", "36-50", "50+"],
            include_lowest=True,
        )

    return df


def encode_target(y: pd.Series) -> pd.Series:
    """
    Convert the target column to numeric values.
    """

    if pd.api.types.is_numeric_dtype(y):
        return pd.to_numeric(y, errors="raise").astype(int)

    normalized = y.astype(str).str.lower().str.strip()
    mapping = {
        "good": 1,
        "bad": 0,
        "1": 1,
        "0": 0,
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
    }
    encoded = normalized.map(mapping)
    if encoded.isna().any():
        unique_values = sorted(normalized.dropna().unique().tolist())
        raise ValueError(
            "Could not encode target values. Please inspect the dataset target column. "
            f"Unique values found: {unique_values}"
        )
    return encoded.astype(int)
