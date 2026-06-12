from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetBundle:
    frame: pd.DataFrame
    target_column: str
    source: str


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LOCAL_DATASET = DATA_DIR / "financial_credit.csv"


def load_credit_dataset(random_state: int = 42) -> DatasetBundle:
    """
    Load the task-specific financial credit dataset.

    The project prefers the checked-in local CSV. If it is missing for any
    reason, it regenerates the dataset so the project remains runnable.
    """

    if LOCAL_DATASET.exists():
        frame = pd.read_csv(LOCAL_DATASET)
        frame.columns = frame.columns.str.strip()
        for col in frame.select_dtypes(include=["object"]).columns:
            frame[col] = frame[col].astype(str).str.strip()
        return DatasetBundle(frame=frame, target_column="creditworthy", source="local_financial_credit_csv")

    frame = build_financial_credit_data(random_state=random_state)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(LOCAL_DATASET, index=False)
    return DatasetBundle(frame=frame, target_column="creditworthy", source="generated_financial_credit_csv")


def build_financial_credit_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Build a realistic financial dataset that matches the task description:
    income, debt, payment history, and related credit features.
    """

    rng = np.random.default_rng(random_state)

    income = rng.normal(6200, 1900, n_samples).clip(1200, 22000)
    debt = rng.normal(2400, 1500, n_samples).clip(0, 18000)
    loan_amount = rng.normal(7000, 2800, n_samples).clip(500, 30000)
    age = rng.integers(21, 67, n_samples)
    employment_years = rng.integers(0, 26, n_samples)
    savings = rng.normal(3200, 2400, n_samples).clip(0, 30000)

    payment_levels = np.array(["poor", "average", "good", "excellent"], dtype=object)
    payment_history = rng.choice(payment_levels, size=n_samples, p=[0.18, 0.32, 0.34, 0.16])

    payment_history_score_map = {
        "poor": 0.0,
        "average": 1.0,
        "good": 2.0,
        "excellent": 3.0,
    }
    payment_history_score = np.array([payment_history_score_map[item] for item in payment_history])

    missed_payments = np.array(
        [
            rng.poisson(lam)
            for lam in np.where(
                payment_history == "excellent",
                0.25,
                np.where(payment_history == "good", 0.75, np.where(payment_history == "average", 1.5, 3.0)),
            )
        ]
    ).astype(int)

    debt_to_income = debt / np.maximum(income, 1)
    loan_to_income = loan_amount / np.maximum(income, 1)

    score = (
        1.10 * (income / 10000)
        - 1.60 * debt_to_income
        - 1.15 * loan_to_income
        + 0.80 * payment_history_score
        - 0.28 * missed_payments
        + 0.07 * employment_years
        + 0.03 * (age / 10)
        + 0.00012 * savings
        - 0.65
        + rng.normal(0, 0.35, n_samples)
    )
    probability = 1 / (1 + np.exp(-score))
    creditworthy = (probability >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "income": income.round(2),
            "debt": debt.round(2),
            "payment_history": payment_history,
            "missed_payments": missed_payments,
            "loan_amount": loan_amount.round(2),
            "age": age,
            "employment_years": employment_years,
            "savings": savings.round(2),
            "creditworthy": creditworthy,
        }
    )


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Add interpretable features derived from the task-specific financial data.
    """

    df = frame.copy()

    if "income" in df.columns and "debt" in df.columns:
        income = pd.to_numeric(df["income"], errors="coerce").replace(0, np.nan)
        debt = pd.to_numeric(df["debt"], errors="coerce")
        df["debt_to_income_ratio"] = debt / income

    if "income" in df.columns and "loan_amount" in df.columns:
        income = pd.to_numeric(df["income"], errors="coerce").replace(0, np.nan)
        loan_amount = pd.to_numeric(df["loan_amount"], errors="coerce")
        df["loan_to_income_ratio"] = loan_amount / income

    if "savings" in df.columns and "debt" in df.columns:
        savings = pd.to_numeric(df["savings"], errors="coerce")
        debt = pd.to_numeric(df["debt"], errors="coerce").replace(0, np.nan)
        df["savings_to_debt_ratio"] = savings / debt

    if "missed_payments" in df.columns:
        missed_payments = pd.to_numeric(df["missed_payments"], errors="coerce")
        df["payment_consistency"] = 1 / (1 + missed_payments)

    if "payment_history" in df.columns:
        history_map = {
            "poor": 0,
            "average": 1,
            "good": 2,
            "excellent": 3,
        }
        normalized = df["payment_history"].astype(str).str.lower().str.strip()
        df["payment_history_score"] = normalized.map(history_map)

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
