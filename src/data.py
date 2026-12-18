from pathlib import Path

import pandas as pd

from .config import TARGET


def load_data(path: Path) -> pd.DataFrame:
    """Load the Telco CSV, drop the ID column and coerce TotalCharges to numeric."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download WA_Fn-UseC_-Telco-Customer-Churn.csv from Kaggle "
            "and place it in data/, or pass --data."
        )
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}'. Found: {list(df.columns)}")
    df = df.drop(columns=["customerID"], errors="ignore")
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET] = df[TARGET].astype(str).str.strip()
    df = df[df[TARGET].isin(["Yes", "No"])].copy()
    if df.empty:
        raise ValueError("No valid Yes/No values found in the Churn target.")
    return df


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return counts and percentages for each Churn class."""
    counts = df[TARGET].value_counts().reindex(["No", "Yes"], fill_value=0)
    out = counts.rename_axis(TARGET).reset_index(name="Count")
    out["Percentage"] = out["Count"] / out["Count"].sum() * 100
    return out
