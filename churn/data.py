"""Load the raw file, clean it, and split it.

The cleaning here is deliberately explicit: every fix is a line someone can
point at in a code review, and every fix is covered by a test.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path=None) -> pd.DataFrame:
    """Read the CSV exactly as it arrives."""
    path = path or config.DATA_PATH
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a clean frame plus a small report of what was changed."""
    df = df.copy()
    report: dict = {"rows_in": len(df)}

    # TotalCharges is text because 11 customers with tenure 0 have a blank
    # there. Those customers have not been billed yet, so 0 is the right value.
    blanks = (df["TotalCharges"].astype(str).str.strip() == "").sum()
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", None), errors="coerce"
    )
    still_missing = df["TotalCharges"].isna().sum()
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    report["total_charges_blank"] = int(blanks)
    report["total_charges_filled"] = int(still_missing)

    # The target arrives as Yes/No text.
    if df[config.TARGET].dtype == object:
        df[config.TARGET] = df[config.TARGET].map({"Yes": 1, "No": 0}).astype(int)

    # SeniorCitizen is already 0/1 in the file; keep it numeric and say so.
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    # customerID is an identifier, not a feature. Keeping it would let a model
    # memorise rows.
    df = df.drop(columns=[config.ID_COLUMN])

    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    report["duplicate_rows_dropped"] = duplicates
    report["rows_out"] = len(df)
    report["churn_rate"] = round(float(df[config.TARGET].mean()), 4)
    report["missing_values_left"] = int(df.isna().sum().sum())
    return df, report


def split_xy(df: pd.DataFrame):
    """Features and target."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return X, y


def split_train_val_test(X, y, random_state: int = config.RANDOM_STATE):
    """64 / 16 / 20 split, stratified so the churn rate matches in all three."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=config.TEST_SIZE + config.VAL_SIZE,
        stratify=y, random_state=random_state,
    )
    val_share = config.VAL_SIZE / (config.TEST_SIZE + config.VAL_SIZE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=1 - val_share,
        stratify=y_rest, random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def describe(df: pd.DataFrame) -> dict:
    """Facts about the data that the README and /model-info quote."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "churn_rate": round(float(df[config.TARGET].mean()), 4),
        "churners": int(df[config.TARGET].sum()),
        "avg_tenure_months": round(float(df["tenure"].mean()), 1),
        "avg_monthly_charges": round(float(df["MonthlyCharges"].mean()), 2),
        "month_to_month_share": round(float((df["Contract"] == "Month-to-month").mean()), 4),
    }
