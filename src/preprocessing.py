"""
Data cleaning and feature preparation.

IMPORTANT: `transform_features` is the ONLY function that turns raw values
into model input. Both training and prediction call it, so the exact same
preprocessing is always applied.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config


@dataclass
class CleaningReport:
    """Summary of what the cleaning step found and changed."""

    rows_before: int
    rows_after: int
    missing_values: Dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    duplicate_ids: int = 0
    invalid_rows: int = 0

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after


def data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Table of data type, missing count and unique count per column."""
    return pd.DataFrame(
        {
            "Data type": df.dtypes.astype(str),
            "Missing values": df.isna().sum(),
            "Unique values": df.nunique(),
        }
    )


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """
    Clean the raw dataset.

    Steps:
      1. Convert numeric columns to numbers (bad text becomes NaN).
      2. Standardize Gender text (e.g. " male " -> "Male").
      3. Drop rows with missing values in the required columns.
      4. Drop exact duplicate rows and repeated CustomerIDs.
      5. Drop rows whose values fall outside valid ranges.
    """
    report = CleaningReport(rows_before=len(df), rows_after=len(df))
    df = df.copy()

    # Step 1: numeric conversion. errors="coerce" turns "abc" into NaN.
    for col in [config.ID_COL] + config.FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Step 2: tidy the Gender text.
    df[config.GENDER_COL] = df[config.GENDER_COL].astype("string").str.strip().str.title()

    # Record missing values (after conversion, so invalid text is counted too).
    report.missing_values = {
        col: int(n) for col, n in df[config.REQUIRED_COLUMNS].isna().sum().items()
    }

    # Step 3: drop rows with missing required values.
    df = df.dropna(subset=config.REQUIRED_COLUMNS)

    # Step 4: duplicates.
    report.duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()
    report.duplicate_ids = int(df.duplicated(subset=[config.ID_COL]).sum())
    df = df.drop_duplicates(subset=[config.ID_COL], keep="first")

    # Step 5: remove values outside sensible ranges.
    in_range = pd.Series(True, index=df.index)
    for col, (low, high) in config.VALID_RANGES.items():
        in_range &= df[col].between(low, high)
    report.invalid_rows = int((~in_range).sum())
    df = df[in_range]

    # Use whole numbers for ID and Age, like the original data.
    df[config.ID_COL] = df[config.ID_COL].astype(int)
    df[config.AGE_COL] = df[config.AGE_COL].astype(int)
    df[config.GENDER_COL] = df[config.GENDER_COL].astype(str)

    df = df.reset_index(drop=True)
    report.rows_after = len(df)

    if df.empty:
        raise ValueError("No valid rows remain after cleaning the dataset.")
    return df, report


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the clustering features (Age, Income, Spending Score)."""
    return df[config.FEATURE_COLUMNS].astype(float)


def fit_scaler(features: pd.DataFrame) -> StandardScaler:
    """Learn the mean and standard deviation of each feature."""
    scaler = StandardScaler()
    scaler.fit(features)
    return scaler


def transform_features(features: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    """
    Scale features with an already-fitted scaler.

    Used for BOTH training and prediction so preprocessing never drifts.
    Columns are re-ordered to the training order to avoid silent mistakes.
    """
    ordered = features[config.FEATURE_COLUMNS].astype(float)
    return scaler.transform(ordered)
