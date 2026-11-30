"""
Loading the Mall Customer dataset.

The loader accepts either a file path or an uploaded file object (for example
what Streamlit's file uploader returns), so the same code works for the
command line and for the dashboard.
"""

from pathlib import Path
from typing import IO, Union

import pandas as pd

from src import config


class DataValidationError(ValueError):
    """Raised when a dataset is missing, empty or has the wrong columns."""


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace from column names and rename known aliases."""
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df.rename(columns=config.COLUMN_ALIASES)


def validate_columns(df: pd.DataFrame) -> None:
    """Make sure every column we need is present."""
    missing = [col for col in config.REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(
            "The dataset is missing required column(s): "
            + ", ".join(missing)
            + ". Expected columns: "
            + ", ".join(config.REQUIRED_COLUMNS)
        )


def load_dataset(source: Union[str, Path, IO, None] = None) -> pd.DataFrame:
    """
    Read the Mall Customer CSV and check that it has the expected columns.

    Parameters
    ----------
    source : path or file-like, optional
        Where to read the CSV from. Defaults to data/Mall_Customers.csv.

    Returns
    -------
    pd.DataFrame with standardized column names.
    """
    if source is None:
        source = config.DEFAULT_DATA_PATH

    # Give a helpful message instead of a raw traceback if the file is missing.
    if isinstance(source, (str, Path)) and not Path(source).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{source}'. Download Mall_Customers.csv from "
            "https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python "
            "and place it in the data/ folder, or upload it in the dashboard."
        )

    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The uploaded file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not read the file as CSV: {exc}") from exc

    if df.empty:
        raise DataValidationError("The dataset has no rows.")

    df = standardize_column_names(df)
    validate_columns(df)
    return df
