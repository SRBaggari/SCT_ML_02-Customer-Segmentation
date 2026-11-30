"""Shared test fixtures."""

import sys
from pathlib import Path

import pandas as pd
import pytest

# Make "import src" work when pytest is run from any folder.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.pipeline import run_training  # noqa: E402


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """The real Mall Customers dataset shipped in data/."""
    if not config.DEFAULT_DATA_PATH.exists():
        pytest.skip("data/Mall_Customers.csv is not available")
    return load_dataset()


@pytest.fixture(scope="session")
def trained(raw_df):
    """One training run, shared by tests that only read the result."""
    return run_training(raw_df)


@pytest.fixture
def messy_df() -> pd.DataFrame:
    """A small hand-made table with typical data problems (test data only)."""
    return pd.DataFrame(
        {
            "CustomerID": [1, 2, 2, 3, 4, 5, 6, 6],
            "Genre": [" male", "Female", "Female", "Female", "Male", None, "Male", "Female"],
            "Age": [25, 40, 40, "abc", 30, 50, 10, 35],
            "Annual Income (k$)": [20, 60, 60, 70, 80, 90, 40, 45],
            "Spending Score (1-100)": [80, 50, 50, 40, 150, 20, 60, 55],
        }
    )
