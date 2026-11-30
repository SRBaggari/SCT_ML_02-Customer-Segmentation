"""Tests for loading the dataset."""

import io

import pytest

from src import config
from src.data_loader import DataValidationError, load_dataset, standardize_column_names


def test_bundled_dataset_loads(raw_df):
    assert len(raw_df) == 200
    assert list(raw_df.columns) == config.REQUIRED_COLUMNS


def test_load_from_uploaded_bytes():
    csv = ("CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)\n"
           "1,Male,19,15,39\n2,Female,21,16,81\n")
    df = load_dataset(io.BytesIO(csv.encode()))
    assert len(df) == 2


def test_genre_alias_is_renamed(messy_df):
    df = standardize_column_names(messy_df)
    assert "Gender" in df.columns and "Genre" not in df.columns


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "nope.csv")


def test_missing_columns_rejected():
    with pytest.raises(DataValidationError, match="missing required column"):
        load_dataset(io.BytesIO(b"CustomerID,Age\n1,20\n"))


def test_empty_file_rejected():
    with pytest.raises(DataValidationError):
        load_dataset(io.BytesIO(b""))
