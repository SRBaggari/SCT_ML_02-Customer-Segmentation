"""Tests for cleaning and feature scaling."""

import numpy as np
import pytest

from src import config
from src.data_loader import standardize_column_names
from src.preprocessing import clean_data, fit_scaler, select_features, transform_features


def test_real_data_is_already_clean(raw_df):
    clean, report = clean_data(raw_df)
    assert report.rows_after == 200
    assert sum(report.missing_values.values()) == 0
    assert report.duplicate_rows == 0


def test_cleaning_removes_bad_rows(messy_df):
    clean, report = clean_data(standardize_column_names(messy_df))
    # Removed: exact duplicate (ID 2), bad age "abc" (ID 3), missing gender (ID 5),
    # repeated ID 6, spending 150 (ID 4), age 10 (ID 6 first row).
    assert report.duplicate_rows == 1
    assert report.duplicate_ids == 1
    assert report.missing_values["Age"] == 1
    assert report.missing_values["Gender"] == 1
    assert report.invalid_rows == 2
    assert sorted(clean["CustomerID"]) == [1, 2]
    assert set(clean["Gender"]) == {"Male", "Female"}  # " male" was tidied


def test_customer_id_not_used_as_feature(raw_df):
    features = select_features(raw_df)
    assert config.ID_COL not in features.columns
    assert list(features.columns) == config.FEATURE_COLUMNS


def test_scaler_standardizes(raw_df):
    features = select_features(raw_df)
    X = transform_features(features, fit_scaler(features))
    assert X.shape == (200, 3)
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(X.std(axis=0), 1, atol=1e-9)


def test_transform_is_column_order_safe(raw_df):
    features = select_features(raw_df)
    scaler = fit_scaler(features)
    shuffled = features[list(reversed(config.FEATURE_COLUMNS))]
    np.testing.assert_allclose(transform_features(features, scaler),
                               transform_features(shuffled, scaler))


def test_all_rows_invalid_raises(messy_df):
    df = standardize_column_names(messy_df)
    df["Age"] = 5
    with pytest.raises(ValueError, match="No valid rows"):
        clean_data(df)
