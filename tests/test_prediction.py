"""Tests for saving/loading the model and predicting new customers."""

import numpy as np
import pytest

from src import config
from src.model_io import load_artifacts, save_artifacts
from src.pipeline import result_from_artifacts
from src.predictor import InvalidInputError, predict_customer, validate_customer


@pytest.fixture(scope="module")
def saved(trained, tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    save_artifacts(trained.model, trained.scaler, trained.metadata(), folder)
    return folder


def test_artifacts_roundtrip(saved, trained):
    model, scaler, meta = load_artifacts(saved)
    assert model.n_clusters == trained.n_clusters
    np.testing.assert_allclose(scaler.mean_, trained.scaler.mean_)
    assert meta["feature_columns"] == config.FEATURE_COLUMNS


def test_missing_artifacts_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_artifacts(tmp_path)


def test_prediction_matches_training_labels(saved, trained):
    """Every training customer must get the same cluster back from predict."""
    model, scaler, meta = load_artifacts(saved)
    for _, row in trained.data.iterrows():
        pred = predict_customer(row[config.AGE_COL], row[config.INCOME_COL],
                                row[config.SPENDING_COL], model, scaler, meta)
        assert pred["cluster"] == row["Cluster"]


def test_result_from_artifacts_matches_training(saved, trained, raw_df):
    model, scaler, meta = load_artifacts(saved)
    rebuilt = result_from_artifacts(raw_df, model, scaler, meta)
    assert (rebuilt.data["Cluster"].to_numpy() == trained.data["Cluster"].to_numpy()).all()
    assert rebuilt.silhouette == pytest.approx(trained.silhouette)


def test_high_income_high_spender(saved):
    model, scaler, meta = load_artifacts(saved)
    pred = predict_customer(32, 90, 85, model, scaler, meta)
    seg = next(s for s in meta["segments"] if s["cluster"] == pred["cluster"])
    assert (seg["income_level"], seg["spending_level"]) == ("High", "High")
    assert min(pred["distances"], key=pred["distances"].get) == pred["cluster"]


def test_accepts_numeric_strings():
    assert validate_customer("30", "60.5", "40")[config.INCOME_COL] == 60.5


@pytest.mark.parametrize("age,income,spending", [
    (15, 50, 50),        # too young
    (30, -5, 50),        # negative income
    (30, 50, 0),         # score below 1
    (30, 50, 101),       # score above 100
    ("abc", 50, 50),     # not a number
    (None, 50, 50),      # missing
    (float("nan"), 50, 50),
])
def test_invalid_inputs_rejected(saved, age, income, spending):
    model, scaler, meta = load_artifacts(saved)
    with pytest.raises(InvalidInputError):
        predict_customer(age, income, spending, model, scaler, meta)
