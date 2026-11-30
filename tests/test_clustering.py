"""Tests for K selection and K-Means training."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from src import config
from src.clustering import evaluate_k_range, find_elbow, select_k, train_kmeans


@pytest.fixture(scope="module")
def blobs():
    """Synthetic points with 4 obvious groups (test data only)."""
    X, _ = make_blobs(n_samples=200, centers=4, cluster_std=0.6, random_state=0)
    return X


def test_evaluate_k_range_columns(blobs):
    scores = evaluate_k_range(blobs, range(2, 7))
    assert list(scores.columns) == ["k", "inertia", "silhouette"]
    assert scores["inertia"].is_monotonic_decreasing
    assert scores["silhouette"].between(-1, 1).all()


def test_find_elbow_on_clear_curve():
    k = np.arange(1, 9)
    inertia = np.array([1000, 400, 150, 120, 105, 95, 90, 86])
    assert find_elbow(k, inertia) == 3


def test_select_k_finds_true_groups(blobs):
    sel = select_k(blobs, range(2, 9))
    assert sel.best_silhouette_k == 4
    assert sel.chosen_k == 4
    assert sel.elbow_k == 4


def test_select_k_override(blobs):
    assert select_k(blobs, range(2, 6), forced_k=3).chosen_k == 3
    with pytest.raises(ValueError):
        select_k(blobs, range(2, 6), forced_k=1)


def test_train_kmeans(blobs):
    model = train_kmeans(blobs, 4)
    assert model.n_clusters == 4
    assert len(set(model.labels_)) == 4
    with pytest.raises(ValueError):
        train_kmeans(blobs, 500)


def test_training_on_real_data(trained):
    assert trained.n_clusters in config.K_RANGE
    assert trained.n_clusters == trained.selection.best_silhouette_k
    assert trained.silhouette == pytest.approx(trained.selection.scores["silhouette"].max())
    assert trained.silhouette > 0.35
    assert trained.data["Cluster"].nunique() == trained.n_clusters
    assert trained.profiles["Customers"].sum() == 200


def test_clusters_ordered_by_income(trained):
    incomes = trained.profiles.sort_values("Cluster")["Avg_Income"].to_numpy()
    assert np.all(np.diff(incomes) >= 0)


def test_training_is_reproducible(raw_df, trained):
    from src.pipeline import run_training
    again = run_training(raw_df)
    assert (again.data["Cluster"].to_numpy() == trained.data["Cluster"].to_numpy()).all()


def test_segment_names_unique_and_match_data(trained):
    names = [s["name"] for s in trained.segments]
    assert len(names) == len(set(names))
    prof = trained.profiles.set_index("Cluster")
    mean_income = trained.data[config.INCOME_COL].mean()
    for seg in trained.segments:
        avg = prof.loc[seg["cluster"], "Avg_Income"]
        if seg["income_level"] == "High":
            assert avg > mean_income
        if seg["income_level"] == "Low":
            assert avg < mean_income
