"""
K-Means clustering: Elbow Method, Silhouette Score and final model training.

How K-Means works (short version):
  1. Pick K starting centres.
  2. Assign every customer to the nearest centre.
  3. Move each centre to the average of its customers.
  4. Repeat 2-3 until the centres stop moving.
"Inertia" is the total squared distance from customers to their centre:
lower means tighter clusters, but it always drops as K grows, which is why
we also use the Elbow Method and the Silhouette Score to pick K.
"""

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import config


@dataclass
class KSelection:
    """Result of evaluating many values of K."""

    scores: pd.DataFrame     # columns: k, inertia, silhouette
    elbow_k: int             # K suggested by the Elbow Method
    best_silhouette_k: int   # K with the highest Silhouette Score
    chosen_k: int            # K used for the final model


def build_kmeans(n_clusters: int) -> KMeans:
    """Create a K-Means model with the project's standard settings."""
    return KMeans(
        n_clusters=n_clusters,
        n_init=config.N_INIT,
        random_state=config.RANDOM_STATE,
    )


def evaluate_k_range(X: np.ndarray, k_values: Iterable[int] = config.K_RANGE) -> pd.DataFrame:
    """Fit K-Means for each K and record inertia (Elbow) and Silhouette Score."""
    k_values = [k for k in k_values if 2 <= k < len(X)]
    if not k_values:
        raise ValueError("Not enough customers to evaluate any number of clusters.")

    rows = []
    for k in k_values:
        model = build_kmeans(k).fit(X)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(X, model.labels_)),
            }
        )
    return pd.DataFrame(rows)


def find_elbow(k_values: np.ndarray, inertias: np.ndarray) -> int:
    """
    Locate the "elbow" of the inertia curve.

    We draw a straight line from the first point to the last point and pick
    the K whose point is farthest from that line - the spot where the curve
    bends the most (this is the idea behind the "Kneedle" algorithm).
    """
    k_values = np.asarray(k_values, dtype=float)
    inertias = np.asarray(inertias, dtype=float)
    if len(k_values) < 3:
        return int(k_values[0])

    # Normalise both axes to 0-1 so their scales are comparable.
    x = (k_values - k_values.min()) / (k_values.max() - k_values.min())
    y = (inertias - inertias.min()) / (inertias.max() - inertias.min() + 1e-12)

    # Distance of every point from the line joining the first and last points.
    start, end = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    line = (end - start) / np.linalg.norm(end - start)
    points = np.column_stack([x, y]) - start
    projections = np.outer(points @ line, line)
    distances = np.linalg.norm(points - projections, axis=1)
    return int(k_values[int(np.argmax(distances))])


def select_k(X: np.ndarray, k_values: Iterable[int] = config.K_RANGE,
             forced_k: Optional[int] = None) -> KSelection:
    """
    Evaluate candidate K values and choose the final one.

    The final K is the one with the highest Silhouette Score (an objective
    measure of how well separated the clusters are). The Elbow suggestion is
    reported alongside it. Pass `forced_k` to override the choice.
    """
    scores = evaluate_k_range(X, k_values)
    elbow_k = find_elbow(scores["k"].to_numpy(), scores["inertia"].to_numpy())
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])

    chosen = best_k
    if forced_k is not None:
        if not 2 <= forced_k < len(X):
            raise ValueError(f"k must be between 2 and {len(X) - 1}, got {forced_k}.")
        chosen = int(forced_k)
    return KSelection(scores=scores, elbow_k=elbow_k, best_silhouette_k=best_k, chosen_k=chosen)


def train_kmeans(X: np.ndarray, n_clusters: int) -> KMeans:
    """Train the final K-Means model."""
    if not 2 <= n_clusters < len(X):
        raise ValueError(f"n_clusters must be between 2 and {len(X) - 1}.")
    return build_kmeans(n_clusters).fit(X)


def relabel_by_income(model: KMeans, scaler) -> np.ndarray:
    """
    Return a mapping old_label -> new_label so clusters are numbered in a
    stable, readable order (by income, then spending score).

    K-Means numbers clusters arbitrarily; ordering them makes charts and the
    README easier to follow across runs.
    """
    centres = scaler.inverse_transform(model.cluster_centers_)
    income_idx = config.FEATURE_COLUMNS.index(config.INCOME_COL)
    spend_idx = config.FEATURE_COLUMNS.index(config.SPENDING_COL)
    order = np.lexsort((centres[:, spend_idx], centres[:, income_idx]))
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return mapping
