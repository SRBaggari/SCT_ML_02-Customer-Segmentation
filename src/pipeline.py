"""
End-to-end training pipeline, shared by train.py and the Streamlit app.

load -> clean -> select features -> scale -> pick K -> train -> label -> describe
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.clustering import KSelection, relabel_by_income, select_k, train_kmeans
from src.preprocessing import (
    CleaningReport,
    clean_data,
    fit_scaler,
    select_features,
    transform_features,
)
from src.segments import cluster_profiles, describe_segments


@dataclass
class TrainingResult:
    """Everything produced by one training run."""

    model: KMeans
    scaler: StandardScaler
    data: pd.DataFrame            # cleaned data + "Cluster" column
    cleaning: CleaningReport
    selection: KSelection
    silhouette: float             # silhouette score of the final model
    label_mapping: np.ndarray     # raw K-Means label -> ordered cluster id
    profiles: pd.DataFrame
    segments: List[Dict]

    @property
    def n_clusters(self) -> int:
        return int(self.model.n_clusters)

    def metadata(self) -> Dict:
        """Small, serialisable summary saved next to the model."""
        return {
            "feature_columns": list(config.FEATURE_COLUMNS),
            "n_clusters": self.n_clusters,
            "silhouette": self.silhouette,
            "elbow_k": self.selection.elbow_k,
            "best_silhouette_k": self.selection.best_silhouette_k,
            "k_scores": self.selection.scores.to_dict(orient="list"),
            "label_mapping": self.label_mapping.tolist(),
            "segments": self.segments,
            "profiles": self.profiles.to_dict(orient="list"),
            "n_customers": int(len(self.data)),
        }


def run_training(raw_df: pd.DataFrame, k: Optional[int] = None) -> TrainingResult:
    """
    Train a customer segmentation model from a raw dataframe.

    Parameters
    ----------
    raw_df : the dataset as loaded by `load_dataset`
    k : number of clusters to force; if None it is chosen automatically
        using the Silhouette Score.
    """
    clean_df, report = clean_data(raw_df)
    if len(clean_df) < 10:
        raise ValueError("At least 10 valid customers are needed for clustering.")

    features = select_features(clean_df)
    scaler = fit_scaler(features)
    X = transform_features(features, scaler)

    selection = select_k(X, forced_k=k)
    model = train_kmeans(X, selection.chosen_k)

    # Re-number clusters in a stable order (by income, then spending).
    mapping = relabel_by_income(model, scaler)
    labels = mapping[model.labels_]
    score = float(silhouette_score(X, labels))

    clustered = clean_df.copy()
    clustered["Cluster"] = labels
    profiles = cluster_profiles(clustered)
    segments = describe_segments(profiles, clustered)
    names = {s["cluster"]: s["name"] for s in segments}
    clustered["Segment"] = clustered["Cluster"].map(names)

    return TrainingResult(
        model=model,
        scaler=scaler,
        data=clustered,
        cleaning=report,
        selection=selection,
        silhouette=score,
        label_mapping=mapping,
        profiles=profiles,
        segments=segments,
    )


def result_from_artifacts(raw_df: pd.DataFrame, model: KMeans, scaler: StandardScaler,
                          metadata: Dict) -> TrainingResult:
    """
    Rebuild a TrainingResult from SAVED model files instead of retraining.

    The customers are labelled with the saved model (same scaler, same
    preprocessing), so the dashboard shows exactly what predict.py uses.
    """
    if list(metadata.get("feature_columns", [])) != list(config.FEATURE_COLUMNS):
        raise ValueError("Saved model was trained on different features. Re-run train.py.")

    clean_df, report = clean_data(raw_df)
    X = transform_features(select_features(clean_df), scaler)
    mapping = np.asarray(metadata["label_mapping"])
    labels = mapping[model.predict(X)]

    clustered = clean_df.copy()
    clustered["Cluster"] = labels
    profiles = cluster_profiles(clustered)
    segments = metadata["segments"]
    names = {s["cluster"]: s["name"] for s in segments}
    clustered["Segment"] = clustered["Cluster"].map(names)

    selection = KSelection(
        scores=pd.DataFrame(metadata["k_scores"]),
        elbow_k=int(metadata["elbow_k"]),
        best_silhouette_k=int(metadata["best_silhouette_k"]),
        chosen_k=int(metadata["n_clusters"]),
    )
    score = float(silhouette_score(X, labels)) if len(set(labels)) > 1 else float("nan")
    return TrainingResult(
        model=model,
        scaler=scaler,
        data=clustered,
        cleaning=report,
        selection=selection,
        silhouette=score,
        label_mapping=mapping,
        profiles=profiles,
        segments=segments,
    )
