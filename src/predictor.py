"""
Predicting the segment of a new customer.

Uses the saved scaler + `transform_features`, i.e. exactly the same
preprocessing as during training.
"""

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src import config
from src.preprocessing import transform_features


class InvalidInputError(ValueError):
    """Raised when a customer's details are missing or out of range."""


def validate_customer(age, annual_income, spending_score) -> Dict[str, float]:
    """Check that the inputs are numbers within the allowed ranges."""
    values = {
        config.AGE_COL: age,
        config.INCOME_COL: annual_income,
        config.SPENDING_COL: spending_score,
    }
    clean = {}
    for col, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise InvalidInputError(f"{col} must be a number, got {value!r}.") from None
        if np.isnan(number) or np.isinf(number):
            raise InvalidInputError(f"{col} must be a finite number.")
        low, high = config.VALID_RANGES[col]
        if not low <= number <= high:
            raise InvalidInputError(f"{col} must be between {low} and {high}, got {number:g}.")
        clean[col] = number
    return clean


def predict_customer(age, annual_income, spending_score, model: KMeans,
                     scaler: StandardScaler, metadata: Dict) -> Dict:
    """
    Predict the cluster for one customer.

    Returns a dict with the cluster id, segment name, description, strategy
    and the distance to each cluster centre (in scaled units).
    """
    values = validate_customer(age, annual_income, spending_score)
    features = pd.DataFrame([values], columns=config.FEATURE_COLUMNS)
    X = transform_features(features, scaler)

    raw_label = int(model.predict(X)[0])
    mapping: Sequence[int] = metadata["label_mapping"]
    cluster = int(mapping[raw_label])

    segment = next(s for s in metadata["segments"] if s["cluster"] == cluster)

    # Distances to every centre, re-keyed by the ordered cluster id.
    raw_distances = model.transform(X)[0]
    distances = {int(mapping[i]): float(d) for i, d in enumerate(raw_distances)}

    return {
        "cluster": cluster,
        "segment": segment["name"],
        "description": segment["description"],
        "strategy": segment["strategy"],
        "distances": dict(sorted(distances.items())),
        "inputs": values,
    }
