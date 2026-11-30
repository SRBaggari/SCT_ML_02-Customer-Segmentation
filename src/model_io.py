"""Saving and loading the trained model, scaler and metadata with Joblib."""

from pathlib import Path
from typing import Dict, Tuple

import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src import config


def save_artifacts(model: KMeans, scaler: StandardScaler, metadata: Dict,
                   models_dir: Path = config.MODELS_DIR) -> Dict[str, Path]:
    """Write model, scaler and metadata to `models_dir` and return their paths."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "model": models_dir / config.MODEL_PATH.name,
        "scaler": models_dir / config.SCALER_PATH.name,
        "metadata": models_dir / config.METADATA_PATH.name,
    }
    joblib.dump(model, paths["model"])
    joblib.dump(scaler, paths["scaler"])
    joblib.dump(metadata, paths["metadata"])
    return paths


def artifacts_exist(models_dir: Path = config.MODELS_DIR) -> bool:
    models_dir = Path(models_dir)
    return all(
        (models_dir / p.name).exists()
        for p in (config.MODEL_PATH, config.SCALER_PATH, config.METADATA_PATH)
    )


def load_artifacts(models_dir: Path = config.MODELS_DIR) -> Tuple[KMeans, StandardScaler, Dict]:
    """Load model, scaler and metadata. Raises a clear error if missing."""
    models_dir = Path(models_dir)
    if not artifacts_exist(models_dir):
        raise FileNotFoundError(
            f"Trained model not found in '{models_dir}'. Run `python train.py` first."
        )
    try:
        model = joblib.load(models_dir / config.MODEL_PATH.name)
        scaler = joblib.load(models_dir / config.SCALER_PATH.name)
        metadata = joblib.load(models_dir / config.METADATA_PATH.name)
    except Exception as exc:  # corrupted or incompatible files
        raise RuntimeError(
            f"Could not load the saved model ({exc}). Re-run `python train.py`."
        ) from exc
    return model, scaler, metadata
