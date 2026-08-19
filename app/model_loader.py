"""
Loads the "champion" model for serving.

Today this loads the local joblib artifact produced by train_model.py (which
stands in for Aditya's MLflow-tracked training pipeline). When the team's real
MLflow Model Registry is available, replace `_load_from_disk()` with something
like:

    import mlflow
    model = mlflow.pyfunc.load_model("models:/taxi_demand/Production")

Everything else in app/ (schemas, features, main) stays unchanged.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import Any, Optional

from joblib import load

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
MODEL_CARD_PATH = os.environ.get("MODEL_CARD_PATH", "models/model_card.json")


@dataclass
class LoadedModel:
    model: Any
    model_name: str
    model_version: str
    horizon_minutes: int
    metrics: dict
    feature_columns: list


class ModelNotLoadedError(RuntimeError):
    pass


_lock = threading.Lock()
_loaded_model: Optional[LoadedModel] = None


def _load_from_disk() -> LoadedModel:
    if not os.path.exists(MODEL_PATH):
        raise ModelNotLoadedError(
            f"No model artifact found at '{MODEL_PATH}'. Run `python train_model.py` "
            "first (or wait for Aditya's MLflow registry to publish a champion model)."
        )
    model = load(MODEL_PATH)

    card = {
        "model_name": "unknown_model",
        "model_version": "0.0.0",
        "horizon_minutes": 30,
        "champion_metrics": {},
        "feature_columns": [],
    }
    if os.path.exists(MODEL_CARD_PATH):
        with open(MODEL_CARD_PATH) as f:
            card.update(json.load(f))

    return LoadedModel(
        model=model,
        model_name=card.get("model_name", "unknown_model"),
        model_version=card.get("model_version", "0.0.0"),
        horizon_minutes=card.get("horizon_minutes", 30),
        metrics=card.get("champion_metrics", {}),
        feature_columns=card.get("feature_columns", []),
    )


def get_model() -> LoadedModel:
    """Thread-safe lazy singleton loader used by the FastAPI app."""
    global _loaded_model
    if _loaded_model is None:
        with _lock:
            if _loaded_model is None:
                _loaded_model = _load_from_disk()
    return _loaded_model


def reload_model() -> LoadedModel:
    """Force a reload, e.g. after Aditya's pipeline publishes a new champion."""
    global _loaded_model
    with _lock:
        _loaded_model = _load_from_disk()
    return _loaded_model
