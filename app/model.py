"""Carregamento do modelo (singleton), inferência e metadados."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from app import config as cfg
from app.schemas import PredictRequest

logger = logging.getLogger(__name__)

_pipeline: Any | None = None
_metadata: dict[str, Any] | None = None


def load_artifact(path: str | None = None) -> None:
    """Carrega pipeline e metadados do disco (chamado no lifespan)."""
    global _pipeline, _metadata
    import joblib

    p = cfg.MODEL_PATH if path is None else path
    data = joblib.load(p)
    if isinstance(data, dict) and "pipeline" in data:
        _pipeline = data["pipeline"]
        _metadata = data.get("metadata", {})
    else:
        _pipeline = data
        _metadata = {}
    logger.info("Modelo carregado de %s", p)


def is_loaded() -> bool:
    return _pipeline is not None


def get_metadata() -> dict[str, Any]:
    if _metadata is None:
        return {}
    return dict(_metadata)


def get_model_version() -> str:
    meta = get_metadata()
    return str(meta.get("model_version", cfg.FALLBACK_MODEL_VERSION))


def predict_subscription(req: PredictRequest) -> tuple[bool, float]:
    """
    Retorna (subscribed, probability da classe positiva 'yes').
    """
    if _pipeline is None:
        raise RuntimeError("Modelo não carregado")

    row = req.model_dump()
    feature_order = get_metadata().get("feature_names")
    if feature_order:
        df = pd.DataFrame([row], columns=feature_order)
    else:
        df = pd.DataFrame([row])

    clf = _pipeline.named_steps["clf"]
    classes = list(getattr(clf, "classes_", []))
    pred = _pipeline.predict(df)[0]
    subscribed = str(pred).lower() == "yes"

    proba = _pipeline.predict_proba(df)[0]
    pos_idx = None
    for i, c in enumerate(classes):
        if str(c).lower() in ("yes", "1", "true"):
            pos_idx = i
            break
    if pos_idx is None:
        pos_idx = int(np.argmax(proba))
    p_sub = float(proba[pos_idx])
    return subscribed, p_sub


def clear_for_tests() -> None:
    """Libera referências (apenas testes)."""
    global _pipeline, _metadata
    _pipeline = None
    _metadata = None
