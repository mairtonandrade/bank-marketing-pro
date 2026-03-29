"""
Pipeline de treino: download UCI, pré-processamento, RandomForest, métricas e joblib.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Raiz do projeto no PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from ucimlrepo import fetch_ucirepo  # noqa: E402

from app import config as cfg  # noqa: E402


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    ds = fetch_ucirepo(id=222)
    X = ds.data.features.copy()
    y_raw = ds.data.targets["y"].values.ravel()
    if "day_of_week" in X.columns:
        X = X.rename(columns={"day_of_week": "day"})
    # Garante ordem e colunas esperadas
    X = X[cfg.FEATURE_COLUMNS]
    return X, y_raw


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                cfg.NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cfg.CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    clf = RandomForestClassifier(
        n_estimators=cfg.RF_N_ESTIMATORS,
        max_depth=cfg.RF_MAX_DEPTH,
        min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
        random_state=cfg.RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    return Pipeline([("prep", pre), ("clf", clf)])


def main() -> None:
    X, y_raw = load_data()
    y_s = pd.Series(y_raw).astype(str).str.strip().str.lower()
    y = np.where(y_s == "yes", "yes", "no")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=y,
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label="yes")
    prec = precision_score(y_test, y_pred, pos_label="yes", zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label="yes", zero_division=0)

    metrics = {
        "accuracy": float(acc),
        "f1_positive": float(f1),
        "precision_positive": float(prec),
        "recall_positive": float(rec),
    }

    clf_classes = list(pipe.named_steps["clf"].classes_)
    metadata = {
        "algorithm": "RandomForestClassifier",
        "model_version": cfg.API_VERSION,
        "feature_names": list(cfg.FEATURE_COLUMNS),
        "metrics": metrics,
        "target_classes": clf_classes,
        "random_state": cfg.RANDOM_STATE,
    }

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = cfg.DEFAULT_MODEL_PATH
    artifact = {"pipeline": pipe, "metadata": metadata}
    joblib.dump(artifact, out_path)

    print("Treino concluído.")
    print(f"Artefato salvo em: {out_path}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
