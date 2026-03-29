"""Servidor FastAPI — health, info e predict."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from app import __version__
from app import config as cfg
from app import model as model_svc
from app.schemas import HealthResponse, InfoResponse, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model_svc.load_artifact()
        logger.info("Lifespan: modelo carregado com sucesso.")
    except FileNotFoundError:
        logger.error("Artefato não encontrado em %s", cfg.MODEL_PATH)
    except Exception as e:
        logger.exception("Falha ao carregar modelo: %s", e)
    yield


app = FastAPI(
    title="Bank Marketing Subscription Predictor",
    version=__version__,
    lifespan=lifespan,
)


def _ensure_model() -> None:
    if not model_svc.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo indisponível. Treine o modelo e verifique o caminho do artefato.",
        )


@app.get("/health", response_model=HealthResponse)
def health():
    loaded = model_svc.is_loaded()
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=model_svc.get_model_version() if loaded else cfg.FALLBACK_MODEL_VERSION,
    )


@app.get("/info", response_model=InfoResponse)
def info():
    _ensure_model()
    meta = model_svc.get_metadata()
    return InfoResponse(
        algorithm=str(meta.get("algorithm", "RandomForestClassifier")),
        model_version=str(meta.get("model_version", cfg.FALLBACK_MODEL_VERSION)),
        feature_names=list(meta.get("feature_names", [])),
        metrics={k: float(v) for k, v in meta.get("metrics", {}).items()},
        target_classes=list(meta.get("target_classes", [])),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    _ensure_model()
    try:
        subscribed, prob = model_svc.predict_subscription(payload)
    except Exception as e:
        logger.exception("Erro na predição: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erro interno ao processar predição.",
        ) from e
    return PredictResponse(
        subscribed=subscribed,
        probability_subscribed=prob,
        model_version=model_svc.get_model_version(),
    )
