"""FastAPI real-time fraud scoring service with decoupled artifact loading and fallback."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from serving.schemas import HealthResponse, PredictionResponse, TransactionPayload  # noqa: E402
from src.data_pipeline import MODEL_FEATURES, engineer_features  # noqa: E402

LOGGER = logging.getLogger("fraud_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def get_artifacts_dir() -> Path:
    return Path(os.environ.get("FRAUD_ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")))


def _assign_risk_tier(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "HIGH"
    if probability >= 0.5 * threshold:
        return "MEDIUM"
    return "LOW"


def _heuristic_fallback_score(amount: float, p99_amount: float, train_prior: float) -> float:
    """Deterministic fallback probability bounded by training prior and amount ratio."""
    ratio = min(max(amount, 0.0) / max(p99_amount * 2.0, 1.0), 1.0)
    return float(min(0.95, max(train_prior, 0.05 * ratio + train_prior)))


@asynccontextmanager
async def lifespan(application: FastAPI):
    artifacts_dir = get_artifacts_dir()
    model_path = artifacts_dir / "model_pipeline.joblib"
    metadata_path = artifacts_dir / "model_metadata.json"

    application.state.started_at = time.monotonic()
    application.state.model = None
    application.state.metadata = {}

    if model_path.exists() and metadata_path.exists():
        application.state.model = joblib.load(model_path)
        application.state.metadata = json.loads(metadata_path.read_text())
        LOGGER.info(
            "Loaded model '%s' v%s (threshold=%.4f)",
            application.state.metadata.get("model_name"),
            application.state.metadata.get("model_version"),
            application.state.metadata.get("optimal_threshold", 0.5),
        )
    else:
        LOGGER.warning("Artifacts not found in %s; service starting in degraded mode.", artifacts_dir)
    yield


app = FastAPI(
    title="Real-Time Payment Fraud Detection Service",
    version="1.0.0",
    description="Leak-free production ML inference service with Pydantic validation and fallback resilience.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check() -> HealthResponse:
    """Report service readiness, artifact state, and uptime."""
    model_loaded = app.state.model is not None and bool(app.state.metadata)
    uptime = round(time.monotonic() - getattr(app.state, "started_at", time.monotonic()), 2)
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_name=app.state.metadata.get("model_name"),
        model_version=app.state.metadata.get("model_version"),
        optimal_threshold=app.state.metadata.get("optimal_threshold"),
        uptime_seconds=uptime,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_transaction(payload: TransactionPayload) -> PredictionResponse:
    """Score a single transaction payload with graceful fallback under scoring failure."""
    start_ns = time.perf_counter_ns()
    metadata: Dict[str, object] = getattr(app.state, "metadata", {})
    model = getattr(app.state, "model", None)

    if not metadata:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metadata unavailable; service cannot score requests.",
        )

    threshold = float(metadata.get("optimal_threshold", 0.5))
    model_version = str(metadata.get("model_version", "unknown"))
    fallback_used = False
    fallback_reason = None

    try:
        if model is None:
            raise RuntimeError("Primary model artifact is not loaded")
        raw_dict = payload.model_dump(exclude={"transaction_id"})
        input_df = engineer_features(pd.DataFrame([raw_dict]))[MODEL_FEATURES]
        prob = float(model.predict_proba(input_df)[0, 1])
        prob = float(np.clip(prob, 0.0, 1.0))
    except Exception as exc:
        LOGGER.error("Primary inference failed for tx=%s; activating heuristic fallback: %s", payload.transaction_id, exc)
        fallback_used = True
        fallback_reason = f"Primary scoring error: {type(exc).__name__}"
        p99_amount = float(metadata.get("p99_train_amount", 1000.0))
        train_prior = float(metadata.get("train_fraud_prior", 0.002))
        prob = _heuristic_fallback_score(payload.Amount, p99_amount, train_prior)

    latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
    is_fraud = bool(prob >= threshold)
    risk_tier = _assign_risk_tier(prob, threshold)

    return PredictionResponse(
        transaction_id=payload.transaction_id,
        fraud_probability=round(prob, 6),
        is_fraud=is_fraud,
        risk_tier=risk_tier,
        threshold_used=threshold,
        model_version=model_version,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        latency_ms=latency_ms,
    )
