"""
Darshita's Pipeline 3 — Deployment Pipeline
Taxi Demand Forecasting — FastAPI service

Deliverable: POST /predict -> Prediction -> Logs

Responsibilities implemented here:
  - Load best/champion model (app/model_loader.py)
  - FastAPI app with automatic Swagger docs at /docs and ReDoc at /redoc
  - Dockerized (see Dockerfile / docker-compose.yml)
  - POST /predict endpoint (location_id, timestamp -> predicted demand)
  - Structured logging of every prediction (app/logging_config.py)
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.features import build_feature_row
from app.logging_config import app_logger, log_prediction
from app.model_loader import ModelNotLoadedError, get_model, reload_model
from app.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        loaded = get_model()
        app_logger.info(
            "Model loaded successfully: %s v%s (RMSE=%.3f, MAE=%.3f)",
            loaded.model_name,
            loaded.model_version,
            loaded.metrics.get("rmse", float("nan")),
            loaded.metrics.get("mae", float("nan")),
        )
    except ModelNotLoadedError as e:
        # Don't crash the whole app if the model isn't trained yet — /health will
        # report model_loaded=false and /predict will return a clear 503.
        app_logger.error("Model not loaded at startup: %s", e)
    yield


app = FastAPI(
    title="Taxi Demand Forecasting API — Darshita's Deployment Pipeline",
    description=(
        "Serves the champion taxi-demand model behind a POST /predict endpoint. "
        "Part of the team's Taxi Demand Forecasting MLOps project (Pipeline 3)."
    ),
    version="1.0.0",
    contact={"name": "Darshita — Pipeline 3 (Deployment)"},
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    try:
        get_model()
        return HealthResponse(status="ok", model_loaded=True)
    except ModelNotLoadedError:
        return HealthResponse(status="degraded", model_loaded=False)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["ops"])
def model_info() -> ModelInfoResponse:
    try:
        loaded = get_model()
    except ModelNotLoadedError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return ModelInfoResponse(
        model_name=loaded.model_name,
        model_version=loaded.model_version,
        horizon_minutes=loaded.horizon_minutes,
        feature_columns=loaded.feature_columns,
        champion_metrics=loaded.metrics,
    )


@app.post("/model/reload", tags=["ops"])
def model_reload() -> dict:
    """Hot-reload the champion model, e.g. after Aditya's pipeline publishes a new one."""
    try:
        loaded = reload_model()
    except ModelNotLoadedError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    app_logger.info("Model reloaded: %s v%s", loaded.model_name, loaded.model_version)
    return {"status": "reloaded", "model_name": loaded.model_name, "model_version": loaded.model_version}


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(payload: PredictRequest) -> PredictResponse:
    request_id = str(uuid.uuid4())
    t0 = time.time()

    try:
        loaded = get_model()
    except ModelNotLoadedError as e:
        app_logger.error("[%s] Prediction failed - model not loaded: %s", request_id, e)
        raise HTTPException(status_code=503, detail=str(e)) from e

    try:
        features = build_feature_row(
            location_id=payload.location_id,
            timestamp=payload.timestamp,
            is_holiday=payload.is_holiday,
            temperature_c=payload.temperature_c,
            precipitation_mm=payload.precipitation_mm,
        )
        raw_pred = loaded.model.predict(features)[0]
        predicted_demand = max(0.0, round(float(raw_pred), 2))
    except Exception as e:  # noqa: BLE001 - want to log + 500 any inference failure
        app_logger.exception("[%s] Prediction failed during inference", request_id)
        raise HTTPException(status_code=500, detail=f"Inference error: {e}") from e

    latency_ms = round((time.time() - t0) * 1000, 2)

    response = PredictResponse(
        location_id=payload.location_id,
        timestamp=payload.timestamp,
        predicted_demand=predicted_demand,
        model_name=loaded.model_name,
        model_version=loaded.model_version,
        horizon_minutes=loaded.horizon_minutes,
        request_id=request_id,
    )

    log_prediction(
        {
            "request_id": request_id,
            "location_id": payload.location_id,
            "timestamp": payload.timestamp.isoformat(),
            "predicted_demand": predicted_demand,
            "model_name": loaded.model_name,
            "model_version": loaded.model_version,
            "latency_ms": latency_ms,
            "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    )
    app_logger.info(
        "[%s] /predict zone=%s ts=%s -> %.2f rides (%.1fms)",
        request_id,
        payload.location_id,
        payload.timestamp,
        predicted_demand,
        latency_ms,
    )

    return response
