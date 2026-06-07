"""
api/main.py
───────────
FastAPI application exposing prediction endpoints.

Endpoints:
  GET  /                        → health check
  GET  /predict/next            → predict next hour (uses live weather)
  POST /predict/custom          → predict for custom feature inputs
  GET  /history?hours=24        → last N hours of predictions + actuals
  GET  /metrics                 → model performance summary
  GET  /features/importance     → XGBoost feature importances
  POST /retrain                 → manually trigger retraining
"""

import os
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger
from sqlalchemy.orm import Session
from dotenv import load_dotenv

from database import init_db, get_db, PredictionRecord, RawLoadRecord
from pipeline.fetcher import fetch_current_weather
from models.predictor import predict_next_hour, get_recent_mape, PredictionResult

load_dotenv()


# ── Lifespan (startup/shutdown) ───────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise DB on startup."""
    init_db()
    logger.info("⚡ Electricity Forecaster API started.")
    yield
    logger.info("API shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "Real-Time Electricity Demand Forecaster",
    description = "Predicts next-hour grid load using live weather + XGBoost.",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class PredictionOut(BaseModel):
    timestamp_utc:   str
    predicted_mw:    float
    confidence_low:  float
    confidence_high: float
    model_version:   str
    top_features:    list[dict]
    warning:         Optional[str] = None


class CustomPredictIn(BaseModel):
    temperature_c:  float = Field(15.0,   description="Temperature in °C")
    humidity_pct:   float = Field(65.0,   description="Relative humidity %")
    wind_speed_ms:  float = Field( 3.0,   description="Wind speed m/s")
    hour:           Optional[int]   = None
    is_weekend:     Optional[int]   = None
    is_holiday:     Optional[int]   = None


class HistoryRecord(BaseModel):
    timestamp_utc:   str
    predicted_mw:    float
    actual_mw:       Optional[float]
    abs_error_mw:    Optional[float]
    mape_pct:        Optional[float]


class MetricsOut(BaseModel):
    recent_mape_7d:    Optional[float]
    recent_mape_24h:   Optional[float]
    total_predictions: int
    resolved_predictions: int
    model_version:     str


class FeatureImportance(BaseModel):
    feature:    str
    importance: float


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def health_check():
    return {
        "status":    "ok",
        "service":   "Electricity Demand Forecaster",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/predict/next", response_model=PredictionOut, tags=["Prediction"])
def predict_next(db: Session = Depends(get_db)):
    """
    Predict next-hour grid load using live weather from Open-Meteo.
    Requires at least 170 hours of historical data in the database.
    """
    weather = fetch_current_weather()
    result  = predict_next_hour(weather=weather, db=db)

    if result is None:
        raise HTTPException(
            status_code=503,
            detail="Not enough historical data yet. "
                   "Collect at least 170 hours of data first."
        )

    return PredictionOut(
        timestamp_utc   = result.timestamp_utc.isoformat(),
        predicted_mw    = result.predicted_mw,
        confidence_low  = result.confidence_low,
        confidence_high = result.confidence_high,
        model_version   = result.model_version,
        top_features    = result.top_features,
        warning         = result.warning,
    )


@app.post("/predict/custom", response_model=PredictionOut, tags=["Prediction"])
def predict_custom(payload: CustomPredictIn, db: Session = Depends(get_db)):
    """
    Predict with custom weather/context inputs.
    Useful for 'what-if' scenarios (e.g., what if temp drops to 0°C?).
    """
    weather = {
        "temperature_c": payload.temperature_c,
        "humidity_pct":  payload.humidity_pct,
        "wind_speed_ms": payload.wind_speed_ms,
    }
    result = predict_next_hour(weather=weather, db=db)

    if result is None:
        raise HTTPException(status_code=503, detail="Insufficient history for prediction.")

    return PredictionOut(
        timestamp_utc   = result.timestamp_utc.isoformat(),
        predicted_mw    = result.predicted_mw,
        confidence_low  = result.confidence_low,
        confidence_high = result.confidence_high,
        model_version   = result.model_version,
        top_features    = result.top_features,
    )


@app.get("/history", response_model=list[HistoryRecord], tags=["Data"])
def get_history(
    hours: int = Query(24, ge=1, le=720, description="Look-back window in hours"),
    db: Session = Depends(get_db),
):
    """Return the last N hours of predictions and resolved actuals."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    records = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.timestamp_utc >= cutoff)
        .order_by(PredictionRecord.timestamp_utc.desc())
        .all()
    )
    return [
        HistoryRecord(
            timestamp_utc  = r.timestamp_utc.isoformat(),
            predicted_mw   = r.predicted_mw,
            actual_mw      = r.actual_mw,
            abs_error_mw   = r.abs_error_mw,
            mape_pct       = r.mape_pct,
        )
        for r in records
    ]


@app.get("/raw", tags=["Data"])
def get_raw_data(
    hours: int = Query(48, ge=1, le=720),
    db: Session = Depends(get_db),
):
    """Return raw load + weather observations."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    records = (
        db.query(RawLoadRecord)
        .filter(RawLoadRecord.timestamp_utc >= cutoff)
        .order_by(RawLoadRecord.timestamp_utc.desc())
        .all()
    )
    return [
        {
            "timestamp_utc": r.timestamp_utc.isoformat(),
            "load_mw":       r.load_mw,
            "temperature_c": r.temperature_c,
            "humidity_pct":  r.humidity_pct,
            "wind_speed_ms": r.wind_speed_ms,
        }
        for r in records
    ]


@app.get("/metrics", response_model=MetricsOut, tags=["Monitoring"])
def get_metrics(db: Session = Depends(get_db)):
    """Model performance summary."""
    total  = db.query(PredictionRecord).count()
    resolved = db.query(PredictionRecord).filter(
        PredictionRecord.actual_mw.isnot(None)
    ).count()

    return MetricsOut(
        recent_mape_7d       = get_recent_mape(db, hours=168),
        recent_mape_24h      = get_recent_mape(db, hours=24),
        total_predictions    = total,
        resolved_predictions = resolved,
        model_version        = "xgboost_active",
    )


@app.get("/features/importance", response_model=list[FeatureImportance], tags=["Model"])
def get_feature_importance():
    """XGBoost feature importance scores."""
    try:
        from models.predictor import get_model
        from models.trainer import load_feature_cols

        model, feature_cols = get_model()
        importances = model.feature_importances_

        result = sorted(
            [
                {"feature": name, "importance": round(float(imp), 5)}
                for name, imp in zip(feature_cols, importances)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model not loaded: {e}")


@app.post("/retrain", tags=["Model"])
def trigger_retrain(background_tasks: BackgroundTasks):
    """
    Manually trigger model retraining in the background.
    Returns immediately; check /metrics for updated MAPE after a few minutes.
    """
    from pipeline.scheduler import job_weekly_retrain
    background_tasks.add_task(job_weekly_retrain)
    return {"status": "Retraining started in background. Check /metrics in a few minutes."}


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host   = os.getenv("API_HOST", "0.0.0.0"),
        port   = int(os.getenv("API_PORT", "8000")),
        reload = True,
    )
