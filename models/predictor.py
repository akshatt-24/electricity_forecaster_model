"""
models/predictor.py
───────────────────
Wraps the trained XGBoost model for live inference.

FIXES applied:
  • feature_row.get() replaced with proper DataFrame column access
  • Imports aligned to root-level database.py (RawLoadRecord, PredictionRecord)
  • Removed reference to non-existent FeatureRecord
  • Simplified top_features extraction — no fragile column indexing
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from loguru import logger

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.trainer import load_model, load_feature_cols
from pipeline.features import prepare_prediction_row, FEATURE_COLS
from database import RawLoadRecord, PredictionRecord, SessionLocal


@dataclass
class PredictionResult:
    timestamp_utc:   datetime
    predicted_mw:    float
    confidence_low:  float
    confidence_high: float
    model_version:   str
    top_features:    list = field(default_factory=list)
    warning:         str  = None


# ── Model singleton — loaded once, reused across all requests ─────────────────
_model        = None
_feature_cols = []
_residual_std = 3000.0    # fallback CI width in MW; updated after retrain


def get_model():
    global _model, _feature_cols
    if _model is None:
        _model        = load_model("xgboost_active")
        _feature_cols = load_feature_cols()
    return _model, _feature_cols


def reload_model():
    """Force reload from disk after retraining."""
    global _model, _feature_cols
    _model        = None
    _feature_cols = []
    return get_model()


# ── Load history from DB ──────────────────────────────────────────────────────

def get_load_history(db, hours: int = 200) -> pd.Series:
    """
    Pull last `hours` load readings from DB.
    Returns pd.Series indexed by UTC-aware Timestamp.
    """
    records = (
        db.query(RawLoadRecord)
        .order_by(RawLoadRecord.timestamp_utc.desc())
        .limit(hours)
        .all()
    )
    if not records:
        return pd.Series(dtype=float)

    data = {
        pd.Timestamp(r.timestamp_utc, tz="UTC"): r.load_mw
        for r in records
        if r.load_mw is not None
    }
    return pd.Series(data).sort_index()


# ── Core prediction ───────────────────────────────────────────────────────────

def predict_next_hour(weather: dict, db=None) -> "PredictionResult | None":
    """
    Predict load for the next full hour.

    Args:
        weather : {"temperature_c": float, "humidity_pct": float, "wind_speed_ms": float}
        db      : SQLAlchemy session (opens its own if None)

    Returns PredictionResult or None if not enough history.
    """
    close_db = db is None
    if close_db:
        db = SessionLocal()

    try:
        model, feature_cols = get_model()

        # Predict FOR the next full hour
        now           = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        prediction_ts = now + timedelta(hours=1)

        load_history = get_load_history(db, hours=200)
        if len(load_history) < 170:
            logger.warning(
                f"Only {len(load_history)} history rows in DB — need 170. "
                "Collecting data. Check back after more hourly cycles."
            )
            return None

        feature_row = prepare_prediction_row(
            current_time=prediction_ts,
            weather=weather,
            load_history=load_history,
        )
        if feature_row is None or feature_row.empty:
            return None

        # Use only columns the model was trained on
        avail = [c for c in feature_cols if c in feature_row.columns]
        X     = feature_row[avail].values.astype(np.float32)

        predicted_mw    = float(model.predict(X)[0])
        predicted_mw    = max(predicted_mw, 0.0)

        ci_half          = 1.28 * _residual_std          # ~80% interval
        confidence_low   = max(predicted_mw - ci_half, 0.0)
        confidence_high  = predicted_mw + ci_half

        # Top features — safe column-by-column access
        def _get(col):
            if col in feature_row.columns:
                v = feature_row[col].iloc[0]
                return round(float(v), 1) if not np.isnan(v) else None
            return None

        top_features = [
            {"name": "lag_1h",        "value": _get("lag_1h")},
            {"name": "lag_24h",       "value": _get("lag_24h")},
            {"name": "temperature_c", "value": weather.get("temperature_c")},
            {"name": "hour_sin",      "value": _get("hour_sin")},
            {"name": "is_weekend",    "value": int(prediction_ts.weekday() >= 5)},
        ]

        result = PredictionResult(
            timestamp_utc   = prediction_ts,
            predicted_mw    = round(predicted_mw, 1),
            confidence_low  = round(confidence_low, 1),
            confidence_high = round(confidence_high, 1),
            model_version   = "xgboost_active",
            top_features    = top_features,
        )

        logger.info(
            f"Prediction for {prediction_ts}: "
            f"{predicted_mw:,.0f} MW  "
            f"[{confidence_low:,.0f} – {confidence_high:,.0f}]"
        )

        _save_prediction(db, result)
        return result

    finally:
        if close_db:
            db.close()


def _save_prediction(db, result: PredictionResult):
    """Insert or update prediction record."""
    existing = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.timestamp_utc == result.timestamp_utc)
        .first()
    )
    if existing:
        existing.predicted_mw    = result.predicted_mw
        existing.confidence_low  = result.confidence_low
        existing.confidence_high = result.confidence_high
        existing.model_version   = result.model_version
    else:
        db.add(PredictionRecord(
            timestamp_utc   = result.timestamp_utc,
            predicted_mw    = result.predicted_mw,
            confidence_low  = result.confidence_low,
            confidence_high = result.confidence_high,
            model_version   = result.model_version,
        ))
    db.commit()


# ── Backfill actuals ──────────────────────────────────────────────────────────

def backfill_actuals(db=None):
    """
    Match raw load records against pending predictions and compute error metrics.
    Called once per hourly cycle after new data is stored.
    """
    close_db = db is None
    if close_db:
        db = SessionLocal()
    try:
        pending = (
            db.query(PredictionRecord)
            .filter(PredictionRecord.actual_mw.is_(None))
            .all()
        )
        updated = 0
        for pred in pending:
            raw = (
                db.query(RawLoadRecord)
                .filter(RawLoadRecord.timestamp_utc == pred.timestamp_utc)
                .first()
            )
            if raw and raw.load_mw:
                pred.actual_mw    = raw.load_mw
                pred.abs_error_mw = abs(raw.load_mw - pred.predicted_mw)
                if raw.load_mw > 100:
                    pred.mape_pct = abs((raw.load_mw - pred.predicted_mw) / raw.load_mw) * 100
                updated += 1
        if updated:
            db.commit()
            logger.info(f"Backfilled actuals for {updated} prediction(s).")
    finally:
        if close_db:
            db.close()


# ── Recent MAPE ───────────────────────────────────────────────────────────────

def get_recent_mape(db=None, hours: int = 168):
    """Returns mean MAPE % over last `hours` resolved predictions, or None."""
    close_db = db is None
    if close_db:
        db = SessionLocal()
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        rows   = (
            db.query(PredictionRecord.mape_pct)
            .filter(
                PredictionRecord.mape_pct.isnot(None),
                PredictionRecord.timestamp_utc >= cutoff,
            )
            .all()
        )
        if not rows:
            return None
        return float(np.mean([r.mape_pct for r in rows]))
    finally:
        if close_db:
            db.close()
