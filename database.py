"""
database.py — SQLAlchemy models + DB initialisation
All predictions, actuals, and model runs are stored here.
"""

from sqlalchemy import (
    create_engine, Column, Integer, Float,
    String, DateTime, Boolean, Text
)
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime, timezone
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/forecaster.db")

# Ensure data/ directory exists for SQLite
os.makedirs("data", exist_ok=True)

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ── Table 1: Raw fetched data ────────────────────────────────────────────────
class RawLoadRecord(Base):
    __tablename__ = "raw_load"

    id             = Column(Integer, primary_key=True, index=True)
    timestamp_utc  = Column(DateTime, unique=True, index=True, nullable=False)
    load_mw        = Column(Float, nullable=False)   # actual grid load
    temperature_c  = Column(Float)                   # weather feature
    humidity_pct   = Column(Float)
    wind_speed_ms  = Column(Float)
    source         = Column(String(50), default="EIA")  # EIA | PJM | MOCK
    fetched_at     = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# ── Table 2: Feature-engineered rows (model-ready) ──────────────────────────
class FeatureRecord(Base):
    __tablename__ = "features"

    id             = Column(Integer, primary_key=True, index=True)
    timestamp_utc  = Column(DateTime, unique=True, index=True, nullable=False)
    load_mw        = Column(Float)          # target (available after the fact)

    # Time features
    hour           = Column(Integer)
    day_of_week    = Column(Integer)        # 0=Mon … 6=Sun
    month          = Column(Integer)
    is_weekend     = Column(Boolean)
    is_holiday     = Column(Boolean)
    quarter        = Column(Integer)

    # Weather features
    temperature_c  = Column(Float)
    humidity_pct   = Column(Float)
    wind_speed_ms  = Column(Float)

    # Lag features (populated once enough history exists)
    lag_1h         = Column(Float)          # load 1 hour ago
    lag_24h        = Column(Float)          # load 24 hours ago (same hour yesterday)
    lag_168h       = Column(Float)          # load 168 hours ago (same hour last week)
    rolling_24h_mean = Column(Float)        # 24-hour rolling average
    rolling_168h_mean = Column(Float)       # 7-day rolling average


# ── Table 3: Predictions ────────────────────────────────────────────────────
class PredictionRecord(Base):
    __tablename__ = "predictions"

    id              = Column(Integer, primary_key=True, index=True)
    timestamp_utc   = Column(DateTime, unique=True, index=True, nullable=False)
    predicted_mw    = Column(Float, nullable=False)
    actual_mw       = Column(Float)                  # filled in later
    abs_error_mw    = Column(Float)                  # |actual - predicted|
    mape_pct        = Column(Float)                  # filled in later
    model_version   = Column(String(50))
    confidence_low  = Column(Float)                  # prediction interval low
    confidence_high = Column(Float)                  # prediction interval high
    created_at      = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# ── Table 4: Model run history ───────────────────────────────────────────────
class ModelRun(Base):
    __tablename__ = "model_runs"

    id            = Column(Integer, primary_key=True, index=True)
    run_id        = Column(String(100), unique=True)
    model_type    = Column(String(50))    # xgboost | prophet | ensemble
    trained_at    = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    train_rows    = Column(Integer)
    test_mape     = Column(Float)
    test_rmse     = Column(Float)
    is_active     = Column(Boolean, default=False)
    notes         = Column(Text)


def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
    print("✅ Database initialised.")


def get_db():
    """Dependency for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
