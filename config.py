"""
config.py
---------
Central configuration loaded from environment variables / .env file.
Import this anywhere in the project: from config import cfg
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env if present (development). In production set env vars directly.
load_dotenv()

BASE_DIR = Path(__file__).parent


class Config:
    # ── API keys ──────────────────────────────────────────────
    EIA_API_KEY: str = os.getenv("EIA_API_KEY", "")

    # ── Grid / location ───────────────────────────────────────
    PJM_REGION: str = os.getenv("PJM_REGION", "PJM")
    WEATHER_LAT: float = float(os.getenv("WEATHER_LAT", "39.9526"))
    WEATHER_LON: float = float(os.getenv("WEATHER_LON", "-75.1652"))

    # ── Paths ─────────────────────────────────────────────────
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "models"
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'electricity.db'}")
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", str(BASE_DIR / "mlruns"))

    # ── Scheduler ─────────────────────────────────────────────
    PREDICTION_INTERVAL_MINUTES: int = int(os.getenv("PREDICTION_INTERVAL_MINUTES", "60"))
    RETRAIN_WINDOW_DAYS: int = int(os.getenv("RETRAIN_WINDOW_DAYS", "90"))

    # ── Serving ───────────────────────────────────────────────
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    # ── Model params ──────────────────────────────────────────
    # Lag hours to include as features
    LAG_HOURS: list = [1, 2, 3, 24, 48, 168]   # 168 = 1 week ago
    ROLLING_WINDOWS: list = [6, 24, 168]         # rolling mean windows

    # XGBoost defaults (tuned via notebooks/02_tune.ipynb)
    XGB_PARAMS: dict = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
    }

    def __post_init__(self):
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)


cfg = Config()

# Ensure directories exist on import
cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
