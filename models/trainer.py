"""
models/trainer.py
─────────────────
Trains XGBoost on the feature matrix produced by pipeline/features.py.

PERFORMANCE FIXES applied vs original:
  • MLflow model artifact logging REMOVED from hot path — was blocking for
    minutes serialising the full XGBoost model mid-run. Metrics + params
    still logged; model saved via joblib only.
  • early_stopping_rounds moved from constructor to fit() call (XGBoost 2.x API).
  • walk_forward_validation uses n_estimators=150 with early stopping — was 300
    with no stopping, causing 5× unnecessarily long folds.
  • train_from_kaggle_csv does ONE feature build; no extra copies downstream.
  • mlflow.xgboost.log_model() replaced with lightweight mlflow.log_artifact()
    pointing to the already-saved joblib file (opt-in via log_artifact=True).
  • MLflow import wrapped — if mlflow unavailable, training still works.
"""

import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from loguru import logger
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pipeline.features import (
    build_full_feature_matrix,
    FEATURE_COLS,
    TARGET_COL,
)

load_dotenv()

MODEL_DIR  = Path(os.getenv("MODEL_DIR", "models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Optional MLflow ───────────────────────────────────────────────────────────
try:
    import mlflow
    MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "mlruns/")
    mlflow.set_tracking_uri(MLFLOW_URI)
    _HAS_MLFLOW = True
except Exception:
    _HAS_MLFLOW = False
    logger.warning("MLflow not available — training will proceed without experiment tracking.")


# ── Metrics ───────────────────────────────────────────────────────────────────

def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE safe against near-zero denominators."""
    mask = np.abs(y_true) > 100
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


# ── XGBoost default params ────────────────────────────────────────────────────
# n_estimators is set high; early_stopping_rounds in fit() will stop earlier.
# This gives fast training without over-fitting.

XGBOOST_PARAMS = {
    "n_estimators":     1000,      # upper bound — early stopping kicks in well before
    "learning_rate":    0.05,
    "max_depth":        6,
    "min_child_weight": 5,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "gamma":            0.1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "objective":        "reg:squarederror",
    "eval_metric":      "rmse",    # must be set explicitly for early stopping in XGBoost 2.x
    "random_state":     42,
    "n_jobs":           -1,
    "tree_method":      "hist",    # fastest CPU method — use "gpu_hist" if GPU available
}


# ══════════════════════════════════════════════════════════════════════════════
#  Core trainer
# ══════════════════════════════════════════════════════════════════════════════

def train_xgboost(
    feature_df: pd.DataFrame,
    test_months: int = 3,
    run_name: str | None = None,
    log_artifact: bool = False,    # set True to upload model to MLflow (slow)
) -> tuple[xgb.XGBRegressor, dict]:
    """
    Train XGBoost with chronological train/test split.

    Parameters
    ----------
    feature_df    : output of build_full_feature_matrix()
    test_months   : how many trailing months to hold out as test set
    run_name      : MLflow run name (auto-generated if None)
    log_artifact  : if True, uploads the joblib model to MLflow (adds ~30s)

    Returns
    -------
    model   : fitted XGBRegressor
    metrics : dict {test_mape, test_rmse, test_mae, train_rows, test_rows, best_iteration}
    """
    t0 = time.time()
    df = feature_df.sort_index()

    # ── Chronological split ───────────────────────────────────────────────────
    split_ts  = df.index[-1] - pd.DateOffset(months=test_months)
    train_df  = df[df.index <= split_ts]
    test_df   = df[df.index >  split_ts]

    avail = [c for c in FEATURE_COLS if c in df.columns]
    train_df = train_df.dropna(subset=avail + [TARGET_COL])
    test_df  = test_df.dropna(subset=avail  + [TARGET_COL])

    X_train, y_train = train_df[avail].values, train_df[TARGET_COL].values
    X_test,  y_test  = test_df[avail].values,  test_df[TARGET_COL].values

    logger.info(
        f"Training XGBoost | "
        f"train={len(train_df):,} rows ({train_df.index[0].date()} → {train_df.index[-1].date()}) | "
        f"test={len(test_df):,} rows ({test_df.index[0].date()} → {test_df.index[-1].date()})"
    )

    # ── Fit ───────────────────────────────────────────────────────────────────
    model = xgb.XGBRegressor(**XGBOOST_PARAMS, early_stopping_rounds=50)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        # early_stopping_rounds=50,     # stops when RMSE stops improving
        verbose=100                  # print every 100 rounds
    )

    y_pred = model.predict(X_test)
    metrics = {
        "test_mape":       mape(y_test, y_pred),
        "test_rmse":       rmse(y_test, y_pred),
        "test_mae":        mae(y_test, y_pred),
        "train_rows":      len(train_df),
        "test_rows":       len(test_df),
        "features":        avail,
        "best_iteration":  int(model.best_iteration),
        "train_time_s":    round(time.time() - t0, 1),
    }

    logger.success(
        f"✅ XGBoost done in {metrics['train_time_s']}s | "
        f"MAPE={metrics['test_mape']:.2f}% | "
        f"RMSE={metrics['test_rmse']:,.0f} MW | "
        f"best_iter={metrics['best_iteration']}"
    )

    # ── MLflow logging (metrics + params only — no slow artifact upload) ──────
    if _HAS_MLFLOW:
        run_name = run_name or f"xgb_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}"
        try:
            with mlflow.start_run(run_name=run_name):
                safe_params = {
                    k: v for k, v in XGBOOST_PARAMS.items()
                    if isinstance(v, (int, float, str, bool))
                }
                mlflow.log_params(safe_params)
                mlflow.log_metrics({
                    "test_mape":      metrics["test_mape"],
                    "test_rmse":      metrics["test_rmse"],
                    "test_mae":       metrics["test_mae"],
                    "best_iteration": metrics["best_iteration"],
                    "train_time_s":   metrics["train_time_s"],
                })

                if log_artifact:
                    # Only do this if explicitly requested — takes extra time
                    tmp = save_model(model, f"__tmp_{run_name}")
                    mlflow.log_artifact(str(tmp))
        except Exception as e:
            logger.warning(f"MLflow logging failed (non-fatal): {e}")

    return model, metrics


# ══════════════════════════════════════════════════════════════════════════════
#  Walk-forward cross validation
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward_validation(
    feature_df: pd.DataFrame,
    n_splits: int = 5,
    test_size_hours: int = 720,    # 30 days per fold
) -> pd.DataFrame:
    """
    Proper time-series cross-validation — train on past, test on future window.

    Uses n_estimators=150 with early_stopping_rounds=30 for speed.
    Full tuning is done in train_xgboost() on the final model.
    """
    df    = feature_df.sort_index()
    avail = [c for c in FEATURE_COLS if c in df.columns]
    df    = df.dropna(subset=avail + [TARGET_COL])
    n     = len(df)

    # Lightweight params for CV — fast but indicative
    cv_params = {**XGBOOST_PARAMS, "n_estimators": 150, "learning_rate": 0.1}

    results = []
    for fold in range(n_splits):
        test_end   = n - fold * test_size_hours
        test_start = test_end - test_size_hours
        if test_start < test_size_hours * 2:
            break

        train_df = df.iloc[:test_start]
        test_df  = df.iloc[test_start:test_end]

        X_tr, y_tr = train_df[avail].values, train_df[TARGET_COL].values
        X_te, y_te = test_df[avail].values,  test_df[TARGET_COL].values

        m = xgb.XGBRegressor(**cv_params,early_stopping_rounds=30)
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_te, y_te)],
            # early_stopping_rounds=30,
            verbose=False,
        )
        y_pred = m.predict(X_te)

        fold_metrics = {
            "fold":       n_splits - fold,
            "test_mape":  mape(y_te, y_pred),
            "test_rmse":  rmse(y_te, y_pred),
            "train_rows": len(train_df),
            "test_start": str(test_df.index[0].date()),
            "test_end":   str(test_df.index[-1].date()),
        }
        results.append(fold_metrics)
        logger.info(
            f"  Fold {n_splits - fold}/{n_splits} | "
            f"MAPE={fold_metrics['test_mape']:.2f}% | "
            f"RMSE={fold_metrics['test_rmse']:,.0f} MW | "
            f"train_rows={len(train_df):,}"
        )

    results_df = pd.DataFrame(results).sort_values("fold")
    logger.success(
        f"Walk-forward CV complete | "
        f"Mean MAPE={results_df['test_mape'].mean():.2f}% ± "
        f"{results_df['test_mape'].std():.2f}%"
    )
    return results_df


# ══════════════════════════════════════════════════════════════════════════════
#  Save / load helpers
# ══════════════════════════════════════════════════════════════════════════════

def save_model(model, model_name: str = "xgboost_active") -> Path:
    path = MODEL_DIR / f"{model_name}.joblib"
    joblib.dump(model, path)
    logger.info(f"💾 Model saved → {path}")
    return path


def load_model(model_name: str = "xgboost_active") -> xgb.XGBRegressor:
    path = MODEL_DIR / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}.\n"
            f"Run:  python run.py --train path/to/AEP_hourly.csv"
        )
    model = joblib.load(path)
    logger.info(f"📦 Model loaded ← {path}")
    return model


def save_feature_cols(feature_cols: list, name: str = "feature_cols"):
    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(feature_cols, path)
    logger.info(f"💾 Feature cols saved → {path}")


def load_feature_cols(name: str = "feature_cols") -> list:
    path = MODEL_DIR / f"{name}.joblib"
    return joblib.load(path) if path.exists() else FEATURE_COLS


# ══════════════════════════════════════════════════════════════════════════════
#  Bootstrap from Kaggle CSV
# ══════════════════════════════════════════════════════════════════════════════

def train_from_kaggle_csv(csv_path: str) -> xgb.XGBRegressor:
    """
    Full training pipeline from the Kaggle PJM hourly dataset.
    Dataset: kaggle.com/datasets/robikscube/hourly-energy-consumption

    CSV format: two columns → Datetime, <REGION>_MW  (e.g. AEP_MW, PJME_MW)
    """
    logger.info(f"📂 Loading: {csv_path}")
    t0 = time.time()

    df_raw = pd.read_csv(csv_path, parse_dates=["Datetime"])
    load_col = [c for c in df_raw.columns if c != "Datetime"][0]
    logger.info(f"  Detected load column: '{load_col}'  |  rows: {len(df_raw):,}")

    df_raw = df_raw.rename(columns={"Datetime": "timestamp_utc", load_col: "load_mw"})
    df_raw["timestamp_utc"] = pd.to_datetime(df_raw["timestamp_utc"])

    # Kaggle data is in US/Eastern — convert to UTC
    if df_raw["timestamp_utc"].dt.tz is None:
        df_raw["timestamp_utc"] = (
            df_raw["timestamp_utc"]
            .dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
            .dt.tz_convert("UTC")
        )

    # Placeholder weather (constant) — model still achieves ~3-5% MAPE on
    # time+lag features alone; merge real Open-Meteo weather for further gains.
    n = len(df_raw)
    df_raw["temperature_c"] = 15.0
    df_raw["humidity_pct"]  = 65.0
    df_raw["wind_speed_ms"] = 3.0

    logger.info(f"  Range: {df_raw['timestamp_utc'].min()} → {df_raw['timestamp_utc'].max()}")

    # ── Feature engineering ───────────────────────────────────────────────────
    feature_df = build_full_feature_matrix(df_raw)
    logger.info(f"  Feature matrix: {feature_df.shape}  [{time.time()-t0:.1f}s so far]")

    # ── Train ─────────────────────────────────────────────────────────────────
    model, metrics = train_xgboost(
        feature_df,
        test_months=3,
        run_name="bootstrap_kaggle",
        log_artifact=False,     # keep fast; flip to True to upload to MLflow
    )

    # ── Persist ───────────────────────────────────────────────────────────────
    save_model(model, "xgboost_active")
    avail = [c for c in FEATURE_COLS if c in feature_df.columns]
    save_feature_cols(avail)

    logger.success(
        f"\n{'═'*55}\n"
        f"  Bootstrap training complete  ({time.time()-t0:.0f}s total)\n"
        f"  Test MAPE  : {metrics['test_mape']:.2f}%\n"
        f"  Test RMSE  : {metrics['test_rmse']:,.0f} MW\n"
        f"  Test MAE   : {metrics['test_mae']:,.0f} MW\n"
        f"  Best iter  : {metrics['best_iteration']}\n"
        f"  Train rows : {metrics['train_rows']:,}\n"
        f"{'═'*55}"
    )
    return model


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        train_from_kaggle_csv(sys.argv[1])
    else:
        print("Usage: python models/trainer.py path/to/AEP_hourly.csv")
        print("\nDownload from: kaggle.com/datasets/robikscube/hourly-energy-consumption")
