"""
pipeline/scheduler.py
─────────────────────
APScheduler orchestrates the live pipeline:

  Every HOUR  → fetch weather + load → predict next hour → backfill actuals
  Every WEEK  → check drift → retrain if MAPE degraded → promote new model
  On startup  → run one immediate cycle to verify everything works
"""

import os
import sys
from datetime import datetime, timezone
from loguru import logger
from dotenv import load_dotenv
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.cron import CronTrigger
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED

load_dotenv()

FETCH_INTERVAL_MINUTES = int(os.getenv("FETCH_INTERVAL_MINUTES", "60"))
RETRAIN_INTERVAL_HOURS = int(os.getenv("RETRAIN_INTERVAL_HOURS", "168"))
MAPE_THRESHOLD         = float(os.getenv("MAPE_THRESHOLD", "5.0"))


# ── Job: hourly snapshot ──────────────────────────────────────────────────────

def job_hourly_snapshot():
    """
    Called every hour:
    1. Fetch current weather (Open-Meteo)
    2. Fetch current grid load (EIA)
    3. Store raw snapshot to DB
    4. Backfill actuals for previous predictions
    5. Make next-hour prediction
    """
    logger.info(f"\n{'─'*55}")
    logger.info(f"⏰ Hourly job started: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")

    try:
        # Import here to avoid circular imports at module load time
        from pipeline.fetcher import fetch_current_weather, fetch_and_store_snapshot
        from models.predictor import predict_next_hour, backfill_actuals
        from database import SessionLocal

        db = SessionLocal()
        try:
            # 1 + 2 + 3: Fetch and store
            snapshot = fetch_and_store_snapshot(db)

            # 4: Fill in actuals for past predictions
            backfill_actuals(db)

            # 5: Predict
            if snapshot:
                weather = {
                    "temperature_c": snapshot.get("temperature_c", 20.0),
                    "humidity_pct":  snapshot.get("humidity_pct",  65.0),
                    "wind_speed_ms": snapshot.get("wind_speed_ms",  3.0),
                }
            else:
                # Even if load fetch failed, try to predict with fresh weather
                weather = fetch_current_weather()

            result = predict_next_hour(weather=weather, db=db)
            if result:
                logger.success(
                    f"🔮 Next-hour prediction: {result.predicted_mw:,.0f} MW "
                    f"[{result.confidence_low:,.0f}–{result.confidence_high:,.0f}]"
                )
        finally:
            db.close()

    except Exception as e:
        logger.error(f"❌ Hourly job failed: {e}", exc_info=True)


# ── Job: weekly retrain ───────────────────────────────────────────────────────

def job_weekly_retrain():
    """
    Called once a week:
    1. Check recent MAPE — if < threshold, skip retraining
    2. Pull last 90 days of stored data
    3. Retrain XGBoost
    4. Compare new MAPE vs current model
    5. Promote new model only if it's better
    """
    logger.info(f"\n{'═'*55}")
    logger.info(f"🔁 Weekly retrain job started: {datetime.now(timezone.utc)}")

    try:
        from models.predictor import get_recent_mape, reload_model
        from models.trainer import train_xgboost, save_model, save_feature_cols
        from pipeline.features import build_full_feature_matrix, FEATURE_COLS
        from database import SessionLocal, RawLoadRecord
        import pandas as pd
        from datetime import timedelta

        db = SessionLocal()
        try:
            # ── 1. Check if retraining is needed ─────────────────────────────
            recent_mape = get_recent_mape(db, hours=168)
            if recent_mape is not None and recent_mape < MAPE_THRESHOLD:
                logger.info(
                    f"✅ Recent MAPE ({recent_mape:.2f}%) is below threshold "
                    f"({MAPE_THRESHOLD}%). Skipping retrain."
                )
                return

            logger.info(
                f"⚠️  Recent MAPE: {recent_mape:.2f}% — triggering retrain "
                f"(threshold: {MAPE_THRESHOLD}%)"
                if recent_mape else "No recent MAPE — running initial retrain."
            )

            # ── 2. Pull training data from DB ─────────────────────────────────
            cutoff = datetime.now(timezone.utc) - timedelta(days=90)
            records = (
                db.query(RawLoadRecord)
                .filter(RawLoadRecord.timestamp_utc >= cutoff)
                .order_by(RawLoadRecord.timestamp_utc)
                .all()
            )

            if len(records) < 500:
                logger.warning(f"⚠️  Only {len(records)} rows in DB. Need 500+ for retrain.")
                return

            df = pd.DataFrame([{
                "timestamp_utc": r.timestamp_utc,
                "load_mw":       r.load_mw,
                "temperature_c": r.temperature_c or 15.0,
                "humidity_pct":  r.humidity_pct  or 65.0,
                "wind_speed_ms": r.wind_speed_ms or  3.0,
            } for r in records])

            # ── 3. Build features + retrain ───────────────────────────────────
            feature_df = build_full_feature_matrix(df)
            run_name   = f"retrain_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}"
            new_model, new_metrics = train_xgboost(
                feature_df, test_months=1, run_name=run_name
            )

            # ── 4+5. Promote if better ────────────────────────────────────────
            new_mape = new_metrics["test_mape"]
            if recent_mape is None or new_mape < recent_mape * 1.05:
                save_model(new_model, "xgboost_active")
                avail_cols = [c for c in FEATURE_COLS if c in feature_df.columns]
                save_feature_cols(avail_cols)
                reload_model()
                logger.success(
                    f"🚀 New model promoted! MAPE: {new_mape:.2f}% "
                    f"(was: {recent_mape:.2f}%)"
                )
            else:
                logger.info(
                    f"🔁 New model not better ({new_mape:.2f}% vs {recent_mape:.2f}%). "
                    f"Keeping current model."
                )

        finally:
            db.close()

    except Exception as e:
        logger.error(f"❌ Retrain job failed: {e}", exc_info=True)


# ── Scheduler setup ───────────────────────────────────────────────────────────

def on_job_error(event):
    logger.error(f"❌ Job {event.job_id} crashed: {event.exception}")


def on_job_success(event):
    logger.debug(f"✅ Job {event.job_id} completed in {event.retval}")


def start_scheduler(run_now: bool = True):
    """
    Start the APScheduler with two jobs.
    Blocks the calling thread — run in a separate process or thread for FastAPI.
    """
    from database import init_db
    init_db()

    scheduler = BlockingScheduler(timezone="UTC")

    scheduler.add_listener(on_job_error,   EVENT_JOB_ERROR)
    scheduler.add_listener(on_job_success, EVENT_JOB_EXECUTED)

    # Hourly fetch + predict
    scheduler.add_job(
        func     = job_hourly_snapshot,
        trigger  = IntervalTrigger(minutes=FETCH_INTERVAL_MINUTES),
        id       = "hourly_snapshot",
        name     = "Hourly fetch + predict",
        max_instances = 1,
        coalesce = True,
    )

    # Weekly retrain (every Sunday at 02:00 UTC)
    scheduler.add_job(
        func    = job_weekly_retrain,
        trigger = CronTrigger(day_of_week="sun", hour=2, minute=0),
        id      = "weekly_retrain",
        name    = "Weekly model retrain",
        max_instances = 1,
        coalesce = True,
    )

    # Run immediately on startup
    if run_now:
        logger.info("▶️  Running immediate startup cycle...")
        job_hourly_snapshot()

    logger.info(
        f"\n{'═'*55}\n"
        f"  ⏰ Scheduler started\n"
        f"  Hourly job  → every {FETCH_INTERVAL_MINUTES} min\n"
        f"  Retrain job → every Sunday 02:00 UTC\n"
        f"{'═'*55}\n"
    )
    scheduler.start()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    start_scheduler(run_now=True)
