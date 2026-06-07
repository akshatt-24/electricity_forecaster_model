"""
run.py — Master entry point
────────────────────────────
Runs all three services concurrently:
  1. FastAPI    (port 8000)
  2. Streamlit  (port 8501)
  3. APScheduler (background thread)

Usage:
  python run.py                    # start all services
  python run.py --train data.csv   # train first, then start
  python run.py --api-only         # only FastAPI (no scheduler)
"""

import sys
import os
import time
import argparse
import threading
import subprocess
from loguru import logger
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_fastapi():
    """Start FastAPI server in a subprocess."""
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host   = os.getenv("API_HOST", "0.0.0.0"),
        port   = int(os.getenv("API_PORT", "8000")),
        reload = False,
        log_level = "info",
    )


def run_streamlit():
    """Start Streamlit dashboard in a subprocess."""
    port = os.getenv("DASHBOARD_PORT", "8501")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "dashboard/app.py",
        "--server.port", port,
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ])


def run_scheduler():
    """Start APScheduler in a blocking thread."""
    from pipeline.scheduler import start_scheduler
    start_scheduler(run_now=True)


def train_and_exit(csv_path: str):
    """Train from Kaggle CSV and exit."""
    from database import init_db
    from models.trainer import train_from_kaggle_csv

    init_db()
    logger.info(f"📂 Training from: {csv_path}")
    train_from_kaggle_csv(csv_path)
    logger.success("Training complete. Run `python run.py` to start the live pipeline.")


def main():
    parser = argparse.ArgumentParser(description="Electricity Demand Forecaster")
    parser.add_argument("--train",    type=str, help="Path to Kaggle CSV for bootstrap training")
    parser.add_argument("--api-only", action="store_true", help="Run only FastAPI (no scheduler)")
    parser.add_argument("--no-dash",  action="store_true", help="Skip Streamlit dashboard")
    args = parser.parse_args()

    # ── Training mode ─────────────────────────────────────────────────────────
    if args.train:
        train_and_exit(args.train)
        return

    # ── Ensure DB is ready ────────────────────────────────────────────────────
    from database import init_db
    init_db()

    logger.info(
        "\n"
        "╔══════════════════════════════════════════════════╗\n"
        "║   ⚡ Electricity Demand Forecaster               ║\n"
        "║                                                  ║\n"
        "║   FastAPI   → http://localhost:8000              ║\n"
        "║   API docs  → http://localhost:8000/docs         ║\n"
        "║   Dashboard → http://localhost:8501              ║\n"
        "╚══════════════════════════════════════════════════╝"
    )

    threads = []

    # ── Scheduler thread ──────────────────────────────────────────────────────
    if not args.api_only:
        sched_thread = threading.Thread(
            target=run_scheduler,
            name="scheduler",
            daemon=True,
        )
        sched_thread.start()
        threads.append(sched_thread)
        time.sleep(2)   # let scheduler start first

    # ── Streamlit thread ──────────────────────────────────────────────────────
    if not args.no_dash:
        dash_thread = threading.Thread(
            target=run_streamlit,
            name="streamlit",
            daemon=True,
        )
        dash_thread.start()
        threads.append(dash_thread)

    # ── FastAPI (blocking — runs in main thread) ──────────────────────────────
    run_fastapi()


if __name__ == "__main__":
    main()
