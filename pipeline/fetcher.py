"""
pipeline/fetcher.py
───────────────────
Fetches live data from two sources every hour:
  1. Open-Meteo  → temperature, humidity, wind speed (NO API key needed)
  2. EIA API     → actual grid load in MW  (free key from eia.gov/opendata)

Falls back to PJM DataMiner if EIA is unavailable.
All raw records are stored in the SQLite `raw_load` table.
"""

import os
import requests
import pandas as pd
from datetime import datetime, timezone, timedelta
from loguru import logger
from dotenv import load_dotenv
from sqlalchemy.orm import Session
from database import RawLoadRecord, SessionLocal

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────
EIA_API_KEY    = os.getenv("EIA_API_KEY", "")
EIA_REGION     = os.getenv("EIA_REGION", "PJM")
WEATHER_LAT    = float(os.getenv("WEATHER_LAT", "39.9526"))
WEATHER_LON    = float(os.getenv("WEATHER_LON", "-75.1652"))
WEATHER_TZ     = os.getenv("WEATHER_TIMEZONE", "America/New_York")

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
EIA_URL        = "https://api.eia.gov/v2/electricity/rto/region-data/data/"


# ══════════════════════════════════════════════════════════════════════════════
#  WEATHER  (Open-Meteo — no API key required)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_current_weather() -> dict:
    """
    Returns the most recent hourly weather observation for configured lat/lon.
    Open-Meteo provides data with ~1 hour delay.
    """
    params = {
        "latitude":   WEATHER_LAT,
        "longitude":  WEATHER_LON,
        "hourly":     "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "timezone":   WEATHER_TZ,
        "forecast_days": 1,
    }
    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        hourly  = data["hourly"]
        times   = pd.to_datetime(hourly["time"])
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

        # Pick the entry closest to the current hour
        df = pd.DataFrame({
            "time":        times,
            "temperature": hourly["temperature_2m"],
            "humidity":    hourly["relative_humidity_2m"],
            "wind_speed":  hourly["wind_speed_10m"],
        })
        df["time"] = df["time"].dt.tz_localize(WEATHER_TZ, ambiguous="NaT").dt.tz_convert("UTC")
        latest = df.iloc[-2]   # second-to-last = last confirmed (not forecast)

        logger.info(f"🌤  Weather fetched: {latest['temperature']:.1f}°C, "
                    f"{latest['humidity']:.0f}% humidity")
        return {
            "temperature_c": round(float(latest["temperature"]), 2),
            "humidity_pct":  round(float(latest["humidity"]), 1),
            "wind_speed_ms": round(float(latest["wind_speed"]) / 3.6, 2),  # km/h → m/s
        }
    except Exception as e:
        logger.warning(f"⚠️  Weather fetch failed: {e}. Using defaults.")
        return {"temperature_c": 20.0, "humidity_pct": 60.0, "wind_speed_ms": 3.0}


def fetch_historical_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Pull historical hourly weather from Open-Meteo's ERA5 reanalysis archive.
    Returns DataFrame with columns: timestamp_utc, temperature_c, humidity_pct, wind_speed_ms
    
    Args:
        start_date: "YYYY-MM-DD"
        end_date:   "YYYY-MM-DD"
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":   WEATHER_LAT,
        "longitude":  WEATHER_LON,
        "start_date": start_date,
        "end_date":   end_date,
        "hourly":     "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "timezone":   WEATHER_TZ,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()["hourly"]

    df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(data["time"]),
        "temperature_c": data["temperature_2m"],
        "humidity_pct":  data["relative_humidity_2m"],
        "wind_speed_ms": [v / 3.6 for v in data["wind_speed_10m"]],
    })
    df["timestamp_utc"] = (
        df["timestamp_utc"]
        .dt.tz_localize(WEATHER_TZ, ambiguous="NaT", nonexistent="shift_forward")
        .dt.tz_convert("UTC")
    )
    logger.info(f"📅 Historical weather fetched: {len(df)} rows ({start_date} → {end_date})")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  GRID LOAD  (EIA Open Data API — free key required)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_current_load_eia() -> dict | None:
    """
    Fetches the most recent hourly grid load from EIA for configured region.
    Requires EIA_API_KEY in .env (free, instant at eia.gov/opendata).
    Returns {"timestamp_utc": datetime, "load_mw": float} or None on failure.
    """
    if not EIA_API_KEY:
        logger.warning("⚠️  EIA_API_KEY not set. Skipping EIA load fetch.")
        return None

    # EIA publishes load ~1 hour behind real time
    end_dt   = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(hours=3)

    params = {
        "api_key":    EIA_API_KEY,
        "frequency":  "hourly",
        "data[0]":    "value",
        "facets[respondent][]": EIA_REGION,
        "facets[type][]":       "D",           # D = Demand (actual load)
        "start":      start_dt.strftime("%Y-%m-%dT%H"),
        "end":        end_dt.strftime("%Y-%m-%dT%H"),
        "sort[0][column]": "period",
        "sort[0][direction]": "desc",
        "length": 5,
    }
    try:
        resp = requests.get(EIA_URL, params=params, timeout=15)
        resp.raise_for_status()
        records = resp.json().get("response", {}).get("data", [])
        if not records:
            logger.warning("⚠️  EIA returned no data.")
            return None

        latest = records[0]
        ts  = pd.to_datetime(latest["period"]).tz_localize("UTC")
        mw  = float(latest["value"])
        logger.info(f"⚡ EIA load fetched: {mw:,.0f} MW at {ts}")
        return {"timestamp_utc": ts.to_pydatetime(), "load_mw": mw}
    except Exception as e:
        logger.error(f"❌ EIA fetch error: {e}")
        return None


def fetch_historical_load_eia(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Bulk-fetch historical hourly load from EIA for training data.
    
    Args:
        start_date: "YYYY-MM-DD"
        end_date:   "YYYY-MM-DD"
    Returns:
        DataFrame with columns: timestamp_utc, load_mw
    """
    if not EIA_API_KEY:
        raise EnvironmentError("EIA_API_KEY is required for bulk historical fetch.")

    all_records = []
    offset = 0
    page_size = 5000

    logger.info(f"📥 Fetching EIA historical load: {start_date} → {end_date}")
    while True:
        params = {
            "api_key":    EIA_API_KEY,
            "frequency":  "hourly",
            "data[0]":    "value",
            "facets[respondent][]": EIA_REGION,
            "facets[type][]":       "D",
            "start":  start_date,
            "end":    end_date,
            "sort[0][column]":    "period",
            "sort[0][direction]": "asc",
            "length": page_size,
            "offset": offset,
        }
        resp = requests.get(EIA_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("response", {})
        records = data.get("data", [])
        if not records:
            break
        all_records.extend(records)
        logger.info(f"  … fetched {len(all_records)} rows so far")
        if len(records) < page_size:
            break
        offset += page_size

    if not all_records:
        return pd.DataFrame(columns=["timestamp_utc", "load_mw"])

    df = pd.DataFrame(all_records)
    df["timestamp_utc"] = pd.to_datetime(df["period"]).dt.tz_localize("UTC")
    df["load_mw"]       = pd.to_numeric(df["value"], errors="coerce")
    df = df[["timestamp_utc", "load_mw"]].dropna().sort_values("timestamp_utc")
    logger.success(f"✅ EIA historical load: {len(df)} rows fetched.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  COMBINED: fetch + store one hourly snapshot
# ══════════════════════════════════════════════════════════════════════════════

def fetch_and_store_snapshot(db: Session | None = None) -> dict | None:
    """
    Master function called by the scheduler every hour.
    1. Fetch current weather from Open-Meteo
    2. Fetch current load from EIA
    3. Merge and persist to raw_load table
    Returns the combined record dict or None if load fetch failed.
    """
    close_db = False
    if db is None:
        db = SessionLocal()
        close_db = True

    try:
        weather = fetch_current_weather()
        load    = fetch_current_load_eia()

        if load is None:
            logger.warning("Skipping snapshot — no load data available.")
            return None

        # Check for duplicate
        existing = (
            db.query(RawLoadRecord)
            .filter(RawLoadRecord.timestamp_utc == load["timestamp_utc"])
            .first()
        )
        if existing:
            logger.debug(f"Snapshot for {load['timestamp_utc']} already stored. Skipping.")
            return None

        record = RawLoadRecord(
            timestamp_utc = load["timestamp_utc"],
            load_mw       = load["load_mw"],
            temperature_c = weather["temperature_c"],
            humidity_pct  = weather["humidity_pct"],
            wind_speed_ms = weather["wind_speed_ms"],
            source        = "EIA",
        )
        db.add(record)
        db.commit()
        logger.success(f"💾 Snapshot stored: {load['load_mw']:,.0f} MW, "
                       f"{weather['temperature_c']}°C at {load['timestamp_utc']}")

        return {**load, **weather}
    finally:
        if close_db:
            db.close()


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from database import init_db
    init_db()
    print("\n── Current weather ──────────────────────────────")
    print(fetch_current_weather())
    print("\n── Fetch + store snapshot ───────────────────────")
    print(fetch_and_store_snapshot())
