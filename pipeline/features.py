"""
pipeline/features.py
────────────────────
Converts raw load + weather records into ML-ready feature vectors.

PERFORMANCE FIXES applied:
  • _is_holiday() now vectorised — builds holiday set ONCE per year range,
    then does a single .isin() — was previously called per-row (121k times).
  • build_time_features() uses vectorised pandas ops throughout (no Python loops).
  • build_full_feature_matrix() does one copy up front, no further copies.
  • resample+interpolate only on columns that actually need it.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timezone
from loguru import logger

try:
    import pandas_market_calendars as mcal
    _HAS_MARKET_CAL = True
except ImportError:
    _HAS_MARKET_CAL = False


# ── Vectorised holiday lookup ─────────────────────────────────────────────────
# Built once per call to build_time_features(), not per row.

_FALLBACK_HOLIDAYS = {
    (1, 1), (7, 4), (12, 25), (11, 11),   # New Year, Independence, Christmas, Veterans
    (1, 15), (2, 19), (5, 27), (9, 2),    # MLK, Presidents, Memorial, Labor (approx)
    (11, 28), (11, 29),                    # Thanksgiving (approx)
}


def _build_holiday_set(years: list[int]) -> set:
    """
    Return a set of date objects for US holidays across the given years.
    Uses pandas_market_calendars if available (exact dates), otherwise
    uses a fixed month/day approximation. Called ONCE per feature build.
    """
    if _HAS_MARKET_CAL:
        try:
            nyse = mcal.get_calendar("NYSE")
            start = f"{min(years)}-01-01"
            end   = f"{max(years)}-12-31"
            # holidays() returns a DatetimeIndex
            return set(nyse.holidays().holidays.date)
        except Exception:
            pass

    # Fallback: approximate fixed holidays for each year
    holiday_dates = set()
    for year in years:
        for month, day in _FALLBACK_HOLIDAYS:
            try:
                holiday_dates.add(datetime(year, month, day).date())
            except ValueError:
                pass
    return holiday_dates


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar/time features. All operations vectorised — no Python loops.

    Input:  DataFrame with DatetimeIndex (UTC-aware) or 'timestamp_utc' column.
    Output: Same DataFrame with new columns added in-place.
    """
    if "timestamp_utc" in df.columns:
        df = df.set_index("timestamp_utc")

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    # Convert to Eastern once — this is a vectorised operation
    eastern = df.index.tz_convert("America/New_York")

    df["hour"]        = eastern.hour
    df["day_of_week"] = eastern.dayofweek
    df["month"]       = eastern.month
    df["quarter"]     = eastern.quarter
    df["is_weekend"]  = eastern.dayofweek.isin([5, 6]).astype(np.int8)

    # ── Holiday: build lookup set ONCE, then vectorised .isin() ──────────────
    years = list(df.index.year.unique())
    holiday_set = _build_holiday_set(years)
    # Compare date objects — all vectorised via numpy
    dates_array = eastern.normalize().date          # numpy array of date objects
    df["is_holiday"] = np.isin(dates_array, list(holiday_set)).astype(np.int8)

    # ── Cyclic encodings (better than raw ints for periodicity) ──────────────
    df["hour_sin"]   = np.sin(2 * np.pi * df["hour"]        / 24)
    df["hour_cos"]   = np.cos(2 * np.pi * df["hour"]        / 24)
    df["dow_sin"]    = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]    = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"]  = np.sin(2 * np.pi * df["month"]       / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df["month"]       / 12)

    return df


def build_lag_features(df: pd.DataFrame, target_col: str = "load_mw") -> pd.DataFrame:
    """
    Lag + rolling features. All .shift() / .rolling() calls are vectorised pandas.
    DataFrame must be sorted ascending by time index before calling.
    """
    s = df[target_col]           # Series reference — avoids repeated column lookups

    # Lags
    df["lag_1h"]   = s.shift(1)
    df["lag_2h"]   = s.shift(2)
    df["lag_3h"]   = s.shift(3)
    df["lag_24h"]  = s.shift(24)
    df["lag_48h"]  = s.shift(48)
    df["lag_168h"] = s.shift(168)

    # Rolling stats — shift(1) ensures no look-ahead
    s1 = s.shift(1)
    df["rolling_24h_mean"]  = s1.rolling(24,  min_periods=18).mean()
    df["rolling_24h_std"]   = s1.rolling(24,  min_periods=18).std()
    df["rolling_168h_mean"] = s1.rolling(168, min_periods=120).mean()

    # Rate of change
    df["delta_1h"]  = s.shift(1) - s.shift(2)
    df["delta_24h"] = s.shift(1) - s.shift(25)

    return df


def build_full_feature_matrix(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline: raw load + weather → feature matrix ready for XGBoost.

    Expected input columns:
        timestamp_utc  — datetime (UTC-aware or naive Eastern)
        load_mw        — float
        temperature_c  — float (can be constant placeholder if no weather data)
        humidity_pct   — float
        wind_speed_ms  — float

    Returns DataFrame indexed by UTC timestamp with FEATURE_COLS + TARGET_COL.
    NaN warm-up rows (first 168h) are dropped.
    """
    t0 = pd.Timestamp.utcnow()
    logger.info(f"🔧 Building features from {len(raw_df):,} rows ...")

    # ── Single copy up front ─────────────────────────────────────────────────
    df = raw_df.copy()

    # Ensure UTC-aware index
    if "timestamp_utc" in df.columns:
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df = df.set_index("timestamp_utc")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    df = df.sort_index()

    # ── Resample to strict 1H (fills gaps, averages duplicates) ──────────────
    weather_cols  = [c for c in ["temperature_c", "humidity_pct", "wind_speed_ms"] if c in df.columns]
    numeric_cols  = ["load_mw"] + weather_cols

    df = df[numeric_cols].resample("1h").mean()

    # Interpolate small gaps only — limit avoids filling long outages
    df["load_mw"] = df["load_mw"].interpolate(method="time", limit=3)
    if weather_cols:
        df[weather_cols] = df[weather_cols].interpolate(method="time", limit=6)

    # Fill any remaining weather NaN with column median (placeholder mode)
    for col in weather_cols:
        df[col] = df[col].fillna(df[col].median())

    # ── Feature engineering ───────────────────────────────────────────────────
    df = build_time_features(df)        # vectorised — fast
    df = build_lag_features(df)         # vectorised — fast

    # ── Drop warm-up NaN rows ─────────────────────────────────────────────────
    required = ["lag_1h", "lag_24h", "lag_168h", "rolling_24h_mean", "load_mw"]
    n_before = len(df)
    df = df.dropna(subset=[c for c in required if c in df.columns])

    elapsed = (pd.Timestamp.utcnow() - t0).total_seconds()
    logger.info(
        f"  Dropped {n_before - len(df):,} warm-up rows → "
        f"{len(df):,} usable rows  [{elapsed:.1f}s]"
    )
    return df


# ── Feature column list ───────────────────────────────────────────────────────

FEATURE_COLS = [
    "hour_sin", "hour_cos",
    "dow_sin",  "dow_cos",
    "month_sin", "month_cos",
    "quarter",
    "is_weekend",
    "is_holiday",
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_24h",
    "lag_48h",
    "lag_168h",
    "rolling_24h_mean",
    "rolling_24h_std",
    "rolling_168h_mean",
    "delta_1h",
    "delta_24h",
]

TARGET_COL = "load_mw"


def get_feature_cols() -> list[str]:
    return FEATURE_COLS


# ── Live prediction row ───────────────────────────────────────────────────────

def prepare_prediction_row(
    current_time: datetime,
    weather: dict,
    load_history: pd.Series,
) -> pd.DataFrame | None:
    """
    Build a single-row feature DataFrame for live inference.

    Args:
        current_time : timestamp we are predicting FOR (UTC-aware)
        weather      : {"temperature_c": float, "humidity_pct": float, "wind_speed_ms": float}
        load_history : Series[float] indexed by UTC datetime — at least 180 hourly rows

    Returns single-row DataFrame with FEATURE_COLS, or None if not enough history.
    """
    MIN_HISTORY = 170
    if len(load_history) < MIN_HISTORY:
        logger.warning(
            f"Not enough history for live prediction "
            f"({len(load_history)} rows, need {MIN_HISTORY})."
        )
        return None

    load_history = load_history.sort_index()

    # Append the current (unknown) row
    ct = pd.Timestamp(current_time, tz="UTC") if not hasattr(current_time, "tzinfo") else current_time
    extended = load_history.rename("load_mw").to_frame()
    if ct not in extended.index:
        extended.loc[ct, "load_mw"] = np.nan

    # Add weather to the full frame (forward-filled for past rows)
    for col, val in weather.items():
        extended[col] = np.nan
        extended.loc[ct, col] = val
    extended = extended.sort_index().resample("1h").mean()
    for col in weather:
        extended[col] = extended[col].bfill().ffill()

    extended = build_time_features(extended)
    extended = build_lag_features(extended, target_col="load_mw")

    if ct not in extended.index:
        logger.error(f"current_time {ct} not found after resampling.")
        return None

    row = extended.loc[[ct]]
    avail = [c for c in FEATURE_COLS if c in row.columns]
    miss  = [c for c in FEATURE_COLS if c not in row.columns]
    if miss:
        logger.warning(f"Missing live feature cols: {miss}")

    return row[avail]


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time
    rng = pd.date_range("2015-01-01", periods=121_000, freq="1h", tz="UTC")
    df  = pd.DataFrame({
        "timestamp_utc": rng,
        "load_mw":       np.random.normal(40_000, 5_000, len(rng)),
        "temperature_c": np.random.normal(15, 8, len(rng)),
        "humidity_pct":  np.random.uniform(40, 90, len(rng)),
        "wind_speed_ms": np.random.uniform(1, 10, len(rng)),
    })
    t = time.time()
    out = build_full_feature_matrix(df)
    print(f"121k rows feature build: {time.time()-t:.1f}s  shape={out.shape}")
