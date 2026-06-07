"""
dashboard/app.py
────────────────
Streamlit live dashboard.

Run:  streamlit run dashboard/app.py

Sections:
  1. Live status bar   — current prediction + last MAPE
  2. Predicted vs actual chart  (last 7 days)
  3. Load + temperature dual-axis chart
  4. Feature importance bar chart
  5. Model metrics table
  6. What-if predictor   (custom weather inputs → predicted load)
"""

import os
import sys
import time
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timezone
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "⚡ Electricity Demand Forecaster",
    page_icon  = "⚡",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="metric-container"] {
        background: #f8f9fa;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 14px 18px;
    }
    .stMetricLabel  { font-size: 12px !important; color: #666 !important; }
    .stMetricValue  { font-size: 26px !important; font-weight: 600 !important; }
    .live-badge {
        display: inline-block;
        background: #d4edda;
        color: #155724;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 12px;
        font-weight: 500;
        margin-left: 8px;
    }
    h1 { font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)   # cache 5 minutes
def fetch_history(hours: int = 168) -> pd.DataFrame:
    try:
        r = requests.get(f"{API_BASE}/history", params={"hours": hours}, timeout=10)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        if df.empty:
            return pd.DataFrame()
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df = df.sort_values("timestamp_utc")
        return df
    except Exception as e:
        st.error(f"Could not reach API: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=300)
def fetch_raw(hours: int = 168) -> pd.DataFrame:
    try:
        r = requests.get(f"{API_BASE}/raw", params={"hours": hours}, timeout=10)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        if df.empty:
            return pd.DataFrame()
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return df.sort_values("timestamp_utc")
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def fetch_metrics() -> dict:
    try:
        r = requests.get(f"{API_BASE}/metrics", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


@st.cache_data(ttl=600)
def fetch_feature_importance() -> pd.DataFrame:
    try:
        r = requests.get(f"{API_BASE}/features/importance", timeout=10)
        r.raise_for_status()
        return pd.DataFrame(r.json())
    except Exception:
        return pd.DataFrame()


def get_next_prediction() -> dict | None:
    try:
        r = requests.get(f"{API_BASE}/predict/next", timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def post_custom_predict(temp_c, humidity, wind) -> dict | None:
    try:
        r = requests.post(f"{API_BASE}/predict/custom", json={
            "temperature_c": temp_c,
            "humidity_pct":  humidity,
            "wind_speed_ms": wind,
        }, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Custom prediction failed: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

# ── Header ────────────────────────────────────────────────────────────────────
st.title("⚡ Real-Time Electricity Demand Forecaster")
st.markdown(
    f"Live grid load prediction powered by XGBoost + Open-Meteo weather data.  "
    f"<span class='live-badge'>● LIVE</span>  "
    f"*Last refreshed: {datetime.now(timezone.utc).strftime('%H:%M UTC')}*",
    unsafe_allow_html=True,
)

# Auto-refresh toggle in sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    auto_refresh   = st.checkbox("Auto-refresh (60s)", value=False)
    lookback_hours = st.slider("Look-back window (hours)", 24, 720, 168, step=24)
    st.divider()
    st.markdown("**Data sources**")
    st.markdown("🌤 [Open-Meteo](https://open-meteo.com)  — weather  \n"
                "⚡ [EIA API](https://www.eia.gov/opendata)  — grid load")
    st.divider()
    if st.button("🔁 Trigger retrain"):
        r = requests.post(f"{API_BASE}/retrain", timeout=10)
        st.success("Retrain started!")

if auto_refresh:
    time.sleep(60)
    st.rerun()

# ── Live status bar ───────────────────────────────────────────────────────────
metrics_data = fetch_metrics()
next_pred    = get_next_prediction()

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    if next_pred:
        st.metric(
            "Next-hour forecast",
            f"{next_pred['predicted_mw']:,.0f} MW",
            delta=None,
        )
    else:
        st.metric("Next-hour forecast", "—", help="API not reachable or insufficient data")

with col2:
    mape_7d = metrics_data.get("recent_mape_7d")
    st.metric(
        "MAPE (7-day)",
        f"{mape_7d:.2f}%" if mape_7d else "—",
        help="Mean Absolute Percentage Error over last 7 days",
    )

with col3:
    mape_24h = metrics_data.get("recent_mape_24h")
    st.metric(
        "MAPE (24h)",
        f"{mape_24h:.2f}%" if mape_24h else "—",
    )

with col4:
    st.metric(
        "Predictions made",
        f"{metrics_data.get('total_predictions', 0):,}",
    )

with col5:
    if next_pred:
        st.metric(
            "Confidence interval",
            f"{next_pred['confidence_low']:,.0f}–{next_pred['confidence_high']:,.0f} MW",
        )
    else:
        st.metric("Confidence interval", "—")

st.divider()

# ── Predicted vs Actual chart ─────────────────────────────────────────────────
st.subheader("📈 Predicted vs Actual Load")
hist_df = fetch_history(lookback_hours)

if not hist_df.empty:
    fig = go.Figure()

    # Actual load
    actual = hist_df[hist_df["actual_mw"].notna()]
    fig.add_trace(go.Scatter(
        x=actual["timestamp_utc"], y=actual["actual_mw"],
        name="Actual load", line=dict(color="#2196F3", width=2),
        mode="lines",
    ))

    # Predicted load
    fig.add_trace(go.Scatter(
        x=hist_df["timestamp_utc"], y=hist_df["predicted_mw"],
        name="Predicted load", line=dict(color="#FF9800", width=2, dash="dot"),
        mode="lines",
    ))

    # Next prediction point
    if next_pred:
        ts = pd.to_datetime(next_pred["timestamp_utc"], utc=True)
        fig.add_trace(go.Scatter(
            x=[ts], y=[next_pred["predicted_mw"]],
            mode="markers",
            marker=dict(color="#E91E63", size=12, symbol="star"),
            name="Next-hour forecast",
        ))
        # Confidence band (single point — shown as error bar)
        fig.add_trace(go.Scatter(
            x=[ts, ts],
            y=[next_pred["confidence_low"], next_pred["confidence_high"]],
            mode="lines",
            line=dict(color="#E91E63", width=1, dash="dash"),
            name="Confidence interval",
            showlegend=True,
        ))

    fig.update_layout(
        xaxis_title = "Time (UTC)",
        yaxis_title = "Load (MW)",
        legend      = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode   = "x unified",
        height      = 380,
        margin      = dict(t=20, b=40),
        plot_bgcolor = "white",
        paper_bgcolor = "white",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No prediction history yet. Data will appear after the first hourly cycle.")

# ── Two-column section ────────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

# ── Load + Temperature dual axis ──────────────────────────────────────────────
with col_left:
    st.subheader("🌡️ Load vs Temperature")
    raw_df = fetch_raw(lookback_hours)

    if not raw_df.empty and "temperature_c" in raw_df.columns:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=raw_df["timestamp_utc"], y=raw_df["load_mw"],
            name="Load (MW)", line=dict(color="#2196F3"),
            yaxis="y1",
        ))
        fig2.add_trace(go.Scatter(
            x=raw_df["timestamp_utc"], y=raw_df["temperature_c"],
            name="Temp (°C)", line=dict(color="#FF5722"),
            yaxis="y2",
        ))
        fig2.update_layout(
            yaxis  = dict(title="Load (MW)", side="left",  showgrid=True, gridcolor="#f0f0f0"),
            yaxis2 = dict(title="Temp (°C)", side="right", overlaying="y", showgrid=False),
            legend = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode = "x unified",
            height    = 320,
            margin    = dict(t=20, b=40),
            plot_bgcolor  = "white",
            paper_bgcolor = "white",
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Awaiting raw data...")

# ── Feature importance ────────────────────────────────────────────────────────
with col_right:
    st.subheader("🎯 Feature Importance")
    fi_df = fetch_feature_importance()

    if not fi_df.empty:
        top15 = fi_df.head(15)
        fig3  = px.bar(
            top15.sort_values("importance"),
            x="importance", y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Blues",
            labels={"importance": "Importance score", "feature": ""},
        )
        fig3.update_layout(
            height        = 320,
            margin        = dict(t=10, b=40),
            coloraxis_showscale = False,
            plot_bgcolor  = "white",
            paper_bgcolor = "white",
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Feature importance will appear once the model is loaded.")

st.divider()

# ── Hourly error heatmap ──────────────────────────────────────────────────────
if not hist_df.empty and hist_df["actual_mw"].notna().sum() > 48:
    st.subheader("🔥 Prediction Error by Hour of Day")
    resolved = hist_df[hist_df["actual_mw"].notna()].copy()
    resolved["hour"] = resolved["timestamp_utc"].dt.hour
    resolved["day"]  = resolved["timestamp_utc"].dt.strftime("%Y-%m-%d")

    pivot = resolved.pivot_table(
        values="mape_pct", index="day", columns="hour", aggfunc="mean"
    )
    if not pivot.empty:
        fig4 = px.imshow(
            pivot,
            labels=dict(x="Hour (UTC)", y="Date", color="MAPE %"),
            color_continuous_scale="YlOrRd",
            aspect="auto",
        )
        fig4.update_layout(height=280, margin=dict(t=10, b=30))
        st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ── What-if predictor ─────────────────────────────────────────────────────────
st.subheader("🔬 What-If Scenario")
st.markdown("Adjust weather conditions to simulate predicted load.")

wif_col1, wif_col2, wif_col3, wif_col4 = st.columns(4)
with wif_col1:
    wif_temp = st.slider("Temperature (°C)", -10.0, 45.0, 20.0, 0.5)
with wif_col2:
    wif_humidity = st.slider("Humidity (%)", 10.0, 100.0, 65.0, 1.0)
with wif_col3:
    wif_wind = st.slider("Wind speed (m/s)", 0.0, 20.0, 3.0, 0.5)
with wif_col4:
    st.markdown("<br>", unsafe_allow_html=True)
    run_wif = st.button("▶ Run scenario", use_container_width=True)

if run_wif:
    with st.spinner("Running prediction..."):
        result = post_custom_predict(wif_temp, wif_humidity, wif_wind)
    if result:
        st.success(
            f"**Predicted load:** {result['predicted_mw']:,.0f} MW  "
            f"  |  Confidence: {result['confidence_low']:,.0f} – "
            f"{result['confidence_high']:,.0f} MW"
        )

st.divider()

# ── Recent predictions table ──────────────────────────────────────────────────
st.subheader("📋 Recent Predictions")
if not hist_df.empty:
    display_df = hist_df.tail(48).sort_values("timestamp_utc", ascending=False).copy()
    display_df["timestamp_utc"] = display_df["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M UTC")
    display_df["predicted_mw"]  = display_df["predicted_mw"].apply(lambda x: f"{x:,.0f}")
    display_df["actual_mw"]     = display_df["actual_mw"].apply(
        lambda x: f"{x:,.0f}" if pd.notna(x) else "pending"
    )
    display_df["mape_pct"] = display_df["mape_pct"].apply(
        lambda x: f"{x:.1f}%" if pd.notna(x) else "—"
    )
    st.dataframe(
        display_df[["timestamp_utc", "predicted_mw", "actual_mw", "mape_pct"]]
        .rename(columns={
            "timestamp_utc": "Time (UTC)",
            "predicted_mw":  "Predicted (MW)",
            "actual_mw":     "Actual (MW)",
            "mape_pct":      "MAPE",
        }),
        use_container_width=True,
        height=400,
    )
else:
    st.info("No prediction history yet.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "Built with **XGBoost** · **FastAPI** · **Streamlit** · **Open-Meteo** · **EIA API**  \n"
    "Data refreshes every 60 minutes via APScheduler."
)
