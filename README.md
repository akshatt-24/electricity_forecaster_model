# ⚡ Real-Time Electricity Demand Forecaster

An end-to-end ML system that predicts hourly grid load using live weather data and an XGBoost model — with automated retraining, a REST API, and a live Streamlit dashboard.

---

## Architecture

```
Open-Meteo API (weather)  ──┐
EIA API (grid load)        ──┼──► APScheduler (hourly) ──► SQLite DB
                             │                                  │
                             └──────────────────────────────────┤
                                                                 ▼
                                              Feature pipeline (lags + time features)
                                                                 │
                                                                 ▼
                                                     XGBoost prediction engine
                                                      │                   │
                                                      ▼                   ▼
                                               FastAPI REST          Auto-retrain
                                               (/predict)            (weekly, drift-aware)
                                                    │
                                                    ▼
                                          Streamlit dashboard
                                         (live chart + what-if)
```

---

## Quick Start (3 steps)

### Step 1 — Install

```bash
git clone <your-repo>
cd electricity_forecaster
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Configure

```bash
cp .env.example .env
# Edit .env and add your EIA API key (free at https://www.eia.gov/opendata)
```

### Step 3 — Train + Launch

```bash
# Option A: Bootstrap from Kaggle dataset (recommended — instant results)
# Download AEP_hourly.csv from kaggle.com/datasets/robikscube/hourly-energy-consumption
python run.py --train data/AEP_hourly.csv

# Then start the live system
python run.py

# Option B: Start immediately (model trains on live data after 170+ hours)
python run.py
```

**Services start at:**
- 🔌 API:       http://localhost:8000
- 📖 API docs:  http://localhost:8000/docs
- 📊 Dashboard: http://localhost:8501

---

## Dataset Sources

| Source | What | Free? | URL |
|--------|------|-------|-----|
| **Kaggle PJM** | 10yr hourly US grid load (best for training) | ✅ | kaggle.com/datasets/robikscube/hourly-energy-consumption |
| **Kaggle India** | Hourly Indian grid load | ✅ | kaggle.com/datasets/shubhamvashisht/hourly-load-india-electrical-load-forecasting |
| **EIA Open Data** | Live US grid load (all regions) | ✅ key | eia.gov/opendata |
| **Open-Meteo** | Live + historical weather (no key!) | ✅ free | open-meteo.com |
| **ENTSO-E** | Live European grid load (35 countries) | ✅ key | transparency.entsoe.eu |

---

## API Endpoints

```
GET  /                   Health check
GET  /predict/next       Predict next hour (uses live Open-Meteo weather)
POST /predict/custom     What-if prediction with custom weather inputs
GET  /history?hours=24   Last N hours of predictions + actuals
GET  /raw?hours=48       Raw load + weather observations
GET  /metrics            MAPE (7d, 24h), prediction counts
GET  /features/importance XGBoost feature importance scores
POST /retrain            Manually trigger model retraining
```

---

## Feature Engineering

| Feature | Type | Why it matters |
|---------|------|----------------|
| `lag_1h` | Lag | Load 1 hour ago — strongest predictor |
| `lag_24h` | Lag | Same hour yesterday |
| `lag_168h` | Lag | Same hour last week |
| `rolling_24h_mean` | Rolling | Recent trend level |
| `hour_sin/cos` | Cyclic | Time of day (captures 23→0 wraparound) |
| `dow_sin/cos` | Cyclic | Day of week pattern |
| `month_sin/cos` | Cyclic | Seasonal pattern |
| `is_weekend` | Binary | Weekend demand drop |
| `is_holiday` | Binary | Holiday demand pattern |
| `temperature_c` | Weather | #1 weather predictor for load |
| `humidity_pct` | Weather | Affects cooling load |

---

## Performance Targets

| Metric | Naive baseline | Target | Excellent |
|--------|---------------|--------|-----------|
| MAPE   | ~4–6%  | < 4%   | < 2%      |
| RMSE   | ~2500 MW | < 1500 MW | < 800 MW |

---

## Project Structure

```
electricity_forecaster/
├── run.py                  # Master entry point
├── database.py             # SQLAlchemy models (raw, features, predictions)
├── requirements.txt
├── .env.example
├── Dockerfile
│
├── pipeline/
│   ├── fetcher.py          # Live data ingestion (Open-Meteo + EIA)
│   ├── features.py         # Feature engineering (lags, time, rolling)
│   └── scheduler.py        # APScheduler (hourly fetch + weekly retrain)
│
├── models/
│   ├── trainer.py          # XGBoost training + walk-forward CV + MLflow
│   └── predictor.py        # Live inference + confidence intervals
│
├── api/
│   └── main.py             # FastAPI REST endpoints
│
├── dashboard/
│   └── app.py              # Streamlit live dashboard
│
├── notebooks/
│   └── 01_eda_and_training.ipynb   # EDA + SHAP walkthrough
│
└── data/                   # SQLite DB + CSV downloads go here
```

---

## Deployment (Render.com — free)

```bash
# 1. Push to GitHub
# 2. Create a new Web Service on render.com
# 3. Set build command:  pip install -r requirements.txt
# 4. Set start command:  python run.py
# 5. Add environment variables from .env
# Done — live URL in ~5 minutes
```

---

## Extensions (after core project works)

1. **Add Prophet** — compare MAPE with XGBoost, build ensemble
2. **SHAP per-prediction** — show which features drove each prediction in the dashboard
3. **ENTSO-E integration** — switch to European grid data for broader portfolio appeal
4. **LSTM layer** — sequence model for smoother multi-step forecasts
5. **Anomaly detection** — flag unusual demand spikes (grid stress events)
6. **Multi-region** — predict multiple PJM zones simultaneously

---

## Common Mistakes to Avoid

1. **Random train/test split** — always split chronologically for time series
2. **Lag feature leakage** — `lag_1h` must use data available at prediction time, not future data
3. **Forgetting DST** — daylight saving creates duplicate/missing hours; `ambiguous='NaT'` handles this
4. **MAPE on near-zero** — use RMSE as primary metric; MAPE is unstable near zero
5. **Not interpolating gaps** — `df.resample('1H').mean().interpolate(limit=3)` handles small gaps

---

*Built with XGBoost · FastAPI · Streamlit · Open-Meteo · EIA API · APScheduler · MLflow*
