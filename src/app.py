# app.py

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from anomaly_detector import AnomalyDetector
from config import CHECKPOINT_PATH, FEATURES, LOOKBACK, TARGET
from data_loader import load_raw, preprocess_hourly
from evaluation import recursive_forecast
from forecasting_model import load_lstm

CONTAM = 0.01


@st.cache_data
def load_data():
    df_raw = load_raw()
    df = preprocess_hourly(df_raw)
    return df


@st.cache_resource
def load_models():
    lstm = load_lstm(CHECKPOINT_PATH, (LOOKBACK, len(FEATURES)))
    det = AnomalyDetector(contamination=CONTAM)
    return lstm, det


# ─── STREAMLIT UI ─────────────────────────────────────────
st.set_page_config(page_title="Energy Forecast & Anomalies", layout="wide")
st.title("⚡ Energy Forecasting & Anomaly Detection")

# Load data & models
try:
    df = load_data()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
lstm, detector = load_models()

# Sidebar controls
st.sidebar.header("Forecast Settings")
horizon = st.sidebar.slider("Forecast Horizon (hours)", 1, 72, 24)

st.sidebar.header("Anomaly Detection")
contam = st.sidebar.slider("Contamination rate", 0.001, 0.05, CONTAM, step=0.001)
detector.contamination = contam

# 1) Display historical series
st.subheader("Historic Global Active Power")
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(df["datetime"], df[TARGET], color="blue", lw=0.6)
ax.set_xlabel("Datetime")
ax.set_ylabel("kW")
st.pyplot(fig)

# 2) Detect anomalies
st.subheader("Detected Anomalies")
detector.fit(df, [TARGET])
df_anom = detector.predict(df, [TARGET])

fig2, ax2 = plt.subplots(figsize=(10, 3))
normal = df_anom[df_anom["anomaly"] == 0]
anoms = df_anom[df_anom["anomaly"] == 1]
ax2.plot(normal["datetime"], normal[TARGET], color="blue", lw=0.6, label="Normal")
ax2.scatter(anoms["datetime"], anoms[TARGET], color="red", s=15, label="Anomaly")
ax2.set_xlabel("Datetime")
ax2.set_ylabel("kW")
ax2.legend()
st.pyplot(fig2)

# 3) Forecast next hours (auto-regressive)
st.subheader(f"Forecast Next {horizon} Hours")

df_fcst = pd.DataFrame(
    {
        "datetime": pd.date_range(df["datetime"].iloc[-1], periods=horizon + 1, freq="h")[1:],
        "forecast": recursive_forecast(lstm, df, horizon, LOOKBACK),
    }
)

# Plot forecast versus last history
fig3, ax3 = plt.subplots(figsize=(10, 3))
ax3.plot(df["datetime"].tail(200), df[TARGET].tail(200), label="History", lw=0.8)
ax3.plot(df_fcst["datetime"], df_fcst["forecast"], label="Forecast", lw=2, color="orange")
ax3.set_xlabel("Datetime")
ax3.set_ylabel("kW")
ax3.legend()
st.pyplot(fig3)
# ─── END OF STREAMLIT APP ───────────────────────────────
