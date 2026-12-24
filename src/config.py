"""Paths and settings. Set ENERGY_DATA_PATH to use another dataset location."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = Path(os.getenv("ENERGY_DATA_PATH", ROOT / "data" / "household_power_consumption.txt"))
CHECKPOINT_PATH = ROOT / "checkpoints" / "lstm_best.h5"
LOSS_CURVE_PATH = ROOT / "checkpoints" / "loss_curve.png"
ANOMALY_PLOT_PATH = ROOT / "anomaly_results" / "anomalies_plot.png"
RESULTS_PATH = ROOT / "results" / "forecast_comparison.json"

LOOKBACK = 48  # hours of history given to the LSTM
HORIZON = 48  # hours to forecast
TEST_RATIO = 0.15
VAL_RATIO = 0.1765  # share of the remaining 85 %, about 15 % of the total

TARGET = "Global_active_power"
FEATURES = [
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "hour",
    "weekday",
    "month",
    "is_weekend",
]
CALENDAR = ["hour", "weekday", "month", "is_weekend"]
