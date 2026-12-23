import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_file(tmp_path):
    """Artificial file in the UCI format: 40 days, one row every 20 minutes."""
    times = pd.date_range("2007-01-01", periods=40 * 72, freq="20min")
    power = 1 + 0.5 * np.sin(2 * np.pi * times.hour / 24)
    df = pd.DataFrame({"Date": times.strftime("%d/%m/%Y"), "Time": times.strftime("%H:%M:%S")})
    df["Global_active_power"] = power
    df["Global_reactive_power"] = 0.1
    df["Voltage"] = 240.0
    df["Global_intensity"] = power * 4.2
    for i in (1, 2, 3):
        df[f"Sub_metering_{i}"] = float(i)
    df = df.astype({"Voltage": object})
    df.loc[10:12, "Voltage"] = "?"
    path = tmp_path / "power.txt"
    df.to_csv(path, sep=";", index=False)
    return path


@pytest.fixture
def hourly(raw_file):
    from data_loader import load_raw, preprocess_hourly

    return preprocess_hourly(load_raw(raw_file))
