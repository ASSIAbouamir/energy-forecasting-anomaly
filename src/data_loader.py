"""Loading and hourly aggregation of the UCI household power dataset."""

from pathlib import Path

import pandas as pd

from config import RAW_PATH


def load_raw(path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Read the raw file and merge Date and Time into a `datetime` column."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. See the Data section of the README, or set ENERGY_DATA_PATH."
        )
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    datetime = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H:%M:%S")
    df.insert(0, "datetime", datetime)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, weekday, month and is_weekend from the `datetime` column."""
    dt = df["datetime"].dt
    return df.assign(
        hour=dt.hour, weekday=dt.weekday, month=dt.month, is_weekend=(dt.weekday >= 5).astype(int)
    )


def preprocess_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolate missing minutes, average by hour and add calendar features."""
    hourly = (
        df.set_index("datetime")
        .interpolate(method="time")
        .resample("h")
        .mean()
        .interpolate(method="time")
        .reset_index()
    )
    return add_calendar_features(hourly)


if __name__ == "__main__":
    hourly = preprocess_hourly(load_raw())
    print("Hourly data shape:", hourly.shape)
    print(hourly.head())
