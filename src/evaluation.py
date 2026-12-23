"""Fair comparison of forecasting models.

Every model predicts the same hours, from the same starting points, using only data
that was available before each starting point.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from config import CALENDAR, FEATURES, TARGET
from data_loader import add_calendar_features

# A forecaster receives the history and a horizon, and returns `horizon` values.
Forecaster = Callable[[pd.DataFrame, int], np.ndarray]


def time_split(df: pd.DataFrame, test_ratio: float, val_ratio: float) -> tuple[pd.DataFrame, ...]:
    """Chronological train / validation / test split."""
    test_start = int(len(df) * (1 - test_ratio))
    val_start = int(test_start * (1 - val_ratio))
    return df.iloc[:val_start], df.iloc[val_start:test_start], df.iloc[test_start:]


def create_sequences(df: pd.DataFrame, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows of `lookback` hours of features, and the target of the next hour."""
    features = df[FEATURES].to_numpy(dtype="float32")
    target = df[TARGET].to_numpy(dtype="float32")
    x = np.stack([features[i - lookback : i] for i in range(lookback, len(df))])
    return x, target[lookback:]


def seasonal_naive(history: pd.DataFrame, horizon: int, period: int = 168) -> np.ndarray:
    """Repeat the last observed week. A useful model must beat this."""
    last_period = history[TARGET].to_numpy()[-period:]
    return np.resize(last_period, horizon)


def recursive_forecast(model, history: pd.DataFrame, horizon: int, lookback: int) -> np.ndarray:
    """Predict hour by hour with a one-step model.

    Future calendar features are known. Future electrical measurements are not, so the
    last observed values are carried forward.
    """
    last = history.iloc[-1]
    future = pd.DataFrame({"datetime": pd.date_range(last["datetime"], periods=horizon + 1, freq="h")[1:]})
    future = add_calendar_features(future)
    for column in FEATURES:
        if column not in CALENDAR:
            future[column] = last[column]

    window = pd.concat([history[FEATURES].tail(lookback), future[FEATURES]]).to_numpy(dtype="float32")
    batch = np.stack([window[step : step + lookback] for step in range(horizon)])
    return np.asarray(model.predict(batch, verbose=0)).ravel()


def errors(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """RMSE and MAE, in the unit of the target (kW)."""
    difference = np.asarray(actual) - np.asarray(predicted)
    return {
        "rmse_kw": float(np.sqrt(np.mean(difference**2))),
        "mae_kw": float(np.mean(np.abs(difference))),
    }


def rolling_origin_evaluation(
    df: pd.DataFrame, test_start: int, forecasters: dict[str, Forecaster], horizon: int, n_origins: int
) -> dict[str, dict[str, float]]:
    """Forecast `horizon` hours from `n_origins` dates spread over the test period."""
    last_origin = len(df) - horizon
    if last_origin < test_start:
        raise ValueError("The test period is shorter than the forecast horizon.")
    origins = np.unique(np.linspace(test_start, last_origin, n_origins).astype(int))

    actual = np.concatenate([df[TARGET].to_numpy()[o : o + horizon] for o in origins])
    scores = {}
    for name, forecast in forecasters.items():
        predicted = np.concatenate([forecast(df.iloc[:origin], horizon) for origin in origins])
        scores[name] = errors(actual, predicted)
    return scores
