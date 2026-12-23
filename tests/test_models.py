import numpy as np

from anomaly_detector import AnomalyDetector
from config import CHECKPOINT_PATH, FEATURES, LOOKBACK, TARGET
from evaluation import recursive_forecast
from forecasting_model import load_lstm, prophet_forecast


def test_saved_lstm_loads_and_forecasts(hourly):
    model = load_lstm(CHECKPOINT_PATH, (LOOKBACK, len(FEATURES)))
    forecast = recursive_forecast(model, hourly, 24, LOOKBACK)
    assert forecast.shape == (24,)
    assert np.isfinite(forecast).all()


def test_prophet_forecast_has_the_requested_length(hourly):
    assert len(prophet_forecast(hourly, 24)) == 24


def test_detector_finds_an_obvious_peak(hourly):
    data = hourly.copy()
    data.loc[100, TARGET] = 50.0
    detector = AnomalyDetector(contamination=0.01)
    detector.fit(data, [TARGET])
    assert detector.predict(data, [TARGET]).loc[100, "anomaly"] == 1
