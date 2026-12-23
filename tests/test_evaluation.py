import numpy as np
import pytest

from config import FEATURES, TARGET
from evaluation import (
    create_sequences,
    recursive_forecast,
    rolling_origin_evaluation,
    seasonal_naive,
    time_split,
)

HOUR = FEATURES.index("hour")


class NextHourModel:
    """Answers with the hour that follows the end of its input window."""

    def predict(self, batch, verbose=0):
        return (batch[:, -1, HOUR] + 1) % 24


def test_split_is_chronological(hourly):
    train, val, test = time_split(hourly, 0.15, 0.1765)
    assert len(train) + len(val) + len(test) == len(hourly)
    assert train["datetime"].max() < val["datetime"].min() < test["datetime"].min()


def test_sequences_end_just_before_the_target(hourly):
    x, y = create_sequences(hourly, lookback=48)
    assert x.shape == (len(hourly) - 48, 48, len(FEATURES))
    assert x[0, -1, HOUR] == hourly["hour"].iloc[47]
    assert y[0] == pytest.approx(hourly[TARGET].iloc[48])


def test_recursive_forecast_is_aligned_with_the_future_hours(hourly):
    history, future = hourly.iloc[:500], hourly.iloc[500:548]
    predicted = recursive_forecast(NextHourModel(), history, horizon=48, lookback=48)
    np.testing.assert_array_equal(predicted, future["hour"])


def test_forecasters_see_only_the_past_and_share_the_same_period(hourly):
    seen = {"a": [], "b": []}

    def spy(name):
        def forecast(history, horizon):
            seen[name].append(history["datetime"].iloc[-1])
            start = len(history)
            return hourly[TARGET].to_numpy()[start : start + horizon]

        return forecast

    scores = rolling_origin_evaluation(hourly, 800, {"a": spy("a"), "b": spy("b")}, 48, n_origins=5)
    assert seen["a"] == seen["b"]
    assert len(seen["a"]) == 5
    assert min(seen["a"]) >= hourly["datetime"].iloc[799]
    assert scores["a"]["rmse_kw"] == 0


def test_seasonal_naive_repeats_a_periodic_signal(hourly):
    predicted = seasonal_naive(hourly.iloc[:600], 48)
    np.testing.assert_allclose(predicted, hourly[TARGET].iloc[600:648])


def test_too_short_test_period_is_rejected(hourly):
    with pytest.raises(ValueError, match="shorter"):
        rolling_origin_evaluation(hourly, len(hourly) - 10, {}, 48, 2)
