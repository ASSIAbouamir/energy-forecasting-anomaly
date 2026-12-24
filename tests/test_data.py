import pandas as pd
import pytest

from config import FEATURES, TARGET
from data_loader import load_raw


def test_hourly_data_is_complete_and_regular(hourly):
    assert len(hourly) == 40 * 24
    assert not hourly[[TARGET, *FEATURES]].isna().any().any()
    assert (hourly["datetime"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_dates_are_read_day_first(raw_file):
    assert load_raw(raw_file)["datetime"].iloc[72 * 14].strftime("%Y-%m-%d") == "2007-01-15"


def test_weekend_flag(hourly):
    row = hourly[hourly["datetime"] == "2007-01-06 10:00"].iloc[0]  # a Saturday
    assert (row["weekday"], row["is_weekend"]) == (5, 1)


def test_missing_dataset_gives_a_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="ENERGY_DATA_PATH"):
        load_raw(tmp_path / "missing.txt")
