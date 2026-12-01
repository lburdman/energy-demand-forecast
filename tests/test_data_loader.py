import numpy as np
import pandas as pd
import pytest

from src.data_loader import basic_cleaning, get_drive_paths, load_opsd_germany


def test_get_drive_paths_creates_directories(tmp_path):
    paths = get_drive_paths(str(tmp_path))

    assert set(paths) == {"raw_data", "processed_data", "figures"}
    assert (tmp_path / "data" / "raw").is_dir()
    assert (tmp_path / "data" / "processed").is_dir()
    assert (tmp_path / "results" / "figures").is_dir()


def test_load_opsd_germany_selects_and_renames_german_columns(tmp_path):
    csv = tmp_path / "opsd.csv"
    pd.DataFrame(
        {
            "utc_timestamp": ["2020-01-01T00:00:00Z", "2020-01-01T01:00:00Z"],
            "DE_load_forecast_entsoe_transparency": [9.0, 9.0],
            "DE_load_actual_entsoe_transparency": [50000.0, 51000.0],
            "DE_solar_capacity": [1.0, 1.0],
            "DE_solar_profile": [0.1, 0.1],
            "DE_solar_generation_actual": [10.0, 20.0],
            "DE_wind_onshore_generation_actual": [3.0, 3.0],
            "DE_wind_generation_actual": [100.0, 200.0],
            "FR_load_actual_entsoe_transparency": [1.0, 1.0],
        }
    ).to_csv(csv, index=False)

    df = load_opsd_germany(str(csv))

    assert sorted(df.columns) == ["load", "solar", "timestamp", "wind"]
    assert df["load"].tolist() == [50000.0, 51000.0]  # actual load, not the forecast
    assert df["solar"].tolist() == [10.0, 20.0]  # generation, not capacity/profile
    assert df["wind"].tolist() == [100.0, 200.0]  # total, not onshore


def test_load_opsd_germany_rejects_files_without_timestamp_or_load(tmp_path):
    no_ts = tmp_path / "no_ts.csv"
    pd.DataFrame({"DE_load_actual": [1.0]}).to_csv(no_ts, index=False)
    with pytest.raises(ValueError, match="timestamp"):
        load_opsd_germany(str(no_ts))

    no_load = tmp_path / "no_load.csv"
    pd.DataFrame({"utc_timestamp": ["2020-01-01T00:00:00Z"], "DE_solar_generation_actual": [1.0]}).to_csv(
        no_load, index=False
    )
    with pytest.raises(ValueError, match="load"):
        load_opsd_germany(str(no_load))


def test_basic_cleaning_sorts_and_interpolates_in_time():
    raw = pd.DataFrame(
        {
            "timestamp": [
                "2020-01-01T03:00:00Z",
                "2020-01-01T00:00:00Z",
                "2020-01-01T01:00:00Z",
                "2020-01-01T02:00:00Z",
            ],
            "load": [40.0, 10.0, np.nan, np.nan],
        }
    )

    clean = basic_cleaning(raw)

    assert isinstance(clean.index, pd.DatetimeIndex)
    assert clean.index.is_monotonic_increasing
    assert clean["load"].tolist() == [10.0, 20.0, 30.0, 40.0]
