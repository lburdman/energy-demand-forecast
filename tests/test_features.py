import numpy as np
import pandas as pd
import pytest

from src.features import (
    build_feature_table,
    create_calendar_features,
    create_lag_features,
    create_rolling_features,
    create_target,
)


def hourly_frame(n: int, start: str = "2020-01-03 00:00") -> pd.DataFrame:
    """Hourly series whose load equals its position, so shifts are easy to check."""
    index = pd.date_range(start, periods=n, freq="h", tz="UTC", name="timestamp")
    return pd.DataFrame({"load": np.arange(n, dtype=float)}, index=index)


def test_calendar_features_follow_the_index():
    # 2020-01-03 is a Friday; 30 hours reach into Saturday.
    df = hourly_frame(30)
    out = create_calendar_features(df)

    assert out["hour"].iloc[5] == 5
    assert out["month"].unique().tolist() == [1]
    assert out["day_of_week"].iloc[0] == 4 and out["is_weekend"].iloc[0] == 0
    assert out["day_of_week"].iloc[-1] == 5 and out["is_weekend"].iloc[-1] == 1
    assert "hour" not in df.columns, "input frame must not be mutated"


def test_lag_features_look_backwards():
    out = create_lag_features(hourly_frame(10), lags=[1, 3])

    assert np.isnan(out["lag_1"].iloc[0])
    assert out["lag_1"].iloc[5] == 4.0
    assert out["lag_3"].iloc[5] == 2.0


def test_rolling_features_exclude_the_current_value():
    out = create_rolling_features(hourly_frame(10), windows=[3])

    # At position 5 the window is the three *previous* loads: 2, 3, 4.
    assert out["roll_mean_3"].iloc[5] == pytest.approx(3.0)
    assert out["roll_std_3"].iloc[5] == pytest.approx(1.0)
    assert out["roll_mean_3"].iloc[:3].isna().all()

    # Changing the current value must not change its own rolling feature (no leakage).
    df = hourly_frame(10)
    df.iloc[5, 0] = 1e6
    assert create_rolling_features(df, windows=[3])["roll_mean_3"].iloc[5] == pytest.approx(3.0)


def test_target_is_the_load_one_horizon_ahead():
    out = create_target(hourly_frame(10), horizon=4)

    assert out["y"].iloc[0] == 4.0
    assert out["y"].iloc[-4:].isna().all()


def test_build_feature_table_shapes_and_alignment():
    n = 400
    df = hourly_frame(n)
    df["solar"] = 1.0
    table, features = build_feature_table(df)

    # 168 rows lost to the longest lag/rolling window, 24 to the forecast horizon.
    assert len(table) == n - 168 - 24
    assert not table.isna().any().any()
    assert "y" not in features and "load" not in features
    assert {"solar", "hour", "lag_1", "lag_24", "lag_168", "roll_mean_24", "roll_std_168"} <= set(features)

    row = table.iloc[0]
    assert row["load"] == 168.0
    assert row["y"] == row["load"] + 24
    assert row["lag_24"] == row["load"] - 24
    assert row["lag_168"] == 0.0


def test_build_feature_table_requires_load_column():
    df = hourly_frame(10).rename(columns={"load": "demand"})
    with pytest.raises(ValueError):
        build_feature_table(df)
