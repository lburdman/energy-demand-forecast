from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.diagnostics import aggregate_error_segments, get_worst_days, segment_errors

ROOT = Path(__file__).resolve().parents[1]


def predictions() -> pd.DataFrame:
    # 2020-01-03 is a Friday, 2020-01-04 a Saturday.
    index = pd.date_range("2020-01-03 00:00", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({"actual": 100.0, "pred": 100.0, "naive": 100.0}, index=index)
    df.loc[df.index.day == 3, "pred"] = 90.0  # error 10 on Friday
    df.loc[df.index.day == 4, "pred"] = 130.0  # error 30 on Saturday
    df["naive"] = 80.0  # error 20 everywhere
    return df


def test_segment_errors_computes_errors_and_calendar_columns():
    seg = segment_errors(predictions(), "actual", "pred", naive_col="naive")

    assert seg["abs_error"].iloc[0] == 10.0 and seg["abs_error"].iloc[-1] == 30.0
    assert seg["mape_error"].iloc[0] == pytest.approx(0.10)
    assert seg["error_improvement"].iloc[0] == 10.0 and seg["error_improvement"].iloc[-1] == -10.0
    assert seg["is_weekend"].iloc[0] == 0 and seg["is_weekend"].iloc[-1] == 1
    assert seg["hour"].iloc[13] == 13


def test_segment_errors_accepts_timestamp_column_or_fails_clearly():
    with_column = predictions().rename_axis("timestamp").reset_index()
    seg = segment_errors(with_column, "actual", "pred")
    assert seg["day_of_week"].iloc[0] == 4
    assert "error_improvement" not in seg.columns

    with pytest.raises(ValueError):
        segment_errors(with_column.drop(columns=["timestamp"]), "actual", "pred")


def test_aggregate_and_worst_days():
    seg = segment_errors(predictions(), "actual", "pred", naive_col="naive")

    by_weekend = aggregate_error_segments(seg, "is_weekend").set_index("is_weekend")
    assert by_weekend.loc[0, "abs_error"] == pytest.approx(10.0)
    assert by_weekend.loc[1, "abs_error"] == pytest.approx(30.0)
    assert by_weekend.loc[1, "error_improvement"] == pytest.approx(-10.0)

    worst = get_worst_days(seg, n=1)
    assert len(worst) == 1
    assert str(worst["date"].iloc[0]) == "2020-01-04"
    assert worst["abs_error"].iloc[0] == pytest.approx(30.0)


def test_committed_result_files_keep_the_schema_the_dashboard_reads():
    metrics = pd.read_csv(ROOT / "results" / "model_metrics.csv")
    assert list(metrics.columns) == ["Model", "RMSE", "MAE", "MAPE"]
    assert metrics["Model"].tolist() == ["Naive", "Ridge", "RandomForest", "XGBoost"]
    assert np.isfinite(metrics[["RMSE", "MAE", "MAPE"]].to_numpy()).all()

    backtest = pd.read_csv(ROOT / "results" / "diagnostics" / "backtest_metrics.csv")
    assert list(backtest.columns) == ["fold", "model", "RMSE", "MAE", "MAPE"]
    assert set(backtest["model"]) == set(metrics["Model"])

    preds = pd.read_csv(ROOT / "results" / "predictions_sample.csv")
    assert {"timestamp", "actual", "xgb_prediction", "lower_PI", "upper_PI"} <= set(preds.columns)
    assert pd.to_datetime(preds["timestamp"]).is_monotonic_increasing
