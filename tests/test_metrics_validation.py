import numpy as np
import pandas as pd
import pytest

from src.models import calculate_metrics, predict_naive_lag24, train_ridge, train_test_split_time
from src.validation import conformal_prediction_interval, rolling_origin_backtest


def test_calculate_metrics_known_values():
    y_true = pd.Series([100.0, 200.0, 400.0])
    y_pred = pd.Series([110.0, 180.0, 400.0])

    m = calculate_metrics(y_true, y_pred)

    assert m["MAE"] == pytest.approx(10.0)
    assert m["RMSE"] == pytest.approx(np.sqrt(500 / 3))
    assert m["MAPE"] == pytest.approx((0.1 + 0.1 + 0.0) / 3)


def test_calculate_metrics_ignores_missing_pairs():
    y_true = pd.Series([100.0, np.nan, 300.0])
    y_pred = pd.Series([90.0, 5.0, np.nan])

    assert calculate_metrics(y_true, y_pred)["MAE"] == pytest.approx(10.0)

    empty = calculate_metrics(pd.Series([np.nan]), pd.Series([1.0]))
    assert all(np.isnan(v) for v in empty.values())


def test_train_test_split_time_is_chronological():
    df = pd.DataFrame({"timestamp": range(10), "lag_24": range(10), "y": range(10)})

    X_train, X_test, y_train, y_test = train_test_split_time(df, split_ratio=0.8)

    assert (len(X_train), len(X_test)) == (8, 2)
    assert list(X_train.columns) == ["lag_24"]
    assert y_train.index.max() < y_test.index.min()
    assert predict_naive_lag24(X_test).tolist() == [8, 9]


def test_conformal_interval_uses_finite_sample_quantile():
    y_true = pd.Series(np.arange(1.0, 101.0))
    y_pred = pd.Series(np.zeros(100))  # absolute residuals are 1..100
    y_test = pd.Series([1000.0, 2000.0])

    lower, upper, q = conformal_prediction_interval(y_true, y_pred, y_test, alpha=0.10)

    # level = 0.9 * 101 / 100 = 0.909 -> linear quantile of 1..100
    assert q == pytest.approx(1 + 99 * 0.909)
    assert (upper - lower).tolist() == pytest.approx([2 * q, 2 * q])
    assert ((lower + upper) / 2).tolist() == pytest.approx(y_test.tolist())

    # With few calibration points the level is clipped to 1.0: q is the largest residual.
    _, _, q_small = conformal_prediction_interval(
        pd.Series([1.0, 2.0, 5.0]), pd.Series([0.0, 0.0, 0.0]), y_test, alpha=0.05
    )
    assert q_small == pytest.approx(5.0)


def test_conformal_interval_covers_exchangeable_residuals():
    rng = np.random.default_rng(0)
    calib_true = pd.Series(rng.normal(size=2000))
    test_true = pd.Series(rng.normal(size=2000))
    zeros = pd.Series(np.zeros(2000))

    lower, upper, _ = conformal_prediction_interval(calib_true, zeros, zeros, alpha=0.05)
    coverage = ((test_true >= lower) & (test_true <= upper)).mean()

    assert 0.93 <= coverage <= 0.97


def synthetic_table(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    lag_24 = rng.normal(100.0, 10.0, size=n)
    return pd.DataFrame({"lag_24": lag_24, "y": 2 * lag_24 + 5})


def test_rolling_origin_backtest_folds_and_metrics():
    out = rolling_origin_backtest(
        synthetic_table(),
        target_col="y",
        train_funcs={"Naive": None, "Ridge": lambda X, y: train_ridge(X, y, alpha=1e-6)},
        predict_funcs={
            "Naive": lambda _model, X: predict_naive_lag24(X),
            "Ridge": lambda model, X: model.predict(X),
        },
        test_window=50,
        n_folds=3,
    )

    assert list(out.columns) == ["fold", "model", "RMSE", "MAE", "MAPE"]
    assert sorted(out["fold"].unique()) == [1, 2, 3]
    assert len(out) == 6

    ridge = out[out["model"] == "Ridge"]
    naive = out[out["model"] == "Naive"]
    assert (ridge["RMSE"] < 1e-3).all()  # y is exactly linear in lag_24
    assert (naive["RMSE"] > 50).all()  # y - lag_24 = lag_24 + 5, around 105


def test_rolling_origin_backtest_rejects_too_little_data():
    with pytest.raises(ValueError, match="too small"):
        rolling_origin_backtest(synthetic_table(100), "y", {}, {}, test_window=50, n_folds=2)


def test_tree_models_fit_a_small_table():
    from src.models import train_random_forest, train_xgboost

    table = synthetic_table(200)
    X, y = table[["lag_24"]], table["y"]

    rf = train_random_forest(X, y, n_estimators=10, max_depth=4)
    assert calculate_metrics(y, pd.Series(rf.predict(X), index=y.index))["MAPE"] < 0.05

    try:
        import xgboost  # noqa: F401
    except Exception as exc:  # native library missing (macOS without libomp)
        pytest.skip(f"xgboost cannot be loaded here: {type(exc).__name__}")
    xgb = train_xgboost(X, y, n_estimators=30, learning_rate=0.3, max_depth=3)
    assert calculate_metrics(y, pd.Series(xgb.predict(X), index=y.index))["MAPE"] < 0.05
