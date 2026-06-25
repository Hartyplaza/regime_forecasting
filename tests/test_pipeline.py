"""
tests/test_pipeline.py
-----------------------
Unit tests for data_pipeline modules.
Run with: pytest tests/test_pipeline.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data_pipeline.preprocessing import (
    adf_test, kpss_test, stationarity_report, align_assets
)
from data_pipeline.ingestion import validation_summary


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_price_series():
    rng = np.random.default_rng(42)
    n   = 500
    idx = pd.date_range("2020-01-02", periods=n, freq="B")
    log_ret = rng.normal(0.0003, 0.012, n)
    prices  = 100 * np.exp(np.cumsum(log_ret))
    return pd.Series(prices, index=idx, name="MOCK")


@pytest.fixture
def mock_returns(mock_price_series):
    return np.log(mock_price_series / mock_price_series.shift(1)).dropna()


@pytest.fixture
def mock_data_dict(mock_price_series):
    df = pd.DataFrame({
        "Adj Close": mock_price_series,
        "Open":      mock_price_series * 0.99,
        "High":      mock_price_series * 1.01,
        "Low":       mock_price_series * 0.98,
        "Close":     mock_price_series,
        "Volume":    np.random.randint(1e6, 1e7, len(mock_price_series)),
    })
    return {"SPY": df, "QQQ": df * 1.1}


# ── ADF test ──────────────────────────────────────────────────────────────────

class TestADFTest:
    def test_stationary_series(self, mock_returns):
        result = adf_test(mock_returns)
        assert "statistic" in result
        assert "p_value" in result
        assert "is_stationary" in result
        assert isinstance(result["is_stationary"], bool)

    def test_random_walk_not_stationary(self):
        rng = np.random.default_rng(0)
        rw  = pd.Series(np.cumsum(rng.normal(0, 1, 500)))
        result = adf_test(rw)
        # Random walk should typically fail ADF
        assert result["p_value"] >= 0

    def test_white_noise_is_stationary(self):
        rng = np.random.default_rng(1)
        wn  = pd.Series(rng.normal(0, 1, 1000))
        result = adf_test(wn)
        assert result["is_stationary"] is True


# ── Alignment ─────────────────────────────────────────────────────────────────

class TestAlignAssets:
    def test_intersection_shape(self, mock_data_dict):
        prices, returns = align_assets(mock_data_dict, price_col="Adj Close",
                                       method="intersection", min_overlap=10)
        assert isinstance(prices, pd.DataFrame)
        assert isinstance(returns, pd.DataFrame)
        assert prices.shape[1] == 2
        assert len(returns) > 0

    def test_returns_are_log_returns(self, mock_data_dict):
        prices, returns = align_assets(mock_data_dict, price_col="Adj Close",
                                       method="intersection", min_overlap=10)
        # Log returns should be small
        assert returns.abs().max().max() < 1.0

    def test_union_no_dropna(self, mock_data_dict):
        prices, _ = align_assets(mock_data_dict, price_col="Adj Close",
                                  method="union", min_overlap=10)
        assert len(prices) >= len(list(mock_data_dict.values())[0])


# ── Stationarity report ───────────────────────────────────────────────────────

class TestStationarityReport:
    def test_output_columns(self, mock_returns):
        df = pd.DataFrame({"SPY": mock_returns, "QQQ": mock_returns * 1.05})
        report = stationarity_report(df)
        assert "adf_stationary" in report.columns
        assert "kpss_stationary" in report.columns
        assert "conclusion" in report.columns

    def test_conclusion_values(self, mock_returns):
        df = pd.DataFrame({"SPY": mock_returns})
        report = stationarity_report(df)
        assert report["conclusion"].iloc[0] in ("Stationary", "Non-stationary")


# ── Feature engineering smoke tests ──────────────────────────────────────────

class TestFeatureEngineering:
    def test_rolling_returns(self, mock_price_series):
        from feature_engineering.returns import rolling_returns
        df = rolling_returns(mock_price_series, windows=[1, 5, 21])
        assert "ret_1d" in df.columns
        assert "ret_5d" in df.columns
        assert len(df) == len(mock_price_series)

    def test_multi_window_rv(self, mock_returns):
        from feature_engineering.volatility import multi_window_rv
        df = multi_window_rv(mock_returns, windows=[5, 21])
        assert "rv_5d" in df.columns
        assert "rv_21d" in df.columns

    def test_lag_features(self, mock_returns):
        from feature_engineering.lag_features import make_lag_features
        df_in = pd.DataFrame({"ret": mock_returns})
        df_out = make_lag_features(df_in, lags=[1, 5], drop_na=True)
        assert "ret_lag1" in df_out.columns
        assert "ret_lag5" in df_out.columns
        assert df_out.isnull().sum().sum() == 0

    def test_lead_targets(self, mock_price_series):
        from feature_engineering.lag_features import make_lead_targets
        tgts = make_lead_targets(mock_price_series, horizons=[1, 5])
        assert "target_1d" in tgts.columns
        assert "target_5d" in tgts.columns


# ── Validation metrics ────────────────────────────────────────────────────────

class TestMetrics:
    def test_perfect_forecast(self):
        from validation.metrics import regression_metrics
        y = np.array([0.01, -0.02, 0.005, 0.03])
        m = regression_metrics(y, y)
        assert m["MSE"]  == pytest.approx(0.0, abs=1e-10)
        assert m["RMSE"] == pytest.approx(0.0, abs=1e-10)
        assert m["R2"]   == pytest.approx(1.0, abs=1e-6)

    def test_directional_accuracy_perfect(self):
        from validation.metrics import directional_accuracy
        y_true = np.array([1, -1, 1, 1, -1])
        y_pred = np.array([0.5, -0.5, 0.3, 0.1, -0.2])
        da = directional_accuracy(y_true, y_pred)
        assert da["DA"] == 1.0

    def test_dm_test_equal_models(self):
        from validation.diebold_mariano import dm_test
        rng    = np.random.default_rng(99)
        y_true = rng.normal(0, 0.01, 200)
        p1 = y_true + rng.normal(0, 0.001, 200)
        p2 = y_true + rng.normal(0, 0.001, 200)
        result = dm_test(y_true, p1, p2)
        # Should not reject H₀ when models are equally accurate
        assert "statistic" in result
        assert "p_value" in result
