"""
modeling/baselines.py
----------------------
Baseline forecasters used as benchmarks in the paper:
  - RandomWalkForecast   : tomorrow = today  (Efficient Market Hypothesis)
  - HistoricalMeanForecast : always predicts expanding-window mean return
  - AR1Forecast           : AR(1) model fitted on a rolling window
  - SeasonalNaive         : repeat same weekday return from prior week

All follow the same interface:
    fit(y_train) -> self
    predict(h)   -> np.ndarray of length h
    rolling_predict(y, train_size, step) -> pd.Series of OOS predictions
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


class RandomWalkForecast:
    """Naive random walk: predict 0 return (EMH null)."""

    name = "RandomWalk"

    def fit(self, y_train: pd.Series) -> "RandomWalkForecast":
        self._last = float(y_train.iloc[-1])
        return self

    def predict(self, h: int = 1) -> np.ndarray:
        return np.zeros(h)

    def rolling_predict(self, y: pd.Series,
                         train_size: int,
                         step: int = 1) -> pd.Series:
        preds = {}
        for i in range(train_size, len(y), step):
            preds[y.index[i]] = 0.0
        return pd.Series(preds, name=self.name)


class HistoricalMeanForecast:
    """Always predicts the expanding-window mean return."""

    name = "HistoricalMean"

    def fit(self, y_train: pd.Series) -> "HistoricalMeanForecast":
        self._mean = float(y_train.mean())
        return self

    def predict(self, h: int = 1) -> np.ndarray:
        return np.full(h, self._mean)

    def rolling_predict(self, y: pd.Series,
                         train_size: int,
                         step: int = 1) -> pd.Series:
        preds = {}
        for i in range(train_size, len(y), step):
            preds[y.index[i]] = float(y.iloc[:i].mean())
        return pd.Series(preds, name=self.name)


class AR1Forecast:
    """
    AR(1) model fitted via OLS on a rolling window.
    y_t = c + phi * y_{t-1} + e_t
    """

    name = "AR1"

    def __init__(self, window: Optional[int] = None):
        self.window = window   # None → expanding
        self._phi: float = 0.0
        self._c:   float = 0.0

    def fit(self, y_train: pd.Series) -> "AR1Forecast":
        y = y_train.values
        y_lag = y[:-1]
        y_cur = y[1:]
        # OLS: [c, phi]
        X = np.column_stack([np.ones_like(y_lag), y_lag])
        coef, *_ = np.linalg.lstsq(X, y_cur, rcond=None)
        self._c, self._phi = float(coef[0]), float(coef[1])
        self._last = float(y[-1])
        return self

    def predict(self, h: int = 1) -> np.ndarray:
        preds = []
        last  = self._last
        for _ in range(h):
            nxt  = self._c + self._phi * last
            preds.append(nxt)
            last = nxt
        return np.array(preds)

    def rolling_predict(self, y: pd.Series,
                         train_size: int,
                         step: int = 1) -> pd.Series:
        preds = {}
        for i in range(train_size, len(y), step):
            window_data = (y.iloc[i - self.window:i]
                           if self.window else y.iloc[:i])
            self.fit(window_data)
            preds[y.index[i]] = self.predict(1)[0]
        return pd.Series(preds, name=self.name)


class SeasonalNaiveForecast:
    """Repeat the return from the same weekday last week (lag=5)."""

    name = "SeasonalNaive"

    def fit(self, y_train: pd.Series) -> "SeasonalNaiveForecast":
        self._y_train = y_train.copy()
        return self

    def predict(self, h: int = 1) -> np.ndarray:
        lag5 = self._y_train.iloc[-5:].values
        out  = []
        for i in range(h):
            out.append(float(lag5[i % 5]))
        return np.array(out)

    def rolling_predict(self, y: pd.Series,
                         train_size: int,
                         step: int = 1) -> pd.Series:
        preds = {}
        for i in range(train_size, len(y), step):
            if i >= 5:
                preds[y.index[i]] = float(y.iloc[i - 5])
            else:
                preds[y.index[i]] = 0.0
        return pd.Series(preds, name=self.name)


# ── Convenience factory ───────────────────────────────────────────────────────

def get_all_baselines(ar1_window: Optional[int] = 252) -> list:
    """Return a list of all baseline model instances."""
    return [
        RandomWalkForecast(),
        HistoricalMeanForecast(),
        AR1Forecast(window=ar1_window),
        SeasonalNaiveForecast(),
    ]
