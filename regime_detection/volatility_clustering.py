"""
regime_detection/volatility_clustering.py
------------------------------------------
Simple volatility-percentile regime classifier.
Faster than HMM; used as a baseline regime detector and feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple

REGIME_NAMES = {0: "Low-Vol", 1: "Medium-Vol", 2: "High-Vol"}


class VolatilityClusterRegime:
    """
    Label regimes by rolling realised volatility percentile thresholds.

    Parameters
    ----------
    rv_window   : rolling window for realised vol (days)
    low_pct     : percentile below which = Low-Vol regime
    high_pct    : percentile above which = High-Vol regime
    """

    def __init__(self,
                 rv_window: int  = 21,
                 low_pct:  float = 33.0,
                 high_pct: float = 67.0):
        self.rv_window = rv_window
        self.low_pct   = low_pct
        self.high_pct  = high_pct
        self._lo_thresh: float = 0.0
        self._hi_thresh: float = 0.0

    def fit(self, returns: pd.Series) -> "VolatilityClusterRegime":
        rv = self._rv(returns)
        self._lo_thresh = float(np.percentile(rv.dropna(), self.low_pct))
        self._hi_thresh = float(np.percentile(rv.dropna(), self.high_pct))
        return self

    def predict(self, returns: pd.Series) -> pd.Series:
        rv     = self._rv(returns)
        labels = pd.Series(1, index=rv.index, dtype="Int8", name="vol_regime")
        labels[rv <  self._lo_thresh] = 0
        labels[rv >= self._hi_thresh] = 2
        return labels

    def fit_predict(self, returns: pd.Series) -> pd.Series:
        return self.fit(returns).predict(returns)

    def regime_stats(self, returns: pd.Series) -> pd.DataFrame:
        labels = self.fit_predict(returns)
        rows   = []
        for r in [0, 1, 2]:
            mask  = labels == r
            ret_r = returns[mask]
            rows.append({
                "regime":   REGIME_NAMES[r],
                "n_days":   int(mask.sum()),
                "pct":      round(mask.mean() * 100, 1),
                "ann_ret":  round(ret_r.mean() * 252, 4),
                "ann_vol":  round(ret_r.std() * np.sqrt(252), 4),
                "sharpe":   round(ret_r.mean() / ret_r.std() * np.sqrt(252), 3)
                            if ret_r.std() > 0 else np.nan,
            })
        return pd.DataFrame(rows).set_index("regime")

    def thresholds(self) -> Tuple[float, float]:
        return self._lo_thresh, self._hi_thresh

    def _rv(self, returns: pd.Series) -> pd.Series:
        return (returns.rolling(self.rv_window, min_periods=self.rv_window // 2)
                       .std() * np.sqrt(252))
