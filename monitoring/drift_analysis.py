"""
monitoring/drift_analysis.py
-----------------------------
Feature and prediction drift detection:
  - PSIDriftDetector : Population Stability Index
  - KSDriftDetector  : Kolmogorov-Smirnov two-sample test
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# PSI thresholds (standard risk-management convention)
PSI_STABLE   = 0.10   # no significant change
PSI_MODERATE = 0.20   # moderate drift
# PSI > 0.20 → significant drift, retraining warranted


class PSIDriftDetector:
    """
    Population Stability Index for detecting distribution drift.

    PSI = Σ (actual% - expected%) * ln(actual% / expected%)

    PSI < 0.10   → stable
    0.10–0.20    → moderate change
    PSI > 0.20   → significant drift → retrain
    """

    def __init__(self, n_bins: int = 10, epsilon: float = 1e-4):
        self.n_bins  = n_bins
        self.epsilon = epsilon
        self._bins: Optional[np.ndarray] = None

    def fit(self, reference: np.ndarray) -> "PSIDriftDetector":
        """Set reference distribution from training data."""
        reference = np.array(reference)
        _, self._bins = np.histogram(reference, bins=self.n_bins)
        return self

    def score(self, current: np.ndarray) -> float:
        """Compute PSI between reference and current distributions."""
        if self._bins is None:
            raise RuntimeError("Call fit() first.")
        current  = np.array(current)
        ref_hist, _ = np.histogram(self._reference_counts if hasattr(self, "_reference_counts")
                                   else current, bins=self._bins)
        cur_hist, _ = np.histogram(current, bins=self._bins)

        # Normalise
        ref_pct = (ref_hist + self.epsilon) / (ref_hist.sum() + self.epsilon * len(ref_hist))
        cur_pct = (cur_hist + self.epsilon) / (cur_hist.sum() + self.epsilon * len(cur_hist))

        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return round(psi, 6)

    def fit_score(self, reference: np.ndarray, current: np.ndarray) -> dict:
        """Fit on reference and score current in one call."""
        # Reference histogram
        ref = np.array(reference)
        cur = np.array(current)
        bins_arr = np.histogram_bin_edges(ref, bins=self.n_bins)

        ref_hist, _ = np.histogram(ref, bins=bins_arr)
        cur_hist, _ = np.histogram(cur, bins=bins_arr)

        ref_pct = (ref_hist + self.epsilon) / (ref_hist.sum() + self.epsilon * len(ref_hist))
        cur_pct = (cur_hist + self.epsilon) / (cur_hist.sum() + self.epsilon * len(cur_hist))

        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

        level = ("Stable" if psi < PSI_STABLE else
                 "Moderate" if psi < PSI_MODERATE else
                 "Significant")

        return {
            "psi":       round(psi, 6),
            "level":     level,
            "retrain":   psi > PSI_MODERATE,
        }

    def rolling_psi(self,
                     series: pd.Series,
                     train_end: int,
                     window: int = 63) -> pd.Series:
        """
        Compute rolling PSI comparing expanding reference to rolling window.

        Parameters
        ----------
        series    : full feature series
        train_end : index of end of training period
        window    : size of rolling current window
        """
        psi_vals = {}
        ref = series.iloc[:train_end].values

        for i in range(train_end + window, len(series), window // 2):
            cur = series.iloc[i - window:i].values
            res = self.fit_score(ref, cur)
            psi_vals[series.index[i]] = res["psi"]

        return pd.Series(psi_vals, name="psi")


class KSDriftDetector:
    """
    Two-sample Kolmogorov-Smirnov test for distribution drift.
    H₀: reference and current come from the same distribution.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha      = alpha
        self._reference: Optional[np.ndarray] = None

    def fit(self, reference: np.ndarray) -> "KSDriftDetector":
        self._reference = np.array(reference)
        return self

    def score(self, current: np.ndarray) -> dict:
        if self._reference is None:
            raise RuntimeError("Call fit() first.")
        stat, pval = stats.ks_2samp(self._reference, np.array(current))
        return {
            "ks_stat":  round(stat, 6),
            "p_value":  round(pval, 6),
            "drift":    pval < self.alpha,
        }

    def rolling_ks(self,
                    series: pd.Series,
                    train_end: int,
                    window: int = 63) -> pd.DataFrame:
        """Rolling KS test against training reference."""
        self.fit(series.iloc[:train_end].values)
        rows = {}
        for i in range(train_end + window, len(series), window // 2):
            cur      = series.iloc[i - window:i].values
            res      = self.score(cur)
            rows[series.index[i]] = res
        return pd.DataFrame(rows).T
