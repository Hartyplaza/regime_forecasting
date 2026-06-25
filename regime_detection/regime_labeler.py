"""
regime_detection/regime_labeler.py
------------------------------------
Gaussian HMM-based regime labeling using hmmlearn.
Labels: 0=Low-vol/Bull, 1=Medium, 2=High-vol/Bear (re-ordered by mean return).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RegimeLabeler:
    """
    Hidden Markov Model regime detector.

    Parameters
    ----------
    n_regimes         : number of hidden states
    n_iter            : EM iterations
    covariance_type   : 'full' | 'diag' | 'tied' | 'spherical'
    features          : list of feature columns to use for HMM
                        (default: ['log_return', 'rv_21d'])
    random_state      : reproducibility
    """

    def __init__(self,
                 n_regimes: int = 3,
                 n_iter: int = 100,
                 covariance_type: str = "full",
                 random_state: int = 42):
        self.n_regimes        = n_regimes
        self.n_iter           = n_iter
        self.covariance_type  = covariance_type
        self.random_state     = random_state
        self._model           = None
        self._regime_map: dict = {}   # raw label → ordered label

    def fit(self, X: pd.DataFrame) -> "RegimeLabeler":
        """
        Fit HMM on feature matrix X.

        Parameters
        ----------
        X : DataFrame with features (e.g. log_return, realized_vol)
        """
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            raise ImportError("Install hmmlearn: pip install hmmlearn")

        X_arr = X.values.astype(np.float64)
        X_arr = (X_arr - X_arr.mean(0)) / (X_arr.std(0) + 1e-8)

        self._model = GaussianHMM(
            n_components     = self.n_regimes,
            covariance_type  = self.covariance_type,
            n_iter           = self.n_iter,
            random_state     = self.random_state,
        )
        self._model.fit(X_arr)

        # Order regimes by mean of first feature (typically return → bull/bear order)
        raw_labels   = self._model.predict(X_arr)
        mean_by_state = {s: X_arr[raw_labels == s, 0].mean()
                         for s in range(self.n_regimes)}
        ordered = sorted(mean_by_state, key=mean_by_state.get)
        self._regime_map = {raw: ordered_idx
                            for ordered_idx, raw in enumerate(ordered)}

        logger.info("HMM fitted | log-likelihood=%.2f | regimes=%d",
                    self._model.score(X_arr), self.n_regimes)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Return regime labels (ordered 0=bear … n-1=bull) for X."""
        self._need_fitted()
        X_arr  = X.values.astype(np.float64)
        X_arr  = (X_arr - X_arr.mean(0)) / (X_arr.std(0) + 1e-8)
        raw    = self._model.predict(X_arr)
        labels = pd.Series([self._regime_map[r] for r in raw],
                           index=X.index, name="regime", dtype="Int8")
        return labels

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return state probabilities (re-ordered)."""
        self._need_fitted()
        X_arr = X.values.astype(np.float64)
        X_arr = (X_arr - X_arr.mean(0)) / (X_arr.std(0) + 1e-8)
        proba = self._model.predict_proba(X_arr)

        # Reorder columns to match regime_map
        ordered_cols = sorted(self._regime_map, key=self._regime_map.get)
        proba_reordered = proba[:, ordered_cols]
        cols = [f"p_regime_{i}" for i in range(self.n_regimes)]
        return pd.DataFrame(proba_reordered, index=X.index, columns=cols)

    def regime_stats(self, X: pd.DataFrame,
                      returns: pd.Series) -> pd.DataFrame:
        """Summary statistics per regime."""
        self._need_fitted()
        labels = self.predict(X)
        rows   = []
        for r in range(self.n_regimes):
            mask = labels == r
            ret_r = returns[mask]
            rows.append({
                "regime":    r,
                "n_days":    int(mask.sum()),
                "pct_days":  round(mask.mean() * 100, 1),
                "mean_ret":  round(ret_r.mean() * 252, 4),
                "ann_vol":   round(ret_r.std() * np.sqrt(252), 4),
                "sharpe":    round((ret_r.mean() / ret_r.std() * np.sqrt(252)), 3)
                             if ret_r.std() > 0 else np.nan,
                "min_ret":   round(ret_r.min(), 4),
                "max_ret":   round(ret_r.max(), 4),
            })
        return pd.DataFrame(rows).set_index("regime")

    def transition_matrix(self) -> pd.DataFrame:
        """Return the HMM transition probability matrix (re-ordered)."""
        self._need_fitted()
        tmat = self._model.transmat_
        # Reorder
        order = sorted(self._regime_map, key=self._regime_map.get)
        tmat  = tmat[np.ix_(order, order)]
        idx   = [f"regime_{i}" for i in range(self.n_regimes)]
        return pd.DataFrame(tmat, index=idx, columns=idx)

    def _need_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError("Call fit() first.")
