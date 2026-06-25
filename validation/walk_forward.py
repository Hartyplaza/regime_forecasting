"""
validation/walk_forward.py
---------------------------
Walk-forward (expanding window) cross-validator for time series models.
Generates paper-quality OOS evaluation respecting temporal order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import all_metrics

logger = logging.getLogger(__name__)


@dataclass
class WFSplit:
    """One walk-forward split."""
    fold:       int
    train_idx:  np.ndarray
    test_idx:   np.ndarray
    train_start: pd.Timestamp
    train_end:   pd.Timestamp
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp


class WalkForwardValidator:
    """
    Expanding-window walk-forward validator.

    Parameters
    ----------
    initial_train_size : number of observations in first training window
    step_size          : observations to advance per fold
    min_train_size     : minimum training size (for shrinking-window variant)
    """

    def __init__(self,
                 initial_train_size: int = 504,
                 step_size: int = 21,
                 min_train_size: int = 252):
        self.initial_train_size = initial_train_size
        self.step_size          = step_size
        self.min_train_size     = min_train_size

    def splits(self, y: pd.Series) -> Generator[WFSplit, None, None]:
        """Yield WFSplit objects for each fold."""
        n    = len(y)
        idx  = np.arange(n)
        fold = 0

        for train_end in range(self.initial_train_size, n, self.step_size):
            test_end   = min(train_end + self.step_size, n)
            train_idx  = idx[:train_end]
            test_idx   = idx[train_end:test_end]

            if len(test_idx) == 0:
                break

            yield WFSplit(
                fold        = fold,
                train_idx   = train_idx,
                test_idx    = test_idx,
                train_start = y.index[train_idx[0]],
                train_end   = y.index[train_idx[-1]],
                test_start  = y.index[test_idx[0]],
                test_end    = y.index[test_idx[-1]],
            )
            fold += 1

    def n_splits(self, y: pd.Series) -> int:
        return sum(1 for _ in self.splits(y))

    def evaluate(self,
                  model_fn: Callable[[pd.Series], Callable[[pd.Series], np.ndarray]],
                  y: pd.Series,
                  verbose: bool = True) -> pd.DataFrame:
        """
        Run walk-forward evaluation for a model.

        Parameters
        ----------
        model_fn : callable that takes y_train and returns a predict callable.
                   Example:
                       def model_fn(y_train):
                           m = ARIMAForecaster(); m.fit(y_train)
                           def predict(y_test): return m.predict(len(y_test))
                           return predict
        y        : full return series (DatetimeIndex)

        Returns
        -------
        DataFrame with per-fold metrics
        """
        fold_results = []

        for split in self.splits(y):
            y_train = y.iloc[split.train_idx]
            y_test  = y.iloc[split.test_idx]

            try:
                predict_fn = model_fn(y_train)
                y_pred     = np.array(predict_fn(y_test))[:len(y_test)]
                metrics    = all_metrics(y_test.values, y_pred)
                metrics.update({
                    "fold":        split.fold,
                    "train_start": split.train_start,
                    "train_end":   split.train_end,
                    "test_start":  split.test_start,
                    "test_end":    split.test_end,
                    "n_train":     len(y_train),
                    "n_test":      len(y_test),
                })
                fold_results.append(metrics)

                if verbose:
                    logger.info("Fold %3d | test %s → %s | RMSE=%.6f DA=%.3f",
                                split.fold,
                                split.test_start.date(),
                                split.test_end.date(),
                                metrics["RMSE"], metrics["DA"])

            except Exception as exc:
                logger.warning("Fold %d failed: %s", split.fold, exc)

        return pd.DataFrame(fold_results).set_index("fold")

    def summary(self, fold_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate fold results (mean ± std)."""
        num_cols = fold_df.select_dtypes(include=[np.number]).columns
        agg = fold_df[num_cols].agg(["mean", "std"])
        return agg.T
