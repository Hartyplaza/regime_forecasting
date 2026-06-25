"""
modeling/ensemble.py
---------------------
Ensemble methods combining ARIMA / GARCH / LSTM predictions:
  - SimpleAverageEnsemble   : equal-weight mean
  - WeightedEnsemble        : user-specified or performance-inverse weights
  - StackingEnsemble        : meta-learner (Ridge) trained on OOS predictions
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class SimpleAverageEnsemble:
    """Equally-weighted average of base model predictions."""

    name = "SimpleAverage"

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        stack = np.stack(list(predictions.values()), axis=0)
        return stack.mean(axis=0)


class WeightedEnsemble:
    """
    Weighted average. Weights can be:
      - user-specified dict {model_name: weight}
      - inverse-MSE weights computed from a validation set
    """

    name = "WeightedEnsemble"

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights_ = weights

    def fit_weights(self,
                     val_preds: Dict[str, np.ndarray],
                     y_val: np.ndarray) -> "WeightedEnsemble":
        """Set inverse-MSE weights from validation predictions."""
        mses = {name: np.mean((p - y_val)**2) for name, p in val_preds.items()}
        inv  = {name: 1/mse for name, mse in mses.items()}
        total = sum(inv.values())
        self.weights_ = {name: v/total for name, v in inv.items()}
        logger.info("Ensemble weights: %s",
                    {k: f"{v:.3f}" for k, v in self.weights_.items()})
        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Call fit_weights() or pass weights to __init__.")
        result = np.zeros(len(next(iter(predictions.values()))))
        for name, preds in predictions.items():
            w = self.weights_.get(name, 0.0)
            result += w * np.array(preds)
        return result


class StackingEnsemble:
    """
    Stacking ensemble: trains a Ridge meta-learner on OOS base predictions.

    Usage
    -----
    >>> ens = StackingEnsemble()
    >>> ens.fit(val_preds_dict, y_val)      # train meta-learner
    >>> y_hat = ens.predict(test_preds_dict)
    """

    name = "Stacking"

    def __init__(self, alpha: float = 1.0, normalize: bool = True):
        self.alpha      = alpha
        self.normalize  = normalize
        self._meta      = Ridge(alpha=alpha, fit_intercept=True)
        self._scaler    = StandardScaler() if normalize else None
        self._model_order: List[str] = []

    def fit(self,
             val_preds: Dict[str, np.ndarray],
             y_val: np.ndarray) -> "StackingEnsemble":
        """
        Train meta-learner on out-of-sample base model predictions.

        Parameters
        ----------
        val_preds : {model_name: array of OOS predictions}
        y_val     : true targets aligned to val_preds
        """
        self._model_order = list(val_preds.keys())
        X_meta = np.column_stack([val_preds[m] for m in self._model_order])

        if self._scaler:
            X_meta = self._scaler.fit_transform(X_meta)

        self._meta.fit(X_meta, y_val)
        train_mse = np.mean((self._meta.predict(X_meta) - y_val)**2)
        logger.info("Stacking meta-learner trained | train MSE=%.6f", train_mse)
        return self

    def predict(self, test_preds: Dict[str, np.ndarray]) -> np.ndarray:
        X_meta = np.column_stack([test_preds[m] for m in self._model_order])
        if self._scaler:
            X_meta = self._scaler.transform(X_meta)
        return self._meta.predict(X_meta)

    @property
    def meta_coef(self) -> Dict[str, float]:
        """Meta-learner coefficients per base model."""
        return dict(zip(self._model_order, self._meta.coef_))
