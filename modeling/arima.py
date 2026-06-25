"""
modeling/arima.py
------------------
ARIMA model wrapper with auto order selection (pmdarima),
rolling window fitting, and multi-step forecasting.
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ARIMAForecaster:
    """
    ARIMA forecaster wrapping pmdarima's auto_arima.

    Parameters
    ----------
    max_p, max_d, max_q : grid bounds for auto_arima
    ic                  : 'aic' | 'bic' — information criterion
    seasonal            : include seasonal terms (SARIMA)
    """

    name = "ARIMA"

    def __init__(self,
                 max_p: int = 3,
                 max_d: int = 2,
                 max_q: int = 3,
                 ic: str = "aic",
                 seasonal: bool = False):
        self.max_p    = max_p
        self.max_d    = max_d
        self.max_q    = max_q
        self.ic       = ic
        self.seasonal = seasonal
        self._model   = None
        self.order_   = None

    def fit(self, y_train: pd.Series) -> "ARIMAForecaster":
        try:
            import pmdarima as pm
        except ImportError:
            raise ImportError("Install pmdarima: pip install pmdarima")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model = pm.auto_arima(
                y_train.dropna(),
                max_p=self.max_p, max_d=self.max_d, max_q=self.max_q,
                information_criterion=self.ic,
                seasonal=self.seasonal,
                stepwise=True,
                suppress_warnings=True,
                error_action="ignore",
            )
        self.order_ = self._model.order
        logger.info("ARIMA order selected: %s", self.order_)
        return self

    def predict(self, h: int = 1) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() first.")
        fc = self._model.predict(n_periods=h)
        return np.array(fc)

    def predict_interval(self, h: int = 1,
                          alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (point_forecast, lower_ci, upper_ci)."""
        fc, ci = self._model.predict(n_periods=h, return_conf_int=True, alpha=alpha)
        return np.array(fc), np.array(ci[:, 0]), np.array(ci[:, 1])

    def rolling_predict(self, y: pd.Series,
                         train_size: int,
                         step: int = 1,
                         refit_every: int = 21) -> pd.Series:
        """
        Walk-forward ARIMA predictions.
        Refits every `refit_every` steps to track non-stationarity.
        """
        preds  = {}
        fitted = False
        count  = 0

        for i in range(train_size, len(y), step):
            refit = (not fitted) or (count % refit_every == 0)
            if refit:
                self.fit(y.iloc[:i])
                fitted = True
            else:
                # Update model with latest observation
                self._model.update(y.iloc[i-1:i])

            preds[y.index[i]] = float(self.predict(1)[0])
            count += 1

        return pd.Series(preds, name=self.name)

    @property
    def aic(self) -> Optional[float]:
        return self._model.aic() if self._model else None

    @property
    def bic(self) -> Optional[float]:
        return self._model.bic() if self._model else None
