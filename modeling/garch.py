"""
modeling/garch.py
------------------
GARCH family models for volatility forecasting.
Wraps the arch package with a clean sklearn-style API.

Models: GARCH(p,q), EGARCH, GJR-GARCH (asymmetric)
Distributions: Normal, Student-t, Skewed-t
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class GARCHForecaster:
    """
    GARCH(p,q) volatility forecaster using arch package.

    Parameters
    ----------
    p, q     : GARCH orders
    dist     : 't' (Student-t) | 'normal' | 'skewt'
    vol_model: 'GARCH' | 'EGARCH' | 'GJRGARCH'
    """

    name = "GARCH"

    def __init__(self,
                 p: int = 1,
                 q: int = 1,
                 dist: str = "t",
                 vol_model: str = "GARCH",
                 mean_model: str = "Constant"):
        self.p          = p
        self.q          = q
        self.dist       = dist
        self.vol_model  = vol_model
        self.mean_model = mean_model
        self._result    = None

    def fit(self, returns: pd.Series) -> "GARCHForecaster":
        from arch import arch_model
        r_pct = returns.dropna() * 100

        # arch package vol model name mapping
        vol_map = {
            'GARCH':    'GARCH',
            'EGARCH':   'EGARCH',
            'GJRGARCH': 'GARCH',   # GJR-GARCH uses o parameter
        }
        o_param = 1 if self.vol_model == 'GJRGARCH' else 0

        am = arch_model(
            r_pct,
            vol=vol_map.get(self.vol_model, self.vol_model),
            p=self.p, o=o_param, q=self.q,
            dist=self.dist,
            mean=self.mean_model,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._result = am.fit(disp="off", show_warning=False)

        self.name = f"{self.vol_model}({self.p},{self.q})-{self.dist}"
        logger.info("Fitted %s | AIC=%.2f | BIC=%.2f",
                    self.name, self._result.aic, self._result.bic)
        return self
    
    def predict_variance(self, h: int = 1) -> np.ndarray:
        """Forecast conditional variance (annualised σ²)."""
        if self._result is None:
            raise RuntimeError("Call fit() first.")
        fc = self._result.forecast(horizon=h, reindex=False)
        var_pct = fc.variance.values[-1]   # shape (h,)
        return var_pct / (100**2) * 252    # annualise, back to decimal

    def predict_volatility(self, h: int = 1) -> np.ndarray:
        """Forecast conditional volatility (annualised σ)."""
        return np.sqrt(self.predict_variance(h))

    @property
    def conditional_volatility(self) -> pd.Series:
        """In-sample conditional vol series (decimal, annualised)."""
        if self._result is None:
            raise RuntimeError("Call fit() first.")
        return (self._result.conditional_volatility / 100 * np.sqrt(252)
                ).rename("cond_vol")

    @property
    def params(self) -> pd.Series:
        return self._result.params if self._result else None

    @property
    def aic(self) -> Optional[float]:
        return self._result.aic if self._result else None

    @property
    def bic(self) -> Optional[float]:
        return self._result.bic if self._result else None

    def rolling_vol_predict(self,
                             returns: pd.Series,
                             train_size: int,
                             step: int = 21,
                             h: int = 1) -> pd.Series:
        """Walk-forward conditional volatility forecasts."""
        preds = {}
        for i in range(train_size, len(returns), step):
            try:
                self.fit(returns.iloc[:i])
                preds[returns.index[i]] = float(self.predict_volatility(h)[-1])
            except Exception as exc:
                logger.warning("GARCH fit failed at step %d: %s", i, exc)
        return pd.Series(preds, name=f"{self.name}_vol_h{h}")

    def summary_table(self) -> pd.DataFrame:
        """Return parameter estimates as a DataFrame."""
        if self._result is None:
            raise RuntimeError("Call fit() first.")
        s  = self._result.summary()
        df = pd.DataFrame({
            "param": self._result.params.index,
            "coef":  self._result.params.values,
            "std":   self._result.std_err.values,
            "t":     self._result.tvalues.values,
            "p":     self._result.pvalues.values,
        }).set_index("param")
        return df
