"""
feature_engineering/volatility.py
-----------------------------------
Volatility estimators: realized vol, Garman-Klass, Parkinson,
EWMA, GARCH proxy, vol-of-vol, regime labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Optional


def realized_volatility(returns: pd.Series,
                         window: int = 21,
                         annualize: bool = True,
                         periods: int = 252) -> pd.Series:
    """Rolling realized volatility (std dev of log returns)."""
    rv = returns.rolling(window, min_periods=window // 2).std()
    return (rv * np.sqrt(periods) if annualize else rv).rename(f"rv_{window}d")


def multi_window_rv(returns: pd.Series,
                     windows: List[int] = (5, 10, 21, 63),
                     annualize: bool = True) -> pd.DataFrame:
    """Realized vol over multiple windows."""
    return pd.DataFrame(
        {f"rv_{w}d": realized_volatility(returns, w, annualize) for w in windows}
    )


def garman_klass_vol(df: pd.DataFrame,
                      window: int = 21,
                      annualize: bool = True,
                      periods: int = 252) -> pd.Series:
    """Garman-Klass OHLC volatility estimator."""
    log_hl = np.log(df["High"] / df["Low"])
    log_co = np.log(df["Close"] / df["Open"])
    gk = (0.5 * log_hl**2 - (2*np.log(2) - 1) * log_co**2)
    rv = gk.rolling(window, min_periods=window//2).mean().apply(np.sqrt)
    return (rv * np.sqrt(periods) if annualize else rv).rename(f"gk_vol_{window}d")


def parkinson_vol(df: pd.DataFrame,
                   window: int = 21,
                   annualize: bool = True,
                   periods: int = 252) -> pd.Series:
    """Parkinson high-low range estimator."""
    factor = 1 / (4 * np.log(2))
    rv = (factor * np.log(df["High"]/df["Low"])**2
          ).rolling(window, min_periods=window//2).mean().apply(np.sqrt)
    return (rv * np.sqrt(periods) if annualize else rv).rename(f"pk_vol_{window}d")


def ewma_volatility(returns: pd.Series,
                     lambda_: float = 0.94,
                     annualize: bool = True,
                     periods: int = 252) -> pd.Series:
    """RiskMetrics EWMA volatility (λ=0.94)."""
    ewma_var = (returns**2).ewm(alpha=1-lambda_, adjust=False).mean()
    rv = np.sqrt(ewma_var)
    return (rv * np.sqrt(periods) if annualize else rv).rename(f"ewma_vol")


def garch_volatility_proxy(returns: pd.Series, p: int = 1, q: int = 1) -> pd.Series:
    """Fit GARCH(p,q) and return conditional volatility. Requires arch package."""
    from arch import arch_model
    am  = arch_model(returns.dropna() * 100, vol="Garch", p=p, q=q,
                     dist="t", mean="Constant")
    res = am.fit(disp="off", show_warning=False)
    return (res.conditional_volatility / 100).rename(f"garch_{p}{q}_vol")


def vol_regime_labels(rv: pd.Series,
                       low_pct: float = 33.0,
                       high_pct: float = 67.0) -> pd.Series:
    """Label vol regime: 0=Low, 1=Medium, 2=High by percentile thresholds."""
    lo = np.percentile(rv.dropna(), low_pct)
    hi = np.percentile(rv.dropna(), high_pct)
    labels = pd.Series(np.nan, index=rv.index, dtype="Int8")
    labels[rv < lo]              = 0
    labels[(rv >= lo) & (rv<hi)] = 1
    labels[rv >= hi]             = 2
    return labels.rename("vol_regime")


def build_volatility_features(returns: pd.Series,
                                df_ohlc: Optional[pd.DataFrame] = None,
                                windows: List[int] = (5, 10, 21, 63),
                                symbol: str = "") -> pd.DataFrame:
    """Complete volatility feature set for one asset."""
    pfx   = f"{symbol}_" if symbol else ""
    parts = [multi_window_rv(returns, windows)]

    if df_ohlc is not None:
        for w in windows:
            parts.append(garman_klass_vol(df_ohlc, w).to_frame())
            parts.append(parkinson_vol(df_ohlc, w).to_frame())

    parts.append(ewma_volatility(returns).to_frame())

    rv21 = realized_volatility(returns, 21, annualize=False)
    parts.append(rv21.rolling(21).std().rename("vol_of_vol").to_frame())

    out = pd.concat(parts, axis=1)
    out.columns = [f"{pfx}{c}" for c in out.columns]
    return out
