"""
feature_engineering/returns.py
--------------------------------
Return features: log/simple returns, rolling multi-horizon returns,
momentum signals, drawdown metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Optional


def compute_returns(prices: pd.Series, method: str = "log") -> pd.Series:
    """Compute period returns. method: 'log' | 'simple'."""
    if method == "log":
        return np.log(prices / prices.shift(1))
    elif method == "simple":
        return prices.pct_change()
    raise ValueError(f"method must be 'log' or 'simple', got '{method}'")


def rolling_returns(prices: pd.Series,
                     windows: List[int] = (1, 5, 10, 21, 63),
                     method: str = "log") -> pd.DataFrame:
    """Multi-horizon rolling returns. Returns columns: ret_{w}d."""
    frames = {}
    for w in windows:
        frames[f"ret_{w}d"] = (np.log(prices / prices.shift(w))
                                if method == "log"
                                else prices.pct_change(w))
    return pd.DataFrame(frames, index=prices.index)


def momentum_signals(prices: pd.Series,
                      lookback: int = 252,
                      skip: int = 21) -> pd.DataFrame:
    """12-1 momentum and sub-horizon variants."""
    return pd.DataFrame({
        "mom_12_1":  np.log(prices / prices.shift(lookback)),
        "mom_long":  np.log(prices.shift(skip) / prices.shift(lookback)),
        "mom_short": np.log(prices / prices.shift(skip)),
    }, index=prices.index)


def max_drawdown(prices: pd.Series, window: Optional[int] = None) -> pd.Series:
    """Rolling max drawdown from peak. window=None → expanding."""
    peak = (prices.rolling(window, min_periods=1).max()
            if window else prices.cummax())
    return (prices - peak) / peak


def build_return_features(prices: pd.Series,
                           windows: List[int] = (1, 5, 10, 21, 63),
                           symbol: str = "") -> pd.DataFrame:
    """All return-based features for one asset, columns prefixed by symbol."""
    pfx = f"{symbol}_" if symbol else ""
    df  = rolling_returns(prices, windows)
    df.columns = [f"{pfx}{c}" for c in df.columns]
    mom = momentum_signals(prices)
    mom.columns = [f"{pfx}{c}" for c in mom.columns]
    mdd    = max_drawdown(prices).rename(f"{pfx}mdd")
    mdd_21 = max_drawdown(prices, window=21).rename(f"{pfx}mdd_21d")
    return pd.concat([df, mom, mdd, mdd_21], axis=1)
