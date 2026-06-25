"""
feature_engineering/lag_features.py
-------------------------------------
Lag features, lead targets, feature matrix assembly, temporal splitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple


def make_lag_features(df: pd.DataFrame,
                       columns: Optional[List[str]] = None,
                       lags: List[int] = (1, 2, 3, 5, 10),
                       drop_na: bool = True) -> pd.DataFrame:
    """Lag specified columns by each lag period. Columns gain suffix _lag{k}."""
    cols  = columns or list(df.columns)
    parts = [df]
    for col in cols:
        for k in lags:
            parts.append(df[col].shift(k).rename(f"{col}_lag{k}"))
    result = pd.concat(parts, axis=1)
    return result.dropna() if drop_na else result


def make_lead_targets(series: pd.Series,
                       horizons: List[int] = (1, 5, 10),
                       method: str = "log_return") -> pd.DataFrame:
    """
    Multi-horizon forward targets.

    method: 'log_return' | 'simple' | 'direction'
    """
    frames = {}
    for h in horizons:
        if method == "log_return":
            tgt = np.log(series.shift(-h) / series)
        elif method == "simple":
            tgt = series.shift(-h) / series - 1
        elif method == "direction":
            tgt = (np.log(series.shift(-h) / series) > 0).astype(int)
        else:
            raise ValueError(f"Unknown method: {method}")
        frames[f"target_{h}d"] = tgt
    return pd.DataFrame(frames, index=series.index)


def build_feature_matrix(prices: pd.DataFrame,
                          returns: pd.DataFrame,
                          vol_features: Optional[pd.DataFrame] = None,
                          lags: List[int] = (1, 2, 3, 5, 10),
                          target_col: str = "SPY",
                          target_horizon: int = 5,
                          target_method: str = "log_return") -> Tuple[pd.DataFrame, pd.Series]:
    """Assemble (X, y) ready for modelling."""
    ret_lags = make_lag_features(returns, lags=lags, drop_na=False)
    parts    = [ret_lags]
    if vol_features is not None:
        parts.append(vol_features)
    features = pd.concat(parts, axis=1)

    price_series = (prices[target_col]
                    if target_col in prices.columns
                    else prices.iloc[:, 0])
    targets = make_lead_targets(price_series, [target_horizon], target_method)
    y       = targets[f"target_{target_horizon}d"]

    combined = pd.concat([features, y], axis=1).dropna()
    return combined.drop(columns=[y.name]), combined[y.name]


def temporal_train_test_split(X: pd.DataFrame,
                               y: pd.Series,
                               test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame,
                                                                  pd.Series, pd.Series]:
    """Strict temporal split — no shuffling."""
    n    = len(X)
    idx  = int(n * (1 - test_size))
    return X.iloc[:idx], X.iloc[idx:], y.iloc[:idx], y.iloc[idx:]


def rolling_z_score(series: pd.Series, window: int = 252) -> pd.Series:
    """Rolling z-score normalisation (no look-ahead)."""
    mu  = series.rolling(window, min_periods=window//2).mean()
    sig = series.rolling(window, min_periods=window//2).std()
    return ((series - mu) / sig).rename(f"{series.name}_zscore")
