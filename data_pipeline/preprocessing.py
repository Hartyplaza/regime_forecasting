"""
data_pipeline/preprocessing.py
-------------------------------
Per-asset cleaning, outlier handling, cross-asset alignment,
return computation, and stationarity tests.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

MAX_FILL_DAYS  = 5       # max consecutive NaN days to forward-fill
OUTLIER_ZSCORE = 10.0    # |z| threshold to flag extreme returns


# ── Per-asset preprocessing ───────────────────────────────────────────────────

def preprocess_asset(df: pd.DataFrame,
                      symbol: str,
                      price_col: str = "Adj Close",
                      fill_method: str = "ffill",
                      remove_outliers: bool = True) -> pd.DataFrame:
    """
    Clean a single asset DataFrame:
      1. Forward-fill short gaps (≤ MAX_FILL_DAYS)
      2. Flag long gaps
      3. Winsorize extreme returns
      4. Add log_return and simple_return columns
    """
    df = df.copy()
    null_mask = df[price_col].isnull()

    # Flag and fill short NaN runs
    was_null = null_mask.copy()
    if fill_method == "ffill":
        df[price_col] = df[price_col].ffill(limit=MAX_FILL_DAYS)
    else:
        df[price_col] = df[price_col].interpolate(method="time",
                                                    limit=MAX_FILL_DAYS)
    df["is_filled"] = was_null & df[price_col].notna()

    # Compute returns
    df["simple_return"] = df[price_col].pct_change()
    df["log_return"]    = np.log(df[price_col] / df[price_col].shift(1))

    # Outlier detection / winsorisation
    df["is_outlier"] = False
    if remove_outliers:
        ret = df["log_return"].dropna()
        if len(ret) > 30:
            z = np.abs(stats.zscore(ret))
            outlier_idx = ret.index[z > OUTLIER_ZSCORE]
            if len(outlier_idx):
                logger.warning("%s: %d outlier returns winsorized", symbol, len(outlier_idx))
                df.loc[outlier_idx, "is_outlier"] = True
                mu, sigma = ret.mean(), ret.std()
                df.loc[outlier_idx, "log_return"] = (
                    df.loc[outlier_idx, "log_return"]
                      .clip(mu - 3*sigma, mu + 3*sigma)
                )
                df.loc[outlier_idx, "simple_return"] = (
                    np.exp(df.loc[outlier_idx, "log_return"]) - 1
                )

    return df


# ── Cross-asset alignment ─────────────────────────────────────────────────────

def align_assets(data: Dict[str, pd.DataFrame],
                  price_col: str = "Adj Close",
                  method: str = "intersection",
                  min_overlap: int = 252) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align all assets to a common calendar.

    Parameters
    ----------
    method : 'intersection' (shared trading days) | 'union' (all days, NaN-filled)

    Returns
    -------
    prices  : DataFrame [dates × symbols]
    returns : DataFrame [dates × symbols]  log returns
    """
    price_series = {sym: df[price_col]
                    for sym, df in data.items()
                    if price_col in df.columns}

    if not price_series:
        raise ValueError("No valid price series found.")

    prices = pd.DataFrame(price_series)
    if method == "intersection":
        prices = prices.dropna(how="any")

    if len(prices) < min_overlap:
        logger.warning("Aligned panel only %d rows (min_overlap=%d)",
                       len(prices), min_overlap)

    returns = np.log(prices / prices.shift(1)).dropna(how="all")

    logger.info("Aligned panel: %d rows × %d assets | %s → %s",
                len(prices), len(prices.columns),
                prices.index.min().date(), prices.index.max().date())

    return prices, returns


# ── Stationarity tests ────────────────────────────────────────────────────────

def adf_test(series: pd.Series, alpha: float = 0.05) -> dict:
    """Augmented Dickey-Fuller test. Returns dict with statistic, p_value, is_stationary."""
    from statsmodels.tsa.stattools import adfuller
    result = adfuller(series.dropna(), autolag="AIC")
    return {
        "statistic":     round(result[0], 6),
        "p_value":       round(result[1], 6),
        "is_stationary": result[1] < alpha,
    }


def kpss_test(series: pd.Series, alpha: float = 0.05) -> dict:
    """KPSS test (null = stationary). Large p-value → can't reject stationarity."""
    from statsmodels.tsa.stattools import kpss
    with np.errstate(invalid="ignore"):
        stat, pval, n_lags, _ = kpss(series.dropna(), regression="c", nlags="auto")
    return {
        "statistic":     round(stat, 6),
        "p_value":       round(pval, 6),
        "is_stationary": pval > alpha,
    }


def stationarity_report(returns: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Run ADF + KPSS on every column; return tidy DataFrame."""
    rows = []
    for col in returns.columns:
        s = returns[col].dropna()
        if len(s) < 30:
            continue
        a = adf_test(s, alpha)
        k = kpss_test(s, alpha)
        rows.append({
            "symbol":          col,
            "adf_stat":        a["statistic"],
            "adf_pval":        a["p_value"],
            "adf_stationary":  a["is_stationary"],
            "kpss_stat":       k["statistic"],
            "kpss_pval":       k["p_value"],
            "kpss_stationary": k["is_stationary"],
            "conclusion":      ("Stationary"
                                if a["is_stationary"] and k["is_stationary"]
                                else "Non-stationary"),
        })
    return pd.DataFrame(rows).set_index("symbol")
