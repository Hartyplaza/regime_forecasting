"""
validation/metrics.py
----------------------
Forecasting evaluation metrics:
  Regression   : MSE, RMSE, MAE, MAPE, R²
  Directional  : Directional Accuracy, Hit Rate
  Risk-adjusted: Sharpe of forecast-driven strategy (non-overlapping)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Optional


def regression_metrics(y_true: np.ndarray,
                        y_pred: np.ndarray) -> Dict[str, float]:
    """MSE, RMSE, MAE, MAPE, R²."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    err    = y_true - y_pred

    mse  = np.mean(err**2)
    rmse = np.sqrt(mse)
    mae  = np.mean(np.abs(err))

    # MAPE — skip near-zero actuals
    nz   = np.abs(y_true) > 1e-8
    mape = np.mean(np.abs(err[nz] / y_true[nz])) * 100 if nz.any() else np.nan

    # R²
    ss_res = np.sum(err**2)
    ss_tot = np.sum((y_true - y_true.mean())**2)
    r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "MSE":  round(mse,  8),
        "RMSE": round(rmse, 6),
        "MAE":  round(mae,  6),
        "MAPE": round(mape, 4) if not np.isnan(mape) else np.nan,
        "R2":   round(r2,   4) if not np.isnan(r2)   else np.nan,
    }


def directional_accuracy(y_true: np.ndarray,
                          y_pred: np.ndarray) -> Dict[str, float]:
    """
    Hit rate and directional accuracy.

    Treats sign(pred) == 0 as no prediction — those rows are excluded
    from the DA calculation to avoid penalising models that predict zero
    (e.g. Random Walk) unfairly, and to avoid inflating DA.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Exclude zero predictions (no directional signal)
    active = np.abs(y_pred) > 1e-10
    if active.sum() == 0:
        return {"DA": np.nan, "DA_pval": np.nan, "DA_n": 0}

    correct = np.sign(y_pred[active]) == np.sign(y_true[active])
    da      = correct.mean()
    n       = int(correct.sum())
    total   = int(active.sum())

    from scipy.stats import binomtest
    p_val = binomtest(n, total, p=0.5, alternative="greater").pvalue

    return {
        "DA":      round(da, 4),
        "DA_pval": round(p_val, 4),
        "DA_n":    total,
    }


def strategy_sharpe(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     horizon: int = 1,
                     periods: int = 252) -> float:
    """
    Sharpe ratio of a long/short strategy driven by the forecast sign.

    Uses non-overlapping returns to avoid inflated Sharpe from overlapping
    multi-step forecasts. Every horizon-th observation is taken to ensure
    independence between observations.

    Parameters
    ----------
    y_true  : actual forward returns
    y_pred  : predicted forward returns
    horizon : forecast horizon in days (used for non-overlap subsampling)
    periods : trading days per year for annualisation
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Non-overlapping subsample: take every horizon-th observation
    idx       = np.arange(0, len(y_true), max(1, horizon))
    y_true_no = y_true[idx]
    y_pred_no = y_pred[idx]

    # Position: +1 long, -1 short, 0 flat (when pred == 0)
    positions = np.sign(y_pred_no)

    # Exclude zero-position days
    active = np.abs(positions) > 0
    if active.sum() < 10:
        return np.nan

    pnl = positions[active] * y_true_no[active]

    if pnl.std() < 1e-10:
        return np.nan

    # Annualise: non-overlapping obs per year = periods / horizon
    ann_factor = np.sqrt(periods / max(1, horizon))
    return float(round(pnl.mean() / pnl.std() * ann_factor, 3))


def all_metrics(y_true: np.ndarray,
                 y_pred: np.ndarray,
                 horizon: int = 1,
                 periods: int = 252) -> Dict[str, float]:
    """
    Return all metrics in one dict.

    Parameters
    ----------
    horizon : forecast horizon — used for non-overlapping Sharpe calculation
    """
    out = {}
    out.update(regression_metrics(y_true, y_pred))
    out.update(directional_accuracy(y_true, y_pred))
    out["Sharpe"] = strategy_sharpe(y_true, y_pred, horizon=horizon,
                                     periods=periods)
    return out


def metrics_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert {model_name: metrics_dict} to a comparison DataFrame."""
    return pd.DataFrame(results).T
