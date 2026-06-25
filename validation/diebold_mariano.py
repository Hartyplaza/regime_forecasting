"""
validation/diebold_mariano.py
------------------------------
Diebold-Mariano (1995) test for equal predictive accuracy.
Tests H₀: E[d_t] = 0, where d_t = L(e1_t) - L(e2_t).
Harvey, Leybourne & Newbold (1997) small-sample correction included.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from typing import Literal, Tuple


def dm_test(y_true: np.ndarray,
             y_pred1: np.ndarray,
             y_pred2: np.ndarray,
             h: int = 1,
             loss: Literal["MSE", "MAE"] = "MSE",
             alternative: Literal["two-sided", "less", "greater"] = "two-sided",
             harvey_correction: bool = True) -> dict:
    """
    Diebold-Mariano test for equal predictive accuracy.

    Tests whether model 1 and model 2 have equal accuracy.
    Negative DM statistic → model 1 is MORE accurate.
    Positive DM statistic → model 2 is MORE accurate.

    Parameters
    ----------
    y_true    : actual values
    y_pred1   : predictions from model 1
    y_pred2   : predictions from model 2
    h         : forecast horizon
    loss      : 'MSE' | 'MAE'
    alternative: tail for t-test
    harvey_correction: apply Harvey, Leybourne & Newbold (1997) correction

    Returns
    -------
    dict with: statistic, p_value, loss_diff_mean, h0_rejected
    """
    y_true  = np.array(y_true)
    y_pred1 = np.array(y_pred1)
    y_pred2 = np.array(y_pred2)

    e1 = y_true - y_pred1
    e2 = y_true - y_pred2

    if loss == "MSE":
        d = e1**2 - e2**2
    elif loss == "MAE":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"loss must be 'MSE' or 'MAE', got '{loss}'")

    n    = len(d)
    d_bar = d.mean()

    # Newey-West HAC variance with h-1 lags
    n_lags = h - 1
    gamma0 = np.var(d, ddof=0)
    gamma  = sum(
        (1 - j / (n_lags + 1)) * np.cov(d[j:], d[:-j])[0, 1]
        for j in range(1, n_lags + 1)
    ) if n_lags > 0 else 0.0
    V_d = (gamma0 + 2 * gamma) / n

    if V_d <= 0:
        return {"statistic": np.nan, "p_value": np.nan,
                "loss_diff_mean": d_bar, "h0_rejected": False}

    dm_stat = d_bar / np.sqrt(V_d)

    # Harvey-Leybourne-Newbold correction
    if harvey_correction:
        hln_factor = np.sqrt(
            (n + 1 - 2*h + h*(h-1)/n) / n
        )
        dm_stat = dm_stat * hln_factor
        df      = n - 1
        if alternative == "two-sided":
            p_val = 2 * stats.t.sf(np.abs(dm_stat), df)
        elif alternative == "less":
            p_val = stats.t.cdf(dm_stat, df)
        else:
            p_val = stats.t.sf(dm_stat, df)
    else:
        if alternative == "two-sided":
            p_val = 2 * stats.norm.sf(np.abs(dm_stat))
        elif alternative == "less":
            p_val = stats.norm.cdf(dm_stat)
        else:
            p_val = stats.norm.sf(dm_stat)

    return {
        "statistic":      round(dm_stat, 4),
        "p_value":        round(p_val, 4),
        "loss_diff_mean": round(d_bar, 8),
        "h0_rejected":    p_val < 0.05,
        "better_model":   "Model 1" if dm_stat < 0 else "Model 2",
    }


def dm_matrix(y_true: np.ndarray,
               predictions: dict,
               h: int = 1,
               loss: str = "MSE") -> pd.DataFrame:
    """
    Pairwise DM test matrix for N models.

    Returns DataFrame of p-values [model_i vs model_j].
    """
    models = list(predictions.keys())
    n      = len(models)
    mat    = pd.DataFrame(np.nan, index=models, columns=models)

    for i in range(n):
        for j in range(n):
            if i != j:
                res = dm_test(y_true,
                              predictions[models[i]],
                              predictions[models[j]],
                              h=h, loss=loss)
                mat.iloc[i, j] = res["p_value"]

    return mat
