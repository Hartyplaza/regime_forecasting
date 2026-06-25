"""
monitoring/retraining_trigger.py
---------------------------------
Monitors live model performance and fires a retraining signal
when performance degrades beyond a threshold or drift is detected.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RetrainingEvent:
    date: pd.Timestamp
    reason: str
    metric_value: float
    threshold: float


class RetrainingTrigger:
    """
    Rule-based retraining trigger.

    Fires when any of the following conditions are met:
      1. Rolling RMSE exceeds baseline_rmse * (1 + decay_threshold)
      2. PSI > psi_threshold (feature drift)
      3. Directional accuracy drops below da_min_threshold
      4. Minimum interval since last retrain has elapsed

    Parameters
    ----------
    baseline_rmse        : RMSE on training/validation set
    decay_threshold      : fractional degradation allowed (default 15%)
    psi_threshold        : PSI drift threshold (default 0.20)
    da_min_threshold     : minimum acceptable directional accuracy
    min_interval         : minimum trading days between retrains
    monitoring_window    : rolling window for performance monitoring
    """

    def __init__(self,
                 baseline_rmse:      float = 0.01,
                 decay_threshold:    float = 0.15,
                 psi_threshold:      float = 0.20,
                 da_min_threshold:   float = 0.50,
                 min_interval:       int   = 21,
                 monitoring_window:  int   = 63):
        self.baseline_rmse     = baseline_rmse
        self.decay_threshold   = decay_threshold
        self.psi_threshold     = psi_threshold
        self.da_min_threshold  = da_min_threshold
        self.min_interval      = min_interval
        self.monitoring_window = monitoring_window

        self.events: List[RetrainingEvent] = []
        self._last_retrain_idx: int = -min_interval

    def check(self,
               idx: int,
               y_true: np.ndarray,
               y_pred: np.ndarray,
               psi: Optional[float] = None) -> Optional[RetrainingEvent]:
        """
        Check whether retraining is warranted at current step.

        Parameters
        ----------
        idx    : current time index (integer)
        y_true : recent actual values (monitoring_window length)
        y_pred : recent predictions
        psi    : current PSI score (optional)

        Returns
        -------
        RetrainingEvent if triggered, else None
        """
        # Enforce minimum interval
        if idx - self._last_retrain_idx < self.min_interval:
            return None

        reason = None

        # 1. RMSE degradation
        rmse = float(np.sqrt(np.mean((y_true - y_pred)**2)))
        rmse_limit = self.baseline_rmse * (1 + self.decay_threshold)
        if rmse > rmse_limit:
            reason = f"RMSE degradation: {rmse:.6f} > {rmse_limit:.6f}"

        # 2. PSI drift
        if psi is not None and psi > self.psi_threshold:
            reason = (reason or "") + f" | PSI drift: {psi:.4f} > {self.psi_threshold}"

        # 3. DA drop
        da = float((np.sign(y_true) == np.sign(y_pred)).mean())
        if da < self.da_min_threshold:
            reason = (reason or "") + f" | DA drop: {da:.3f} < {self.da_min_threshold}"

        if reason:
            event = RetrainingEvent(
                date          = pd.Timestamp.now(),
                reason        = reason.strip(" |"),
                metric_value  = rmse,
                threshold     = rmse_limit,
            )
            self.events.append(event)
            self._last_retrain_idx = idx
            logger.warning("🔁 RETRAIN TRIGGER at step %d: %s", idx, reason)
            return event

        return None

    def event_log(self) -> pd.DataFrame:
        """Return all retraining events as a DataFrame."""
        if not self.events:
            return pd.DataFrame(columns=["date", "reason", "metric_value", "threshold"])
        return pd.DataFrame([
            {"date": e.date, "reason": e.reason,
             "metric_value": e.metric_value, "threshold": e.threshold}
            for e in self.events
        ])
