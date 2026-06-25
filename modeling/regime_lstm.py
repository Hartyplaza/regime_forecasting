"""
modeling/regime_lstm.py
------------------------
Regime-Gated LSTM: uses HMM regime probabilities as a gating mechanism
rather than raw input features. The regime vector modulates the LSTM
hidden state via a learned gating layer.

Architecture:
  1. LSTM processes the return/vol feature sequence
  2. Regime MLP: maps regime probs -> gate vector (same size as hidden)
  3. Hadamard product: hidden * sigmoid(gate) -> regime-modulated hidden
  4. Linear head -> forecast

This is a proper Feature-wise Linear Modulation (FiLM) style conditioning.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class RegimeGatedLSTM(nn.Module):
    """
    LSTM with regime gating via FiLM-style conditioning.

    Parameters
    ----------
    n_features    : number of time-series input features (no regime probs)
    n_regimes     : number of regime states (3)
    hidden_size   : LSTM hidden units
    num_layers    : stacked LSTM layers
    dropout       : dropout rate
    gate_hidden   : hidden size of the regime MLP
    """

    def __init__(self,
                 n_features:  int,
                 n_regimes:   int = 3,
                 hidden_size: int = 64,
                 num_layers:  int = 2,
                 dropout:     float = 0.2,
                 gate_hidden: int = 32):
        super().__init__()

        # Sequence encoder
        self.lstm = nn.LSTM(
            input_size  = n_features,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout if num_layers > 1 else 0.0,
            batch_first = True,
        )
        self.dropout = nn.Dropout(dropout)

        # Regime gating network (FiLM: scale + shift)
        self.regime_gate = nn.Sequential(
            nn.Linear(n_regimes, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, hidden_size * 2),  # scale + shift
        )

        # Output head
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self,
                x_seq: torch.Tensor,
                regime_probs: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x_seq        : (batch, seq_len, n_features) time-series features
        regime_probs : (batch, n_regimes) current regime probability vector

        Returns
        -------
        (batch,) return forecast
        """
        # Encode sequence
        lstm_out, _ = self.lstm(x_seq)
        h = self.dropout(lstm_out[:, -1, :])   # last time step: (batch, hidden)

        # Regime gate: scale and shift the hidden state
        gate_out = self.regime_gate(regime_probs)  # (batch, hidden*2)
        scale = torch.sigmoid(gate_out[:, :h.size(1)])
        shift = gate_out[:, h.size(1):]

        # FiLM modulation: element-wise scale + shift
        h_gated = h * scale + shift

        return self.fc(h_gated).squeeze(-1)


class RegimeGatedForecaster:
    """
    Training and evaluation wrapper for RegimeGatedLSTM.

    Keeps time-series features and regime probabilities as separate inputs,
    feeding them through the gating mechanism rather than concatenating.
    """

    def __init__(self,
                 hidden_size: int   = 64,
                 num_layers:  int   = 2,
                 dropout:     float = 0.2,
                 gate_hidden: int   = 32,
                 seq_len:     int   = 60,
                 epochs:      int   = 100,
                 batch_size:  int   = 32,
                 lr:          float = 1e-3,
                 patience:    int   = 15,
                 seed:        int   = 42):
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.dropout     = dropout
        self.gate_hidden = gate_hidden
        self.seq_len     = seq_len
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.lr          = lr
        self.patience    = patience
        self.seed        = seed

        self._model: Optional[RegimeGatedLSTM] = None
        self._scaler_x: Optional[StandardScaler] = None
        self._scaler_r: Optional[StandardScaler] = None
        self.train_losses: List[float] = []
        self.val_losses:   List[float] = []

    def _make_sequences(self,
                         X: np.ndarray,
                         R: np.ndarray,
                         y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build sequences for (features, regime, target).

        X : (T, n_features)
        R : (T, n_regimes)  regime probabilities
        y : (T,)            targets

        Returns arrays of shape:
          Xs : (N, seq_len, n_features)
          Rs : (N, n_regimes)   regime at the LAST time step of each window
          ys : (N,)
        """
        Xs, Rs, ys = [], [], []
        for i in range(len(X) - self.seq_len):
            Xs.append(X[i:i + self.seq_len])
            Rs.append(R[i + self.seq_len])    # current regime at prediction time
            ys.append(y[i + self.seq_len])
        return (np.array(Xs, dtype=np.float32),
                np.array(Rs, dtype=np.float32),
                np.array(ys, dtype=np.float32))

    def fit(self,
             X_train: np.ndarray,
             R_train: np.ndarray,
             y_train: np.ndarray,
             X_val:   np.ndarray,
             R_val:   np.ndarray,
             y_val:   np.ndarray) -> "RegimeGatedForecaster":
        """
        Train the regime-gated LSTM.

        Parameters
        ----------
        X_train / X_val : (T, n_features)  time-series features
        R_train / R_val : (T, n_regimes)   regime probability vectors
        y_train / y_val : (T,)             targets
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Scale features (fit on train only)
        self._scaler_x = StandardScaler()
        self._scaler_r = StandardScaler()

        X_tr_sc = self._scaler_x.fit_transform(X_train)
        X_va_sc = self._scaler_x.transform(X_val)
        R_tr_sc = self._scaler_r.fit_transform(R_train)
        R_va_sc = self._scaler_r.transform(R_val)

        # Build sequences
        Xs_tr, Rs_tr, ys_tr = self._make_sequences(X_tr_sc, R_tr_sc, y_train)
        Xs_va, Rs_va, ys_va = self._make_sequences(X_va_sc, R_va_sc, y_val)

        n_features = X_train.shape[1]
        n_regimes  = R_train.shape[1]

        self._model = RegimeGatedLSTM(
            n_features  = n_features,
            n_regimes   = n_regimes,
            hidden_size = self.hidden_size,
            num_layers  = self.num_layers,
            dropout     = self.dropout,
            gate_hidden = self.gate_hidden,
        )

        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5, verbose=False)

        train_loader = DataLoader(
            TensorDataset(torch.tensor(Xs_tr),
                          torch.tensor(Rs_tr),
                          torch.tensor(ys_tr)),
            batch_size=self.batch_size, shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(torch.tensor(Xs_va),
                          torch.tensor(Rs_va),
                          torch.tensor(ys_va)),
            batch_size=self.batch_size,
        )

        best_val, best_state, patience_ctr = float('inf'), None, 0
        self.train_losses, self.val_losses = [], []

        for epoch in range(self.epochs):
            # Train
            self._model.train()
            ep_loss = 0.0
            for Xb, Rb, yb in train_loader:
                optimizer.zero_grad()
                pred = self._model(Xb, Rb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item()
            avg_tr = ep_loss / len(train_loader)
            self.train_losses.append(avg_tr)

            # Validate
            self._model.eval()
            with torch.no_grad():
                vl = sum(criterion(self._model(Xb, Rb), yb).item()
                         for Xb, Rb, yb in val_loader) / len(val_loader)
            self.val_losses.append(vl)
            scheduler.step(vl)

            if vl < best_val - 1e-6:
                best_val     = vl
                best_state   = {k: v.clone()
                                for k, v in self._model.state_dict().items()}
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= self.patience:
                    logger.info("Early stopping at epoch %d", epoch + 1)
                    break

            if (epoch + 1) % 10 == 0:
                logger.info("Epoch %3d | train=%.6f | val=%.6f",
                            epoch + 1, avg_tr, vl)

        self._model.load_state_dict(best_state)
        logger.info("Best val loss: %.6f", best_val)
        return self

    def predict(self,
                X_test: np.ndarray,
                R_test: np.ndarray,
                y_dummy: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Predict on test set.

        Parameters
        ----------
        X_test  : (T, n_features)
        R_test  : (T, n_regimes)
        y_dummy : optional dummy target array for sequence building

        Returns
        -------
        (N,) predictions
        """
        if self._model is None:
            raise RuntimeError("Call fit() first.")

        X_sc = self._scaler_x.transform(X_test)
        R_sc = self._scaler_r.transform(R_test)

        if y_dummy is None:
            y_dummy = np.zeros(len(X_test))

        Xs, Rs, _ = self._make_sequences(X_sc, R_sc, y_dummy)

        self._model.eval()
        with torch.no_grad():
            preds = self._model(
                torch.tensor(Xs), torch.tensor(Rs)
            ).numpy()
        return preds

    def best_val_loss(self) -> float:
        return min(self.val_losses) if self.val_losses else float('inf')
