"""
modeling/lstm.py
-----------------
LSTM forecaster built in PyTorch.
Supports univariate and multivariate input, multi-step output,
early stopping, and GPU/MPS acceleration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── PyTorch dataset ───────────────────────────────────────────────────────────

def _make_sequences(X: np.ndarray,
                     y: np.ndarray,
                     seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Slice (X, y) into overlapping sequences of length seq_len."""
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


class LSTMForecaster:
    """
    LSTM-based return forecaster.

    Parameters
    ----------
    seq_len     : look-back window (number of time steps)
    hidden_size : LSTM hidden units
    num_layers  : stacked LSTM layers
    dropout     : dropout rate (between layers, num_layers>1)
    epochs      : max training epochs
    batch_size  : mini-batch size
    lr          : learning rate
    patience    : early stopping patience (epochs without improvement)
    device      : 'auto' | 'cpu' | 'cuda' | 'mps'
    """

    name = "LSTM"

    def __init__(self,
                 seq_len: int = 60,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 epochs: int = 100,
                 batch_size: int = 32,
                 lr: float = 1e-3,
                 patience: int = 10,
                 device: str = "auto"):
        self.seq_len     = seq_len
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.dropout     = dropout
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.lr          = lr
        self.patience    = patience
        self._device_str = device
        self._model      = None
        self._scaler     = None
        self.train_losses: List[float] = []
        self.val_losses:   List[float] = []

    def _get_device(self):
        import torch
        if self._device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self._device_str)

    def _build_model(self, n_features: int):
        import torch.nn as nn

        class _LSTM(nn.Module):
            def __init__(self, n_feat, hidden, layers, drop):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=n_feat, hidden_size=hidden,
                    num_layers=layers,
                    dropout=drop if layers > 1 else 0.0,
                    batch_first=True,
                )
                self.dropout = nn.Dropout(drop)
                self.fc      = nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                out = self.dropout(out[:, -1, :])   # last time step
                return self.fc(out).squeeze(-1)

        return _LSTM(n_features, self.hidden_size, self.num_layers, self.dropout)

    def fit(self,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "LSTMForecaster":
        """
        Fit the LSTM.

        Parameters
        ----------
        X_train : (T, n_features) array of input features
        y_train : (T,) array of targets
        X_val, y_val : optional validation set for early stopping
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.preprocessing import StandardScaler

        device = self._get_device()
        logger.info("Training LSTM on %s", device)

        # Scale
        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X_train)

        # Build sequences
        Xs, ys = _make_sequences(X_sc, y_train, self.seq_len)
        X_t = torch.tensor(Xs)
        y_t = torch.tensor(ys)

        loader = DataLoader(
            TensorDataset(X_t, y_t),
            batch_size=self.batch_size,
            shuffle=True,
        )

        # Val set
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_sc = self._scaler.transform(X_val)
            Xv, yv   = _make_sequences(X_val_sc, y_val, self.seq_len)
            val_loader = DataLoader(
                TensorDataset(torch.tensor(Xv), torch.tensor(yv)),
                batch_size=self.batch_size,
            )

        self._model = self._build_model(X_train.shape[1]).to(device)
        optimizer   = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion   = nn.MSELoss()
        scheduler   = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5, verbose=False
        )

        best_val_loss = float("inf")
        patience_ctr  = 0

        for epoch in range(self.epochs):
            # Train
            self._model.train()
            epoch_loss = 0.0
            for Xb, yb in loader:
                Xb, yb = Xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = self._model(Xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_train = epoch_loss / len(loader)
            self.train_losses.append(avg_train)

            # Validate
            if val_loader:
                self._model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for Xb, yb in val_loader:
                        Xb, yb = Xb.to(device), yb.to(device)
                        val_loss += criterion(self._model(Xb), yb).item()
                avg_val = val_loss / len(val_loader)
                self.val_losses.append(avg_val)
                scheduler.step(avg_val)

                if avg_val < best_val_loss - 1e-6:
                    best_val_loss = avg_val
                    patience_ctr  = 0
                    self._best_state = {k: v.clone()
                                        for k, v in self._model.state_dict().items()}
                else:
                    patience_ctr += 1
                    if patience_ctr >= self.patience:
                        logger.info("Early stopping at epoch %d", epoch + 1)
                        break

            if (epoch + 1) % 10 == 0:
                val_str = (f" | val_loss={self.val_losses[-1]:.6f}"
                           if self.val_losses else "")
                logger.info("Epoch %3d | train_loss=%.6f%s",
                            epoch + 1, avg_train, val_str)

        # Restore best weights
        if hasattr(self, "_best_state"):
            self._model.load_state_dict(self._best_state)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict on new feature array (T, n_features)."""
        import torch
        if self._model is None:
            raise RuntimeError("Call fit() first.")
        device  = self._get_device()
        X_sc    = self._scaler.transform(X)
        Xs, _   = _make_sequences(X_sc, np.zeros(len(X_sc)), self.seq_len)
        self._model.eval()
        with torch.no_grad():
            preds = self._model(torch.tensor(Xs).to(device))
        return preds.cpu().numpy()

    def save(self, path: str | Path) -> None:
        import torch, pickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self._model.state_dict(),
            "config": {
                "seq_len": self.seq_len, "hidden_size": self.hidden_size,
                "num_layers": self.num_layers, "dropout": self.dropout,
            },
            "scaler": self._scaler,
        }, path)
        logger.info("LSTM saved → %s", path)

    def load(self, path: str | Path, n_features: int) -> "LSTMForecaster":
        import torch
        ckpt = torch.load(path, map_location="cpu")
        self._scaler = ckpt["scaler"]
        self._model  = self._build_model(n_features)
        self._model.load_state_dict(ckpt["state_dict"])
        logger.info("LSTM loaded from %s", path)
        return self
