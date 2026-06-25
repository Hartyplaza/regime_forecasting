"""
data_pipeline/pipeline.py
--------------------------
DataPipeline — single entry-point for all notebooks.
Orchestrates: load → clean → align → cache.
"""

from __future__ import annotations

import os
import hashlib
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from .ingestion import load_raw_data, validate_raw_files, validation_summary
from .preprocessing import (align_assets, preprocess_asset, stationarity_report)

logger = logging.getLogger(__name__)


class DataPipeline:
    """
    End-to-end data pipeline for regime forecasting.

    Usage
    -----
    >>> pipe = DataPipeline("configs/config.yaml")
    >>> pipe.load()
    >>> prices, returns = pipe.prices, pipe.returns
    >>> pipe.summary()
    """

    def __init__(self, config_path: str | Path = "configs/config.yaml"):
        self.config_path = Path(config_path)
        self.config      = self._load_config()
        self._setup_dirs()
        self._setup_logging()

        self.raw_data:   Dict[str, pd.DataFrame] = {}
        self.clean_data: Dict[str, pd.DataFrame] = {}
        self.prices:     Optional[pd.DataFrame]  = None
        self.returns:    Optional[pd.DataFrame]  = None
        self._loaded = False

    # ── Public API ─────────────────────────────────────────────────────────────

    def validate(self) -> pd.DataFrame:
        """Validate raw CSV files. Returns tidy summary DataFrame."""
        cfg  = self.config["data"]
        syms = [a["symbol"] for a in cfg["assets"]]
        return validation_summary(validate_raw_files(cfg["raw_dir"], syms))

    def load(self,
             use_cache:    bool = True,
             align_method: str  = "union") -> "DataPipeline":
        """
        Run the full pipeline (or restore from cache).

        Parameters
        ----------
        use_cache    : restore from pickle if available
        align_method : 'intersection' | 'union'
        """
        cache_path = self._cache_path()

        if use_cache and cache_path.exists():
            logger.info("Restoring from cache: %s", cache_path)
            self._from_cache(cache_path)
            return self

        logger.info("Running full data pipeline …")
        cfg = self.config["data"]

        # 1. Raw load
        self.raw_data = load_raw_data(
            raw_dir   = os.path.join(os.path.dirname(str(self.config_path)), '..', cfg["raw_dir"]),
            symbols   = [a["symbol"] for a in cfg["assets"]],
            price_col = cfg["price_col"],
            end_date  = cfg.get("end_date"),
        )

        # 2. Per-asset clean
        for sym, df in self.raw_data.items():
            self.clean_data[sym] = preprocess_asset(df, sym, cfg["price_col"])

        # 3. Cross-asset align
        self.prices, self.returns = align_assets(
            self.clean_data,
            price_col   = cfg["price_col"],
            method      = align_method,
            min_overlap = cfg.get("min_obs", 252),
        )

        self._loaded = True
        self._to_cache(cache_path)
        return self

    def summary(self) -> pd.DataFrame:
        """Concise statistics for each loaded asset."""
        self._need_loaded()
        rows = []
        for sym in self.prices.columns:
            p = self.prices[sym].dropna()
            r = self.returns[sym].dropna()
            ann_ret = r.mean() * 252
            ann_vol = r.std()  * np.sqrt(252)
            rows.append({
                "symbol":    sym,
                "start":     p.index.min().date(),
                "end":       p.index.max().date(),
                "n_obs":     len(p),
                "price_min": round(p.min(), 2),
                "price_max": round(p.max(), 2),
                "ann_ret":   round(ann_ret, 4),
                "ann_vol":   round(ann_vol, 4),
                "sharpe":    round(ann_ret / ann_vol, 3) if ann_vol > 0 else np.nan,
            })
        return pd.DataFrame(rows).set_index("symbol")

    def stationarity(self) -> pd.DataFrame:
        """ADF + KPSS stationarity tests on aligned log returns."""
        self._need_loaded()
        return stationarity_report(self.returns)

    def get_asset(self, symbol: str) -> pd.DataFrame:
        self._need_loaded()
        if symbol not in self.clean_data:
            raise KeyError(f"'{symbol}' not loaded. Available: {list(self.clean_data)}")
        return self.clean_data[symbol]

    def get_returns(self, symbols: Optional[List[str]] = None) -> pd.DataFrame:
        self._need_loaded()
        if symbols is None:
            return self.returns
        return self.returns[symbols]

    def clear_cache(self) -> None:
        cp = self._cache_path()
        if cp.exists():
            cp.unlink()
            logger.info("Cache cleared: %s", cp)

    # ── Private ────────────────────────────────────────────────────────────────

    def _load_config(self) -> dict:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")
        with open(self.config_path) as f:
            return yaml.safe_load(f)

    def _setup_dirs(self) -> None:
        for key in ("processed_dir", "cache_dir"):
            d = self.config["data"].get(key)
            if d:
                Path(d).mkdir(parents=True, exist_ok=True)
        res = self.config.get("results", {})
        for key in ("figures_dir", "tables_dir", "models_dir"):
            d = res.get(key)
            if d:
                Path(d).mkdir(parents=True, exist_ok=True)

    def _setup_logging(self) -> None:
        lc = self.config.get("logging", {})
        logging.basicConfig(
            level  = getattr(logging, lc.get("level", "INFO")),
            format = lc.get("format", "%(asctime)s | %(name)s | %(levelname)s | %(message)s"),
        )

    def _cache_path(self) -> Path:
        cache_dir = Path(self.config["data"].get("cache_dir", "data/cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        cfg_hash = hashlib.md5(self.config_path.read_bytes()).hexdigest()[:8]
        return cache_dir / f"pipeline_{cfg_hash}.pkl"

    def _to_cache(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "raw_data":   self.raw_data,
                "clean_data": self.clean_data,
                "prices":     self.prices,
                "returns":    self.returns,
            }, f, protocol=5)
        logger.info("Cached → %s", path)

    def _from_cache(self, path: Path) -> None:
        with open(path, "rb") as f:
            p = pickle.load(f)
        self.raw_data   = p["raw_data"]
        self.clean_data = p["clean_data"]
        self.prices     = p["prices"]
        self.returns    = p["returns"]
        self._loaded    = True

    def _need_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("Pipeline not loaded — call .load() first.")
