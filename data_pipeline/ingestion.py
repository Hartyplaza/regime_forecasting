"""
data_pipeline/ingestion.py
--------------------------
Raw CSV loading, schema validation, and file integrity checks.
Handles yfinance-format CSVs already downloaded to data/raw/.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Symbol → filename mapping ─────────────────────────────────────────────────
SYMBOL_FILE_MAP: Dict[str, str] = {
    "SPY":     "SPY.csv",
    "QQQ":     "QQQ.csv",
    "IWM":     "IWM.csv",
    "TLT":     "TLT.csv",
    "GLD":     "GLD.csv",
    "^VIX":    "VIX.csv",        # changed from ^VIX.csv
    "BTC-USD": "BTC_USD.csv",    # changed from BTC-USD.csv
    "EEM":     "EEM.csv",
}

REQUIRED_COLS = {"Open", "High", "Low", "Close", "Volume"}
MAX_FILL_DAYS = 5


# ── Validation ────────────────────────────────────────────────────────────────

def validate_raw_files(raw_dir: str | Path,
                        symbols: Optional[List[str]] = None) -> Dict[str, dict]:
    """
    Check presence and basic integrity of raw CSV files.
    Returns a report dict keyed by symbol.
    """
    raw_dir = Path(raw_dir)
    symbols = symbols or list(SYMBOL_FILE_MAP.keys())
    report: Dict[str, dict] = {}

    for sym in symbols:
        fname = SYMBOL_FILE_MAP.get(sym, f"{sym}.csv")
        fpath = raw_dir / fname
        entry: dict = {
            "path":        str(fpath),
            "exists":      fpath.exists(),
            "rows":        None,
            "date_range":  None,
            "missing_cols": [],
            "pct_missing": None,
            "issues":      [],
        }

        if not fpath.exists():
            entry["issues"].append(f"File not found: {fpath}")
            report[sym] = entry
            continue

        try:
            df = _read_csv(fpath)
            entry["rows"] = len(df)
            entry["date_range"] = (str(df.index.min().date()),
                                   str(df.index.max().date()))
            missing_cols = REQUIRED_COLS - set(df.columns)
            entry["missing_cols"] = sorted(missing_cols)
            if missing_cols:
                entry["issues"].append(f"Missing columns: {missing_cols}")
            pct = df.isnull().mean().mean() * 100
            entry["pct_missing"] = round(pct, 3)
            if pct > 5:
                entry["issues"].append(f"High missingness: {pct:.1f}%")
            if not df.index.is_monotonic_increasing:
                entry["issues"].append("Index not monotonic")
            n_dup = df.index.duplicated().sum()
            if n_dup:
                entry["issues"].append(f"{n_dup} duplicate dates")
        except Exception as exc:
            entry["issues"].append(f"Parse error: {exc}")

        report[sym] = entry

    return report


def validation_summary(report: Dict[str, dict]) -> pd.DataFrame:
    """Convert validate_raw_files report to a tidy DataFrame."""
    rows = []
    for sym, info in report.items():
        rows.append({
            "symbol":      sym,
            "exists":      info["exists"],
            "rows":        info["rows"],
            "start":       info["date_range"][0] if info["date_range"] else None,
            "end":         info["date_range"][1] if info["date_range"] else None,
            "pct_missing": info["pct_missing"],
            "n_issues":    len(info["issues"]),
            "issues":      "; ".join(info["issues"]) if info["issues"] else "OK",
        })
    return pd.DataFrame(rows).set_index("symbol")


# ── Loading ───────────────────────────────────────────────────────────────────

def load_raw_data(raw_dir: str | Path,
                   symbols: Optional[List[str]] = None,
                   price_col: str = "Adj Close",
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """
    Load raw CSVs into a dict of DataFrames keyed by symbol.
    """
    raw_dir = Path(raw_dir)
    symbols = symbols or list(SYMBOL_FILE_MAP.keys())
    data: Dict[str, pd.DataFrame] = {}

    for sym in symbols:
        fname = SYMBOL_FILE_MAP.get(sym, f"{sym}.csv")
        fpath = raw_dir / fname

        if not fpath.exists():
            logger.warning("File not found for %s: %s", sym, fpath)
            continue

        try:
            df = _read_csv(fpath)
            df = _enforce_schema(df, sym, price_col)
            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]
            data[sym] = df
            logger.info("Loaded %-10s | %d rows | %s → %s",
                        sym, len(df),
                        df.index.min().date(), df.index.max().date())
        except Exception as exc:
            logger.error("Failed to load %s: %s", sym, exc)

    return data


def load_price_panel(raw_dir: str | Path,
                      symbols: Optional[List[str]] = None,
                      price_col: str = "Adj Close",
                      start_date: Optional[str] = None,
                      end_date: Optional[str] = None) -> pd.DataFrame:
    """Return a wide DataFrame [dates × symbols] of prices."""
    data = load_raw_data(raw_dir, symbols, price_col, start_date, end_date)
    panel = pd.DataFrame({sym: df[price_col] for sym, df in data.items()})
    panel.index.name = "Date"
    return panel


# ── Internal helpers ──────────────────────────────────────────────────────────

def _read_csv(fpath: Path) -> pd.DataFrame:
    df = pd.read_csv(fpath, index_col=0, parse_dates=True)
    # Drop any header rows where the index isn't a valid date
    df = df[pd.to_datetime(df.index, errors="coerce").notna()]
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    df.sort_index(inplace=True)
    # Flatten MultiIndex columns from yfinance ≥0.2
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(c) for c in col).strip()
                      for col in df.columns]
    df.columns = df.columns.str.strip()
    return df


def _enforce_schema(df: pd.DataFrame, sym: str, price_col: str) -> pd.DataFrame:
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # VIX has no meaningful volume
    if "Volume" not in df.columns:
        df["Volume"] = 0
    # Fall back Close → Adj Close if needed
    if price_col not in df.columns and "Close" in df.columns:
        logger.warning("%s: '%s' not found, using 'Close'", sym, price_col)
        df[price_col] = df["Close"]
    # Remove zero / negative prices
    if price_col in df.columns:
        bad = df[price_col] <= 0
        if bad.any():
            logger.warning("%s: removing %d non-positive price rows", sym, bad.sum())
            df = df[~bad]
    df.attrs["symbol"] = sym
    return df
