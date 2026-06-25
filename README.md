# Regime-Aware Time Series Forecasting System for Financial Markets

Research paper codebase targeting **ICAIF / KDD**.

## Project Structure

```
regime_forecasting/
├── configs/              ← config.yaml (all hyperparameters)
├── data/
│   ├── raw/              ← place your 8 CSVs here
│   ├── processed/        ← auto-generated
│   └── cache/            ← pipeline pickle cache
├── data_pipeline/        ← ingestion, preprocessing, pipeline
├── feature_engineering/  ← returns, volatility, lag features
├── modeling/             ← ARIMA, GARCH, LSTM, ensemble, baselines
├── validation/           ← walk-forward, metrics, Diebold-Mariano
├── regime_detection/     ← HMM, Markov switching, vol clustering
├── monitoring/           ← drift, performance decay, retraining
├── notebooks/01_eda/     ← 00_verify_setup, 01_data_exploration
├── results/              ← figures, tables, models (auto-generated)
├── tests/                ← unit tests
└── report/               ← paper drafts
```

## Assets
SPY, QQQ, IWM, TLT, GLD, ^VIX, BTC-USD, EEM (2005–2025; BTC from 2015)

## Quick Start
```bash
pip install -r requirements.txt
# Place CSVs in data/raw/
jupyter notebook notebooks/01_eda/00_verify_setup.ipynb
```

## Paper Phases
1. Problem Framing → 2. Data Pipeline → 3. Baselines →
4. ARIMA / GARCH / LSTM / Ensemble → 5. Walk-Forward Validation →
6. Regime Detection → 7. Model Comparison → 8. Drift Analysis → 9. Deployment Simulation
