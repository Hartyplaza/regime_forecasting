"""Feature engineering package."""
from .returns    import compute_returns, rolling_returns, build_return_features
from .volatility import realized_volatility, multi_window_rv, build_volatility_features
from .lag_features import make_lag_features, make_lead_targets, build_feature_matrix

__all__ = [
    "compute_returns", "rolling_returns", "build_return_features",
    "realized_volatility", "multi_window_rv", "build_volatility_features",
    "make_lag_features", "make_lead_targets", "build_feature_matrix",
]
