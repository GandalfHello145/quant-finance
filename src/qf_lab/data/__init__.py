"""Market-data generators, loaders and validation."""

from qf_lab.data.loaders import load_csv_prices, load_yfinance_prices
from qf_lab.data.synthetic import (
    SyntheticMarket,
    SyntheticMarketConfig,
    generate_regime_switching_market,
    generate_synthetic_prices,
)
from qf_lab.data.validation import (
    DuplicatePolicy,
    MissingPolicy,
    PriceDataError,
    clean_price_frame,
    validate_price_frame,
)

__all__ = [
    "DuplicatePolicy",
    "MissingPolicy",
    "PriceDataError",
    "SyntheticMarket",
    "SyntheticMarketConfig",
    "clean_price_frame",
    "generate_regime_switching_market",
    "generate_synthetic_prices",
    "load_csv_prices",
    "load_yfinance_prices",
    "validate_price_frame",
]
