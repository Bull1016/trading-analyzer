"""Tests d'intégration avec Yahoo Finance : exclus par défaut, lancer avec `pytest -m network`."""

import pytest

from trading_analyzer.config import ASSETS, MULTI_TIMEFRAMES
from trading_analyzer.data import fetch_ohlcv

SYMBOLS = [symbol for assets in ASSETS.values() for symbol in assets.values()]


@pytest.mark.network
@pytest.mark.parametrize("symbol", SYMBOLS)
def test_every_asset_returns_daily_history(symbol: str) -> None:
    market = fetch_ohlcv(symbol, "1d")
    assert not market.bars.empty
    assert list(market.bars.columns) == ["Open", "High", "Low", "Close", "Volume"]


@pytest.mark.network
@pytest.mark.parametrize("interval", MULTI_TIMEFRAMES)
def test_multi_timeframe_intervals_are_accepted(interval: str) -> None:
    assert not fetch_ohlcv("AAPL", interval).bars.empty
