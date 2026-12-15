import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from trading_analyzer.indicators import add_indicators, find_column, missing_indicators


def _series(close: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(close), freq="1D")
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1}, index=idx)


def test_ema_of_constant_series_is_the_constant() -> None:
    df = add_indicators(_series(np.full(300, 42.0)))
    for col in ("EMA_20", "EMA_50", "EMA_200"):
        assert df[col].iloc[-1] == pytest.approx(42.0)


def test_rsi_is_100_on_strictly_increasing_series() -> None:
    df = add_indicators(_series(np.arange(1.0, 301.0)))
    assert df["RSI_14"].iloc[-1] == pytest.approx(100.0)


def test_bollinger_middle_band_is_sma20(ohlcv: pd.DataFrame) -> None:
    df = add_indicators(ohlcv)
    middle = find_column(df, "BBM_")
    assert middle is not None
    sma20 = ohlcv["Close"].rolling(20).mean()
    pd.testing.assert_series_equal(df[middle], sma20, check_names=False)


def test_add_indicators_does_not_mutate_input(ohlcv: pd.DataFrame) -> None:
    before = ohlcv.copy()
    add_indicators(ohlcv)
    pd.testing.assert_frame_equal(ohlcv, before)


def test_find_column_by_prefix(ohlcv: pd.DataFrame) -> None:
    df = add_indicators(ohlcv)
    upper = find_column(df, "BBU_")
    assert upper is not None and upper.startswith("BBU_20")
    assert find_column(df, "STOCH_") is None
    assert find_column(df, "ATRr_") == "ATRr_14"


def test_no_missing_indicator_on_long_history(ohlcv: pd.DataFrame) -> None:
    assert missing_indicators(add_indicators(ohlcv)) == []


@pytest.mark.parametrize(
    ("n", "expected_missing"),
    [
        (30, ["EMA 50", "EMA 200", "MACD", "MACD Signal", "MACD Histogramme"]),
        (40, ["EMA 50", "EMA 200"]),
        (100, ["EMA 200"]),
    ],
)
def test_short_history_reports_missing_indicators(n: int, expected_missing: list[str]) -> None:
    df = add_indicators(make_ohlcv(n))
    assert missing_indicators(df) == expected_missing


def test_very_short_history_does_not_crash() -> None:
    df = add_indicators(make_ohlcv(5))
    assert "RSI 14" in missing_indicators(df)
