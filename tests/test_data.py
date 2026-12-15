from typing import Any

import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

from tests.conftest import as_yfinance, make_ohlcv
from trading_analyzer.config import CALC_PERIOD, DISPLAY_LOOKBACK, MIN_BARS
from trading_analyzer.data import (
    DataError,
    InsufficientDataError,
    display_window,
    drop_unclosed_bar,
    fetch_ohlcv,
    market_gaps,
    normalize_ohlcv,
)


class FakeDownloader:
    """Remplace `yf.download` et mémorise les arguments reçus."""

    def __init__(self, result: pd.DataFrame | None = None, error: Exception | None = None) -> None:
        self.result, self.error = result, error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, symbol: str, **kwargs: Any) -> pd.DataFrame:
        self.calls.append({"symbol": symbol, **kwargs})
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


# --- normalize_ohlcv ---------------------------------------------------------


def test_normalize_flattens_multiindex_columns(ohlcv: pd.DataFrame) -> None:
    df = normalize_ohlcv(as_yfinance(ohlcv))
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    pd.testing.assert_frame_equal(df, ohlcv, check_dtype=False, check_names=False)


def test_normalize_drops_rows_without_prices(ohlcv: pd.DataFrame) -> None:
    raw = ohlcv.copy()
    raw.iloc[3, raw.columns.get_loc("Close")] = float("nan")
    assert len(normalize_ohlcv(raw)) == len(ohlcv) - 1


def test_normalize_rejects_missing_columns(ohlcv: pd.DataFrame) -> None:
    with pytest.raises(DataError, match="Volume"):
        normalize_ohlcv(ohlcv.drop(columns="Volume"))


# --- drop_unclosed_bar -------------------------------------------------------


def test_open_intraday_bar_is_dropped() -> None:
    df = make_ohlcv(10, freq="15min", tz="UTC")
    last_open = df.index[-1]
    now = last_open + pd.Timedelta(minutes=7)
    assert len(drop_unclosed_bar(df, "15m", now)) == 9


def test_closed_intraday_bar_is_kept() -> None:
    df = make_ohlcv(10, freq="15min", tz="UTC")
    now = df.index[-1] + pd.Timedelta(minutes=15)
    assert len(drop_unclosed_bar(df, "15m", now)) == 10


def test_exchange_timezone_index_is_compared_in_utc() -> None:
    df = make_ohlcv(10, freq="1h", tz="America/New_York")
    last_open_utc = df.index[-1].tz_convert("UTC")
    assert len(drop_unclosed_bar(df, "1h", last_open_utc + pd.Timedelta(minutes=59))) == 9
    assert len(drop_unclosed_bar(df, "1h", last_open_utc + pd.Timedelta(minutes=60))) == 10


def test_daily_naive_index_is_treated_as_utc() -> None:
    df = make_ohlcv(10, freq="1D")  # index naïf, comme yfinance en 1d
    today = df.index[-1]
    assert len(drop_unclosed_bar(df, "1d", pd.Timestamp(today, tz="UTC") + pd.Timedelta(hours=18))) == 9
    assert len(drop_unclosed_bar(df, "1d", pd.Timestamp(today, tz="UTC") + pd.Timedelta(days=1))) == 10


# --- display_window ----------------------------------------------------------


def test_display_window_truncates_only_to_lookback() -> None:
    df = make_ohlcv(5 * 365, freq="1D")
    shown = display_window(df, "1d")
    assert shown.index[-1] == df.index[-1]
    assert shown.index[0] >= df.index[-1] - DISPLAY_LOOKBACK["1d"]
    assert len(shown) < len(df)


# --- fetch_ohlcv -------------------------------------------------------------


def test_fetch_uses_long_calc_period_and_returns_closed_bars() -> None:
    df = make_ohlcv(400, freq="1D")
    downloader = FakeDownloader(as_yfinance(df))
    now = pd.Timestamp(df.index[-1], tz="UTC") + pd.Timedelta(hours=12)  # dernière bougie en cours

    market = fetch_ohlcv("TEST", "1d", now=now, downloader=downloader)

    assert downloader.calls[0]["period"] == CALC_PERIOD["1d"] == "5y"
    assert downloader.calls[0]["interval"] == "1d"
    assert len(market.bars) == 399
    assert market.open_bar_dropped
    # Le dernier prix connu vient de la bougie en cours, présenté à part.
    assert market.last_price == pytest.approx(df["Close"].iloc[-1])
    assert market.last_price_time == df.index[-1]
    assert market.bars.index[-1] == df.index[-2]


def test_fetch_keeps_last_bar_when_closed() -> None:
    df = make_ohlcv(400, freq="1D")
    now = pd.Timestamp(df.index[-1], tz="UTC") + pd.Timedelta(days=2)
    market = fetch_ohlcv("TEST", "1d", now=now, downloader=FakeDownloader(as_yfinance(df)))
    assert len(market.bars) == 400
    assert not market.open_bar_dropped


def test_fetch_empty_response_raises_data_error() -> None:
    with pytest.raises(DataError, match="aucune donnée"):
        fetch_ohlcv("TEST", "1d", downloader=FakeDownloader(pd.DataFrame()))


def test_fetch_short_history_raises_insufficient_data() -> None:
    df = make_ohlcv(MIN_BARS - 1, freq="1D")
    now = pd.Timestamp(df.index[-1], tz="UTC") + pd.Timedelta(days=2)
    with pytest.raises(InsufficientDataError, match=f"{MIN_BARS - 1} bougies"):
        fetch_ohlcv("TEST", "1d", now=now, downloader=FakeDownloader(as_yfinance(df)))


@pytest.mark.parametrize("error", [YFRateLimitError(), ConnectionError("réseau coupé"), OSError("curl")])
def test_fetch_network_errors_become_data_error(error: Exception) -> None:
    with pytest.raises(DataError, match="téléchargement Yahoo impossible"):
        fetch_ohlcv("TEST", "1d", downloader=FakeDownloader(error=error))


def test_fetch_unknown_interval() -> None:
    with pytest.raises(ValueError, match="inconnue"):
        fetch_ohlcv("TEST", "3h", downloader=FakeDownloader(pd.DataFrame()))


def test_market_gaps_daily_weekend() -> None:
    # Jeudi, vendredi, lundi : un seul trou, du samedi 00:00 au lundi 00:00.
    index = pd.DatetimeIndex(["2026-01-01", "2026-01-02", "2026-01-05"])
    assert market_gaps(index, "1d") == [(pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-05"))]


def test_market_gaps_intraday_night() -> None:
    # Séance US en 1h : dernière bougie 15:30, reprise le lendemain à 09:30.
    index = pd.DatetimeIndex(["2026-01-05 14:30", "2026-01-05 15:30", "2026-01-06 09:30", "2026-01-06 10:30"])
    assert market_gaps(index, "1h") == [(pd.Timestamp("2026-01-05 16:30"), pd.Timestamp("2026-01-06 09:30"))]


def test_market_gaps_continuous_market_has_none() -> None:
    index = pd.date_range("2026-01-01", periods=50, freq="15min", tz="UTC")
    assert market_gaps(index, "15m") == []
    assert market_gaps(index[:1], "15m") == []
