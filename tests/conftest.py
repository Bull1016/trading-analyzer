"""Fixtures communes : bougies synthétiques, sans réseau."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_analyzer.config import JOURNAL_ENV_VAR


def make_ohlcv(n: int = 300, *, freq: str = "1D", tz: str | None = None, seed: int = 0) -> pd.DataFrame:
    """Bougies OHLCV synthétiques et déterministes (marche aléatoire)."""
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    open_ = close + rng.normal(0, 0.3, n)
    high = np.maximum(open_, close) + 0.5
    low = np.minimum(open_, close) - 0.5
    index = pd.date_range("2024-01-01", periods=n, freq=freq, tz=tz)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": rng.integers(1_000, 5_000, n)},
        index=index,
    )


def as_yfinance(df: pd.DataFrame, symbol: str = "TEST") -> pd.DataFrame:
    """Reproduit le format de `yf.download` : colonnes multi-index (Price, Ticker)."""
    out = df.copy()
    out.columns = pd.MultiIndex.from_product([out.columns, [symbol]], names=["Price", "Ticker"])
    return out


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture(autouse=True)
def _isolated_journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Chaque test écrit dans un journal temporaire, jamais dans celui du projet."""
    path = tmp_path / "journal.sqlite3"
    monkeypatch.setenv(JOURNAL_ENV_VAR, str(path))
    return path
