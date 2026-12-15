"""Tests du backtest : règles d'exécution, coûts, métriques et absence de look-ahead."""

import math

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from trading_analyzer.backtest import main, metrics_row, run_backtest, trades_frame
from trading_analyzer.indicators import add_indicators
from trading_analyzer.signals import DEFAULT_STRATEGY, evaluate_signal

NAN = float("nan")
DIRECTION_VALUE = {"ACHAT": 1.0, "VENTE": -1.0, "ATTENTE": 0.0}


def _frame(bars: list[tuple[float, float, float, float]], signals: list[float], atr: float = 1.0) -> pd.DataFrame:
    """Bougies (open, high, low, close) dont les indicateurs produisent exactement `signals`.

    1 = ACHAT, -1 = VENTE, 0 = ATTENTE (RSI suracheté), NaN = EMA 200 indisponible.
    """
    rows = []
    for (o, h, lo, c), s in zip(bars, signals, strict=True):
        side = 1.0 if math.isnan(s) or s >= 0 else -1.0
        rows.append(
            {
                "Open": o, "High": h, "Low": lo, "Close": c, "Volume": 0,
                "EMA_50": c - side * 5, "EMA_200": NAN if math.isnan(s) else c - side * 10,
                "RSI_14": 80.0 if s == 0 else 50.0 + side * 10,
                "MACD_12_26_9": side, "MACDs_12_26_9": 0.0, "ATRr_14": atr,
            }
        )
    index = pd.date_range("2026-01-01", periods=len(rows), freq="1D", tz="UTC")
    return pd.DataFrame(rows, index=index)


FLAT = (100.0, 100.5, 99.5, 100.0)


# --- cohérence avec le signal affiché et absence de look-ahead -----------------


def test_frame_helper_produces_the_requested_signals() -> None:
    signals = [NAN, 1.0, 0.0, -1.0]
    df = _frame([FLAT] * 4, signals)
    assert DEFAULT_STRATEGY.directions(df).tolist()[1:] == signals[1:]
    assert math.isnan(DEFAULT_STRATEGY.directions(df).iloc[0])


def test_vectorized_directions_match_evaluate_on_every_bar() -> None:
    df = add_indicators(make_ohlcv(400, seed=3))
    directions = DEFAULT_STRATEGY.directions(df)
    assert directions.isna().any() and (directions == 0).any(), "le jeu de données doit couvrir plusieurs cas"
    for t in range(1, len(df) + 1):
        signal = evaluate_signal(df.iloc[:t])
        expected = NAN if signal.missing else DIRECTION_VALUE[signal.direction]
        got = directions.iloc[t - 1]
        assert (math.isnan(got) and math.isnan(expected)) or got == expected, f"bougie {t - 1}"


@pytest.mark.parametrize("cut", [300, 400, 500])
def test_backtest_uses_only_past_data(cut: int) -> None:
    """Les trades terminés avant `cut` sont identiques, que la suite de l'historique existe ou non."""
    full = run_backtest(add_indicators(make_ohlcv(600, seed=1)))
    truncated = run_backtest(add_indicators(make_ohlcv(600, seed=1).iloc[:cut]))
    closed = [t for t in truncated.trades if t.exit_reason != "fin des données"]
    assert closed == [t for t in full.trades if t.exit_time <= truncated.end][: len(closed)]
    pd.testing.assert_series_equal(
        DEFAULT_STRATEGY.directions(add_indicators(make_ohlcv(600, seed=1).iloc[:cut])),
        DEFAULT_STRATEGY.directions(add_indicators(make_ohlcv(600, seed=1))).iloc[:cut],
    )


def test_backtest_is_reproducible() -> None:
    df = add_indicators(make_ohlcv(600, seed=2))
    a, b = run_backtest(df, cost_per_side=0.001), run_backtest(df.copy(), cost_per_side=0.001)
    assert a.trades == b.trades and a.metrics == b.metrics
    pd.testing.assert_series_equal(a.equity, b.equity)


# --- règles d'exécution -----------------------------------------------------------


def test_entry_at_next_open_and_exit_at_target() -> None:
    # Signal ACHAT à la clôture de la bougie 1 ; entrée à l'ouverture de la bougie 2 (101).
    bars = [FLAT, FLAT, (101.0, 101.5, 100.5, 101.0), (101.0, 104.5, 100.5, 104.0)]
    result = run_backtest(_frame(bars, [NAN, 1.0, 0.0, 0.0]))
    (trade,) = result.trades
    assert trade.direction == "ACHAT"
    assert trade.entry_time == result.start == result.equity.index[0]
    assert trade.entry_price == 101.0
    assert trade.exit_reason == "objectif"
    assert trade.exit_price == pytest.approx(101.0 + 3.0)  # 3 ATR
    assert trade.net_return == pytest.approx(3.0 / 101.0)
    assert trade.bars_held == 2


def test_stop_wins_when_stop_and_target_hit_in_same_bar() -> None:
    bars = [FLAT, FLAT, (100.0, 104.0, 98.0, 100.0)]
    (trade,) = run_backtest(_frame(bars, [NAN, 1.0, 0.0])).trades
    assert trade.exit_reason == "stop"
    assert trade.exit_price == pytest.approx(98.5)  # 1,5 ATR sous l'entrée


def test_gap_through_stop_exits_at_open() -> None:
    bars = [FLAT, FLAT, FLAT, (97.0, 97.5, 96.5, 97.0)]
    (trade,) = run_backtest(_frame(bars, [NAN, 1.0, 0.0, 0.0])).trades
    assert trade.exit_reason == "stop"
    assert trade.exit_price == 97.0, "un gap sous le stop sort à l'ouverture, pas au stop"


def test_short_trade_is_mirrored() -> None:
    bars = [FLAT, FLAT, (100.0, 100.5, 96.5, 97.0)]
    (trade,) = run_backtest(_frame(bars, [NAN, -1.0, 0.0])).trades
    assert trade.direction == "VENTE"
    assert trade.exit_reason == "objectif"
    assert trade.exit_price == pytest.approx(97.0)
    assert trade.net_return == pytest.approx(0.03)


def test_opposite_signal_exits_at_next_open_and_reverses() -> None:
    bars = [FLAT, FLAT, FLAT, (100.2, 100.5, 99.8, 100.0), FLAT]
    first, second = run_backtest(_frame(bars, [NAN, 1.0, -1.0, 0.0, 0.0])).trades
    assert (first.exit_reason, first.exit_price) == ("signal opposé", 100.2)
    assert (second.direction, second.entry_price) == ("VENTE", 100.2)
    assert second.exit_reason == "fin des données"
    assert second.exit_price == 100.0


def test_no_entry_without_signal() -> None:
    result = run_backtest(_frame([FLAT] * 5, [NAN, 0.0, 0.0, 0.0, 0.0]))
    assert result.trades == ()
    assert result.metrics.trades == 0
    assert result.metrics.win_rate is None and result.metrics.profit_factor is None
    assert result.metrics.total_return == 0.0
    assert result.metrics.exposure == 0.0


# --- coûts et métriques -------------------------------------------------------------


def test_costs_are_charged_on_entry_and_exit() -> None:
    bars = [FLAT, FLAT, (101.0, 101.5, 100.5, 101.0), (101.0, 104.5, 100.5, 104.0)]
    df = _frame(bars, [NAN, 1.0, 0.0, 0.0])
    cost = 0.001
    (trade,) = run_backtest(df, cost_per_side=cost).trades
    assert trade.net_return == pytest.approx((1 - cost) ** 2 * (104.0 / 101.0) - 1)
    result = run_backtest(df, cost_per_side=cost)
    assert result.metrics.total_return == pytest.approx(trade.net_return)
    assert result.equity.iloc[-1] == pytest.approx(1 + trade.net_return)


def test_metrics_on_known_trades() -> None:
    # Un gain à l'objectif (+3 %), puis une perte au stop (-1,5 %).
    bars = [FLAT, FLAT, (100.0, 103.5, 99.5, 103.0), FLAT, (100.0, 100.5, 98.0, 98.5)]
    result = run_backtest(_frame(bars, [NAN, 1.0, 0.0, 1.0, 0.0]))
    gain, loss = (t.net_return for t in result.trades)
    assert gain == pytest.approx(0.03) and loss == pytest.approx(-0.015)
    m = result.metrics
    assert m.trades == 2
    assert m.win_rate == 0.5
    assert m.profit_factor == pytest.approx(2.0)
    assert m.expectancy == pytest.approx(0.0075)
    assert m.total_return == pytest.approx(1.03 * 0.985 - 1)
    assert m.max_drawdown < 0
    assert m.exposure == pytest.approx(2 / 3)  # bougies 2 et 4 sur la fenêtre 2 à 4
    assert m.buy_hold_return == pytest.approx(98.5 / 100.0 - 1)


def test_profit_factor_is_infinite_without_loss() -> None:
    bars = [FLAT, FLAT, (100.0, 103.5, 99.5, 103.0)]
    assert run_backtest(_frame(bars, [NAN, 1.0, 0.0])).metrics.profit_factor == math.inf


def test_random_walk_backtest_is_consistent() -> None:
    result = run_backtest(add_indicators(make_ohlcv(800, seed=4)), cost_per_side=0.0005)
    m = result.metrics
    assert m.trades == len(result.trades) > 0
    assert -1 <= m.max_drawdown <= 0
    assert 0 <= m.exposure <= 1
    assert len(result.equity) == len(result.buy_hold)
    assert np.isfinite(result.equity.to_numpy()).all()
    assert all(t.exit_time >= t.entry_time for t in result.trades)
    assert len(trades_frame(result)) == m.trades
    assert metrics_row(result)["Trades"] == m.trades


def test_history_too_short_raises() -> None:
    with pytest.raises(ValueError, match="trop court"):
        run_backtest(_frame([FLAT] * 3, [NAN, NAN, 1.0]))


@pytest.mark.parametrize("cost", [-0.001, 1.0])
def test_invalid_cost_raises(cost: float) -> None:
    with pytest.raises(ValueError, match="cost_per_side"):
        run_backtest(_frame([FLAT] * 3, [NAN, 1.0, 0.0]), cost_per_side=cost)


def test_cli_report_without_network(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from tests.conftest import as_yfinance
    from trading_analyzer.data import yahoo

    def fake_download(symbol: str, **_: object) -> pd.DataFrame:
        return as_yfinance(make_ohlcv(400, tz="UTC"), symbol)

    monkeypatch.setattr(yahoo.yf, "download", fake_download)
    main(["--interval", "1d", "--category", "Indices", "--cost", "0.05"])
    out = capsys.readouterr().out
    assert "CAC 40" in out and "Profit factor" in out
