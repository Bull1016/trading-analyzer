import math

import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from trading_analyzer.indicators import add_indicators
from trading_analyzer.signals import Signal, evaluate_signal, risk_levels, synthesize


def _bar(
    *,
    close: float = 110.0,
    ema50: float = 105.0,
    ema200: float = 100.0,
    rsi: float = 60.0,
    macd: float = 1.0,
    macd_signal: float = 0.5,
    atr: float = 2.0,
) -> pd.DataFrame:
    """Une bougie clôturée avec ses indicateurs ; par défaut, toutes les règles ACHAT sont vérifiées."""
    return pd.DataFrame(
        {
            "Open": [close], "High": [close], "Low": [close], "Close": [close], "Volume": [0],
            "EMA_50": [ema50], "EMA_200": [ema200], "RSI_14": [rsi],
            "MACD_12_26_9": [macd], "MACDs_12_26_9": [macd_signal], "ATRr_14": [atr],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-01-02", tz="UTC")]),
    )


BEARISH = {"close": 90.0, "ema50": 95.0, "ema200": 100.0, "rsi": 40.0, "macd": -1.0, "macd_signal": -0.5}


# --- stratégie : déclenche, ne déclenche pas, cas limites --------------------


def test_buy_when_all_bullish_rules_hold() -> None:
    signal = evaluate_signal(_bar())
    assert signal.direction == "ACHAT"
    assert all(c.met for c in signal.conditions)
    assert signal.as_of == pd.Timestamp("2026-01-02", tz="UTC")


def test_sell_when_all_bearish_rules_hold() -> None:
    signal = evaluate_signal(_bar(**BEARISH))
    assert signal.direction == "VENTE"
    assert all(c.met for c in signal.conditions)


@pytest.mark.parametrize(
    "override",
    [
        {"rsi": 75.0},  # suracheté
        {"rsi": 70.0},  # borne exclue
        {"macd": 0.2},  # MACD sous son signal
        {"ema50": 99.0},  # EMA 50 sous l'EMA 200
        {"close": 100.0},  # égalité exacte prix = EMA 200
    ],
)
def test_wait_when_a_bullish_rule_fails(override: dict[str, float]) -> None:
    signal = evaluate_signal(_bar(**override))
    assert signal.direction == "ATTENTE"
    assert signal.risk is None
    assert any(not c.met for c in signal.conditions)


def test_rsi_midline_is_included_for_buy_and_sell() -> None:
    assert evaluate_signal(_bar(rsi=50.0)).direction == "ACHAT"
    assert evaluate_signal(_bar(**{**BEARISH, "rsi": 50.0})).direction == "VENTE"


def test_sell_not_triggered_when_oversold() -> None:
    assert evaluate_signal(_bar(**{**BEARISH, "rsi": 30.0})).direction == "ATTENTE"


def test_missing_indicator_forces_wait() -> None:
    signal = evaluate_signal(_bar(ema200=math.nan))
    assert signal.direction == "ATTENTE"
    assert signal.missing == ("EMA 200",)
    assert signal.conditions == ()


def test_short_history_gives_wait_with_missing_indicators() -> None:
    signal = evaluate_signal(add_indicators(make_ohlcv(60)))
    assert signal.direction == "ATTENTE"
    assert "EMA 200" in signal.missing


def test_empty_frame_raises() -> None:
    with pytest.raises(ValueError):
        evaluate_signal(_bar().iloc[:0])


# --- reproductibilité et absence de look-ahead -------------------------------


def test_signal_is_reproducible(ohlcv: pd.DataFrame) -> None:
    df = add_indicators(ohlcv)
    assert evaluate_signal(df) == evaluate_signal(df.copy())


@pytest.mark.parametrize("cut", [250, 275, 299])
def test_signal_at_t_uses_only_data_up_to_t(cut: int) -> None:
    """Le signal en t est identique, que les bougies postérieures à t existent ou non."""
    full = add_indicators(make_ohlcv(300))
    truncated = add_indicators(make_ohlcv(300).iloc[:cut])
    assert evaluate_signal(full.iloc[:cut]) == evaluate_signal(truncated)


# --- niveaux de risque (ATR) --------------------------------------------------


def test_buy_risk_levels_from_atr() -> None:
    risk = evaluate_signal(_bar(close=110.0, atr=2.0)).risk
    assert risk is not None
    assert risk.stop == pytest.approx(107.0)
    assert risk.target == pytest.approx(116.0)
    assert risk.risk_reward == pytest.approx(2.0)


def test_sell_risk_levels_are_mirrored() -> None:
    risk = evaluate_signal(_bar(**BEARISH, atr=2.0)).risk
    assert risk is not None
    assert risk.stop == pytest.approx(93.0)
    assert risk.target == pytest.approx(84.0)
    assert risk.risk_reward == pytest.approx(2.0)


@pytest.mark.parametrize("atr", [None, math.nan, 0.0, -1.0])
def test_no_risk_levels_without_valid_atr(atr: float | None) -> None:
    assert risk_levels("ACHAT", 100.0, atr) is None


def test_no_risk_levels_on_wait() -> None:
    assert risk_levels("ATTENTE", 100.0, 2.0) is None


# --- synthèse multi-timeframe ------------------------------------------------

TFS = ["1d", "4h", "15m"]


def _signals(*directions: str) -> dict[str, Signal]:
    ts = pd.Timestamp("2026-01-02", tz="UTC")
    return {tf: Signal("test", d, ts, 1.0) for tf, d in zip(TFS, directions, strict=True)}  # type: ignore[arg-type]


def test_confluence_keeps_the_direction() -> None:
    synthesis = synthesize(_signals("ACHAT", "ACHAT", "ACHAT"), TFS)
    assert (synthesis.direction, synthesis.status, synthesis.bias) == ("ACHAT", "confluence", "ACHAT")


def test_conflict_is_flagged() -> None:
    synthesis = synthesize(_signals("VENTE", "ACHAT", "VENTE"), TFS)
    assert (synthesis.direction, synthesis.status) == ("ATTENTE", "conflit")
    assert "4h" in synthesis.explanation


def test_unconfirmed_entry_waits_but_keeps_bias() -> None:
    synthesis = synthesize(_signals("ACHAT", "ACHAT", "ATTENTE"), TFS)
    assert (synthesis.direction, synthesis.status, synthesis.bias) == ("ATTENTE", "non confirmé", "ACHAT")


def test_no_bias_on_higher_timeframe() -> None:
    synthesis = synthesize(_signals("ATTENTE", "ACHAT", "ACHAT"), TFS)
    assert (synthesis.direction, synthesis.status) == ("ATTENTE", "sans biais")


def test_missing_timeframe_is_incomplete() -> None:
    signals = _signals("ACHAT", "ACHAT", "ACHAT")
    del signals["4h"]
    synthesis = synthesize(signals, TFS)
    assert (synthesis.direction, synthesis.status) == ("ATTENTE", "incomplet")
    assert "4h" in synthesis.explanation
