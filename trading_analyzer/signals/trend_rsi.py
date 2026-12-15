"""Stratégie « tendance EMA + momentum » : filtre de tendance EMA 50/200, déclencheur MACD et RSI.

Règles, toutes évaluées sur la dernière bougie clôturée, avec des comparaisons strictes
(une égalité exacte ne déclenche rien) :

- ACHAT : clôture > EMA 200, EMA 50 > EMA 200, MACD > signal MACD, RSI dans [50, 70[ ;
- VENTE : clôture < EMA 200, EMA 50 < EMA 200, MACD < signal MACD, RSI dans ]30, 50] ;
- ATTENTE sinon, ou si un indicateur nécessaire est indisponible.

Le RSI borné évite d'acheter un marché déjà suracheté (≥ 70) ou de vendre un marché survendu (≤ 30).
"""

import math

import pandas as pd

from trading_analyzer.config import (
    ATR_STOP_MULTIPLE,
    ATR_TARGET_MULTIPLE,
    RSI_MIDLINE,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
)
from trading_analyzer.indicators import find_column
from trading_analyzer.signals.base import Condition, Direction, RiskLevels, Signal

# Indicateurs nécessaires : nom affiché -> préfixe de colonne pandas-ta.
REQUIRED: dict[str, str] = {
    "EMA 50": "EMA_50",
    "EMA 200": "EMA_200",
    "RSI 14": "RSI_14",
    "MACD": "MACD_12_26_9",
    "MACD Signal": "MACDs_12_26_9",
}


def risk_levels(
    direction: Direction,
    close: float,
    atr: float | None,
    *,
    stop_multiple: float = ATR_STOP_MULTIPLE,
    target_multiple: float = ATR_TARGET_MULTIPLE,
) -> RiskLevels | None:
    """Stop à `stop_multiple` ATR et objectif à `target_multiple` ATR de la clôture.

    Renvoie None pour ATTENTE, ou si l'ATR est indisponible ou nul.
    """
    if direction == "ATTENTE" or atr is None or not math.isfinite(atr) or atr <= 0:
        return None
    sign = 1.0 if direction == "ACHAT" else -1.0
    return RiskLevels(
        entry=close,
        stop=close - sign * stop_multiple * atr,
        target=close + sign * target_multiple * atr,
        atr=atr,
    )


def _value(last: pd.Series, df: pd.DataFrame, prefix: str) -> float | None:
    col = find_column(df, prefix)
    if col is None or pd.isna(last[col]):
        return None
    return float(last[col])


class TrendMomentumStrategy:
    """Tendance EMA 50/200 filtrée, déclenchée par le MACD et le RSI."""

    name = "Tendance EMA + momentum"

    def evaluate(self, df: pd.DataFrame) -> Signal:
        if df.empty:
            raise ValueError("aucune bougie à évaluer")
        last = df.iloc[-1]
        as_of = pd.Timestamp(df.index[-1])
        close = float(last["Close"])
        raw = {label: _value(last, df, prefix) for label, prefix in REQUIRED.items()}
        values = {label: v for label, v in raw.items() if v is not None}
        missing = tuple(label for label in REQUIRED if label not in values)
        if missing:
            return Signal(self.name, "ATTENTE", as_of, close, missing=missing)

        ema50, ema200 = values["EMA 50"], values["EMA 200"]
        rsi, macd, macd_signal = values["RSI 14"], values["MACD"], values["MACD Signal"]

        bullish = (
            Condition("Clôture au-dessus de l'EMA 200", close > ema200),
            Condition("EMA 50 au-dessus de l'EMA 200", ema50 > ema200),
            Condition("MACD au-dessus de sa ligne de signal", macd > macd_signal),
            Condition(
                f"RSI entre {RSI_MIDLINE:g} et {RSI_OVERBOUGHT:g} (exclu)", RSI_MIDLINE <= rsi < RSI_OVERBOUGHT
            ),
        )
        bearish = (
            Condition("Clôture en dessous de l'EMA 200", close < ema200),
            Condition("EMA 50 en dessous de l'EMA 200", ema50 < ema200),
            Condition("MACD en dessous de sa ligne de signal", macd < macd_signal),
            Condition(f"RSI entre {RSI_OVERSOLD:g} (exclu) et {RSI_MIDLINE:g}", RSI_OVERSOLD < rsi <= RSI_MIDLINE),
        )

        direction: Direction
        conditions: tuple[Condition, ...]
        if all(c.met for c in bullish):
            direction, conditions = "ACHAT", bullish
        elif all(c.met for c in bearish):
            direction, conditions = "VENTE", bearish
        else:
            direction, conditions = "ATTENTE", bullish + bearish

        risk = risk_levels(direction, close, _value(last, df, "ATRr_14"))
        return Signal(self.name, direction, as_of, close, conditions=conditions, risk=risk)

    def directions(self, df: pd.DataFrame) -> pd.Series:
        """Mêmes règles que `evaluate`, vectorisées sur toutes les bougies (indicateurs causaux)."""
        cols = {label: find_column(df, prefix) for label, prefix in REQUIRED.items()}
        if any(c is None for c in cols.values()):
            return pd.Series(float("nan"), index=df.index)
        v = {label: df[c].astype(float) for label, c in cols.items() if c is not None}
        close = df["Close"].astype(float)
        ema50, ema200, rsi = v["EMA 50"], v["EMA 200"], v["RSI 14"]
        macd, macd_signal = v["MACD"], v["MACD Signal"]

        bullish = (
            (close > ema200) & (ema50 > ema200) & (macd > macd_signal) & (rsi >= RSI_MIDLINE) & (rsi < RSI_OVERBOUGHT)
        )
        bearish = (
            (close < ema200) & (ema50 < ema200) & (macd < macd_signal) & (rsi > RSI_OVERSOLD) & (rsi <= RSI_MIDLINE)
        )
        out = pd.Series(0.0, index=df.index)
        out[bullish] = 1.0
        out[bearish] = -1.0
        out[pd.concat(v.values(), axis=1).isna().any(axis=1)] = float("nan")
        return out


DEFAULT_STRATEGY = TrendMomentumStrategy()


def evaluate_signal(df: pd.DataFrame) -> Signal:
    """Signal de la stratégie par défaut sur la dernière bougie clôturée de `df`."""
    return DEFAULT_STRATEGY.evaluate(df)
