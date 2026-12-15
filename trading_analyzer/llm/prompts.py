"""Faits structurés, prompt et texte de repli pour l'explication d'un signal (audit B-04, A12).

Le signal est calculé en Python (`trading_analyzer.signals`) ; le LLM ne reçoit que des faits
et doit expliquer ce signal, sans en décider un autre.
"""

import json
import math
from typing import Any

import pandas as pd

from trading_analyzer.config import LLM_RECENT_CLOSES
from trading_analyzer.indicators import EXPECTED_INDICATORS, find_column, missing_indicators
from trading_analyzer.signals import Signal


def _round(value: float, decimals: int = 5) -> float | None:
    return round(value, decimals) if math.isfinite(value) else None


def build_facts(df: pd.DataFrame, signal: Signal, *, asset_name: str, symbol: str, interval: str) -> dict[str, Any]:
    """Rassemble les faits transmis au LLM : actif, date, signal, règles, niveaux et historique récent.

    Les indicateurs indisponibles sont listés explicitement plutôt qu'omis, et aucune
    valeur NaN n'est transmise (audit B-08).
    """
    if df.empty:
        raise ValueError("aucune bougie à résumer")
    last = df.iloc[-1]
    indicators: dict[str, float | None] = {}
    for label, prefix in EXPECTED_INDICATORS.items():
        col = find_column(df, prefix)
        if col is not None and pd.notna(last[col]):
            indicators[label] = _round(float(last[col]), 2 if prefix == "RSI_14" else 5)

    bbu, bbl, bbm = (find_column(df, p) for p in ("BBU_", "BBL_", "BBM_"))
    if bbu and bbl and bbm and pd.notna(last[bbu]) and pd.notna(last[bbl]) and last[bbm]:
        indicators["Largeur Bollinger (% de la médiane)"] = _round(
            float((last[bbu] - last[bbl]) / last[bbm] * 100), 2
        )

    facts: dict[str, Any] = {
        "actif": asset_name,
        "symbole": symbol,
        "unite_de_temps": interval,
        "bougie_cloturee": pd.Timestamp(df.index[-1]).isoformat(),
        "cloture": _round(float(last["Close"])),
        "clotures_recentes": [_round(float(c)) for c in df["Close"].tail(LLM_RECENT_CLOSES)],
        "indicateurs": indicators,
        "indicateurs_indisponibles": missing_indicators(df),
        "strategie": signal.strategy,
        "signal_calcule": signal.direction,
        "conditions": [{"regle": c.label, "verifiee": c.met} for c in signal.conditions],
    }
    if signal.risk is not None:
        facts["niveaux"] = {
            "stop": _round(signal.risk.stop),
            "objectif": _round(signal.risk.target),
            "ratio_gain_risque": _round(signal.risk.risk_reward, 2),
        }
    return facts


def build_prompt(facts: dict[str, Any]) -> str:
    """Prompt d'explication : le signal est imposé, le modèle l'explique à partir des faits."""
    return f"""Tu rédiges l'explication d'un signal d'analyse technique déjà calculé par des règles fixes.
Tu n'as pas à décider du signal : recopie exactement la valeur de "signal_calcule" dans le champ "signal".

Faits (JSON) :
{json.dumps(facts, ensure_ascii=False, indent=2)}

Consignes :
1. Explique en 3 à 6 phrases, en français, pourquoi les règles conduisent à ce signal,
   en citant les conditions vérifiées ou non.
2. Situe la tendance (EMA) et le momentum (RSI, MACD) à l'aide des valeurs fournies, sans en inventer d'autres.
3. Les bandes de Bollinger mesurent la volatilité : ne les présente pas comme des supports ou des résistances.
4. Si des niveaux de stop et d'objectif sont fournis, rappelle-les ; n'en propose pas d'autres.
5. Ne commente pas les indicateurs indisponibles et ne fais aucune prédiction de prix.

Réponds uniquement avec un objet JSON contenant les champs "signal" et "explication"."""


def fallback_explanation(signal: Signal) -> str:
    """Explication générée par gabarit, sans LLM, à partir des seules règles évaluées."""
    if signal.missing:
        return (
            f"Signal {signal.direction} : indicateurs indisponibles ({', '.join(signal.missing)}), "
            "la stratégie ne peut pas être évaluée."
        )
    met = [c.label for c in signal.conditions if c.met]
    unmet = [c.label for c in signal.conditions if not c.met]
    lines = [f"Signal **{signal.direction}** ({signal.strategy})."]
    if met:
        lines.append("Conditions vérifiées : " + " ; ".join(met) + ".")
    if unmet:
        lines.append("Conditions non vérifiées : " + " ; ".join(unmet) + ".")
    if signal.risk is not None:
        lines.append(
            f"Stop {signal.risk.stop:.5f}, objectif {signal.risk.target:.5f} "
            f"(ratio gain/risque {signal.risk.risk_reward:.2f}, hors coûts)."
        )
    return "\n\n".join(lines)
