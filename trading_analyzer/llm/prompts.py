"""Construction du résumé et du prompt envoyés au LLM."""

import pandas as pd

from trading_analyzer.indicators import EXPECTED_INDICATORS, find_column, missing_indicators


def build_data_summary(df: pd.DataFrame) -> str:
    """Résume la dernière bougie clôturée de `df` (avec indicateurs) pour le LLM.

    Les indicateurs indisponibles sont signalés explicitement plutôt qu'omis,
    pour que le modèle ne les invente pas (audit B-08).
    """
    if df.empty:
        raise ValueError("aucune bougie à résumer")
    last = df.iloc[-1]
    lines = [
        f"- Bougie clôturée du : {pd.Timestamp(df.index[-1]).isoformat()}",
        f"- Clôture : {last['Close']:.5f}",
    ]
    if len(df) >= 2:
        prev_close = df["Close"].iloc[-2]
        lines.append(f"- Variation sur la bougie : {(last['Close'] - prev_close) / prev_close * 100:.2f} %")

    for label, prefix in EXPECTED_INDICATORS.items():
        col = find_column(df, prefix)
        if col is not None and pd.notna(last[col]):
            decimals = 2 if prefix == "RSI_14" else 5
            lines.append(f"- {label} : {last[col]:.{decimals}f}")

    missing = missing_indicators(df)
    if missing:
        lines.append(
            f"- Indicateurs indisponibles (historique insuffisant) : {', '.join(missing)}. Ne les commente pas."
        )
    return "\n".join(lines) + "\n"


def build_prompt(data_summary: str, timeframe_label: str) -> str:
    """Prompt d'analyse technique pour une unité de temps."""
    return f"""Tu es un analyste technique expert. Analyse les données suivantes pour le timeframe {timeframe_label}.

Données techniques de la dernière bougie clôturée :
{data_summary}
Instructions :
1. Analyse la tendance (EMA 20/50/200).
2. Analyse le momentum (RSI, MACD).
3. Identifie les niveaux de support/résistance via Bollinger Bands.
4. Donne un signal clair : ACHAT, VENTE ou ATTENTE.
5. Justifie brièvement.

Sois précis, professionnel et concis. Ne mentionne pas que tu es une IA."""
