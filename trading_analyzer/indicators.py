"""Indicateurs techniques : fonctions pures, sans état et sans Streamlit."""

import pandas as pd
import pandas_ta as ta  # noqa: F401 — enregistre l'accesseur df.ta

# Indicateurs attendus : nom affiché -> préfixe de colonne pandas-ta.
# Les noms exacts changent selon la version de pandas-ta (BBU_20_2.0_2.0…) : on cherche par préfixe.
EXPECTED_INDICATORS: dict[str, str] = {
    "EMA 20": "EMA_20",
    "EMA 50": "EMA_50",
    "EMA 200": "EMA_200",
    "RSI 14": "RSI_14",
    "MACD": "MACD_12_26_9",
    "MACD Signal": "MACDs_12_26_9",
    "MACD Histogramme": "MACDh_12_26_9",
    "Bollinger haute": "BBU_",
    "Bollinger basse": "BBL_",
    "Bollinger médiane": "BBM_",
    "ATR 14": "ATRr_14",
}


def find_column(df: pd.DataFrame, prefix: str) -> str | None:
    """Renvoie la première colonne dont le nom commence par `prefix`, sinon None."""
    return next((str(c) for c in df.columns if str(c).startswith(prefix)), None)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Renvoie une copie de `df` enrichie des EMA 20/50/200, RSI 14, MACD 12/26/9, Bollinger 20/2 et ATR 14.

    Un indicateur dont l'historique est insuffisant est absent ou vaut NaN :
    utiliser `missing_indicators` pour le savoir.
    """
    out = df.copy()
    out.ta.ema(length=20, append=True)
    out.ta.ema(length=50, append=True)
    out.ta.ema(length=200, append=True)
    out.ta.rsi(length=14, append=True)
    out.ta.macd(fast=12, slow=26, signal=9, append=True)
    out.ta.bbands(length=20, std=2, append=True)
    out.ta.atr(length=14, append=True)  # colonne ATRr_14 (moyenne de Wilder)
    return out


def missing_indicators(df: pd.DataFrame) -> list[str]:
    """Liste les indicateurs absents ou non définis (NaN) sur la dernière bougie."""
    missing = []
    last = df.iloc[-1] if not df.empty else None
    for label, prefix in EXPECTED_INDICATORS.items():
        col = find_column(df, prefix)
        if col is None or last is None or pd.isna(last[col]):
            missing.append(label)
    return missing
