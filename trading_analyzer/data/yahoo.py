"""Téléchargement et normalisation des bougies OHLCV depuis Yahoo Finance (yfinance).

Aucune fonction de ce module n'appelle Streamlit : les erreurs sont levées sous forme
de DataError et c'est l'interface qui décide de leur affichage.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFException

from trading_analyzer.config import BAR_DURATION, CALC_PERIOD, DISPLAY_LOOKBACK, MIN_BARS

logger = logging.getLogger(__name__)

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Erreurs réseau ou Yahoo attendues. OSError couvre les erreurs de curl_cffi et de
# requests (toutes deux en héritent) ainsi que les erreurs de socket. yfinance journalise
# souvent l'erreur et renvoie un DataFrame vide plutôt que de lever : ce cas est traité à part.
NETWORK_ERRORS: tuple[type[Exception], ...] = (YFException, OSError)

Downloader = Callable[..., pd.DataFrame]


class DataError(Exception):
    """Les données de marché sont indisponibles ou inexploitables."""


class InsufficientDataError(DataError):
    """L'historique clôturé est trop court pour calculer les indicateurs."""


@dataclass(frozen=True)
class MarketData:
    """Bougies clôturées et dernier prix connu, présentés séparément (audit B-03)."""

    symbol: str
    interval: str
    bars: pd.DataFrame
    """Bougies clôturées uniquement : base de tous les calculs."""
    last_price: float
    """Dernier prix connu, éventuellement issu d'une bougie en cours de formation."""
    last_price_time: pd.Timestamp
    open_bar_dropped: bool
    """Vrai si la dernière bougie téléchargée était en cours et a été retirée."""


def normalize_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Aplatit les colonnes multi-index de yfinance et ne garde que l'OHLCV valide."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"colonnes manquantes dans la réponse Yahoo : {', '.join(missing)}")
    df = df[OHLCV_COLUMNS].dropna(subset=["Open", "High", "Low", "Close"])
    return df.sort_index()


def _as_utc(ts: pd.Timestamp) -> pd.Timestamp:
    # yfinance renvoie des index naïfs en 1d : on les interprète comme UTC.
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def drop_unclosed_bar(df: pd.DataFrame, interval: str, now: pd.Timestamp) -> pd.DataFrame:
    """Retire la dernière bougie si elle n'est pas encore clôturée à l'instant `now`.

    La règle est volontairement prudente : une bougie est considérée clôturée quand
    sa durée nominale est écoulée depuis son ouverture. Une bougie journalière d'action
    n'est donc retenue qu'après minuit UTC, et les bougies de séance plus courtes que
    la durée nominale (dernière bougie 1h ou 4h d'une séance) le sont un peu plus tard.
    """
    if df.empty:
        return df
    last_open = _as_utc(pd.Timestamp(df.index[-1]))
    if last_open + BAR_DURATION[interval] > _as_utc(now):
        return df.iloc[:-1]
    return df


def market_gaps(index: pd.DatetimeIndex, interval: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Renvoie les intervalles sans cotation (nuits, week-ends, jours fériés) entre deux bougies.

    Un trou commence à la fin nominale d'une bougie et se termine à l'ouverture de la
    suivante, quand celle-ci arrive plus tard qu'une durée nominale après la précédente.
    Sert à masquer ces périodes dans le graphique (rangebreaks, audit A16).
    """
    duration = BAR_DURATION[interval]
    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for prev, nxt in zip(index[:-1], index[1:], strict=True):
        end_of_prev = pd.Timestamp(prev) + duration
        if pd.Timestamp(nxt) > end_of_prev:
            gaps.append((end_of_prev, pd.Timestamp(nxt)))
    return gaps


def display_window(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Tronque l'affichage à la fenêtre prévue, sans toucher aux données de calcul."""
    if df.empty:
        return df
    start = df.index[-1] - DISPLAY_LOOKBACK[interval]
    return df[df.index >= start]


def fetch_ohlcv(
    symbol: str,
    interval: str,
    *,
    now: pd.Timestamp | None = None,
    downloader: Downloader | None = None,
    min_bars: int = MIN_BARS,
) -> MarketData:
    """Télécharge l'historique de calcul et renvoie les bougies clôturées.

    Lève DataError si Yahoo ne renvoie rien, et InsufficientDataError si l'historique
    clôturé compte moins de `min_bars` bougies. `downloader` (par défaut `yf.download`)
    et `now` permettent de tester sans réseau et avec une horloge simulée.
    """
    if interval not in CALC_PERIOD:
        raise ValueError(f"unité de temps inconnue : {interval}")
    period = CALC_PERIOD[interval]
    logger.info("Téléchargement Yahoo %s %s (%s)", symbol, interval, period)
    download = downloader if downloader is not None else yf.download
    try:
        raw = download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
    except NETWORK_ERRORS as e:
        logger.warning("Échec du téléchargement Yahoo (%s, %s) : %s", symbol, interval, e)
        raise DataError(f"téléchargement Yahoo impossible : {e}") from e

    if raw is None or raw.empty:
        raise DataError(f"Yahoo n'a renvoyé aucune donnée pour {symbol} en {interval}")

    df = normalize_ohlcv(raw)
    if df.empty:
        raise DataError(f"Yahoo n'a renvoyé aucune bougie exploitable pour {symbol} en {interval}")

    last_price = float(df["Close"].iloc[-1])
    last_price_time = pd.Timestamp(df.index[-1])
    closed = drop_unclosed_bar(df, interval, now if now is not None else pd.Timestamp.now(tz="UTC"))

    if len(closed) < min_bars:
        raise InsufficientDataError(
            f"historique trop court pour {symbol} en {interval} : {len(closed)} bougies clôturées, "
            f"{min_bars} nécessaires (EMA 200)"
        )

    return MarketData(
        symbol=symbol,
        interval=interval,
        bars=closed,
        last_price=last_price,
        last_price_time=last_price_time,
        open_bar_dropped=len(closed) < len(df),
    )
