"""Backtest déterministe d'une stratégie, coûts inclus (audit A14).

Règles de simulation, choisies pour éviter tout biais d'anticipation (look-ahead) :

- le signal de la bougie t est calculé sur sa clôture, avec les seules données ≤ t ;
- l'entrée se fait à l'ouverture de la bougie t+1 ;
- stop et objectif valent `ATR_STOP_MULTIPLE` et `ATR_TARGET_MULTIPLE` fois l'ATR 14 connu en t,
  mesurés depuis le prix d'entrée ;
- sortie au stop, à l'objectif, à l'ouverture qui suit un signal opposé, ou à la dernière clôture ;
- si le stop et l'objectif sont tous deux touchés dans une même bougie, le stop est retenu
  (hypothèse prudente : l'ordre réel des prix dans la bougie est inconnu) ;
- une ouverture au-delà du stop ou de l'objectif (gap) sort au prix d'ouverture ;
- une seule position à la fois, sans levier ; un coût proportionnel (spread, commission,
  glissement) est prélevé à l'entrée et à la sortie.

Aucune fonction de ce module n'appelle Streamlit.
"""

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from trading_analyzer.config import ATR_STOP_MULTIPLE, ATR_TARGET_MULTIPLE
from trading_analyzer.indicators import find_column
from trading_analyzer.signals import DEFAULT_STRATEGY, Strategy

ExitReason = Literal["stop", "objectif", "signal opposé", "fin des données"]

# Nombre minimal de trades pour que les métriques aient un minimum de sens statistique.
MIN_TRADES_FOR_STATS = 30


@dataclass(frozen=True)
class Trade:
    direction: Literal["ACHAT", "VENTE"]
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: ExitReason
    bars_held: int
    """Nombre de bougies pendant lesquelles la position est ouverte (bougie d'entrée comprise)."""
    net_return: float
    """Rendement du trade, coûts d'entrée et de sortie déduits."""


@dataclass(frozen=True)
class BacktestMetrics:
    trades: int
    win_rate: float | None
    """Part des trades gagnants après coûts ; None sans trade."""
    profit_factor: float | None
    """Somme des gains / somme des pertes ; inf sans perte, None sans trade."""
    expectancy: float | None
    """Rendement moyen par trade, après coûts."""
    total_return: float
    max_drawdown: float
    """Plus forte baisse de la courbe de capital depuis un sommet (valeur négative ou nulle)."""
    sharpe: float | None
    """Ratio de Sharpe annualisé (taux sans risque nul), calculé bougie par bougie."""
    exposure: float
    """Part des bougies passées en position."""
    buy_hold_return: float
    """Achat-conservation sur la même période, un aller-retour de coûts déduit."""
    buy_hold_max_drawdown: float


@dataclass(frozen=True)
class BacktestResult:
    strategy: str
    cost_per_side: float
    start: pd.Timestamp
    """Première bougie où une entrée est possible (après le temps de chauffe des indicateurs)."""
    end: pd.Timestamp
    trades: tuple[Trade, ...]
    equity: pd.Series
    """Capital de la stratégie (base 1), valorisé à chaque clôture."""
    buy_hold: pd.Series
    """Capital de l'achat-conservation (base 1), sur les mêmes bougies."""
    metrics: BacktestMetrics


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return float((equity / equity.cummax() - 1).min())


def _bars_per_year(index: pd.Index) -> float | None:
    """Nombre de bougies par an, estimé sur l'index (gère 24/7, séances boursières, Forex)."""
    if len(index) < 2:
        return None
    span_days = (pd.Timestamp(index[-1]) - pd.Timestamp(index[0])).total_seconds() / 86_400
    return (len(index) - 1) / (span_days / 365.25) if span_days > 0 else None


def _metrics(trades: Sequence[Trade], equity: pd.Series, buy_hold: pd.Series, in_position: int) -> BacktestMetrics:
    returns = np.array([t.net_return for t in trades])
    gains, losses = returns[returns > 0].sum(), -returns[returns < 0].sum()
    profit_factor: float | None
    if not len(returns):
        profit_factor = None
    elif losses == 0:
        profit_factor = math.inf
    else:
        profit_factor = float(gains / losses)

    bar_returns = equity.pct_change().dropna()
    per_year = _bars_per_year(equity.index)
    std = float(bar_returns.std()) if len(bar_returns) > 1 else 0.0
    sharpe = float(bar_returns.mean()) / std * math.sqrt(per_year) if std > 0 and per_year else None

    return BacktestMetrics(
        trades=len(returns),
        win_rate=float((returns > 0).mean()) if len(returns) else None,
        profit_factor=profit_factor,
        expectancy=float(returns.mean()) if len(returns) else None,
        total_return=float(equity.iloc[-1] - 1) if not equity.empty else 0.0,
        max_drawdown=_max_drawdown(equity),
        sharpe=sharpe,
        exposure=in_position / len(equity) if len(equity) else 0.0,
        buy_hold_return=float(buy_hold.iloc[-1] - 1) if not buy_hold.empty else 0.0,
        buy_hold_max_drawdown=_max_drawdown(buy_hold),
    )


def run_backtest(
    df: pd.DataFrame,
    *,
    strategy: Strategy = DEFAULT_STRATEGY,
    cost_per_side: float = 0.0,
    stop_multiple: float = ATR_STOP_MULTIPLE,
    target_multiple: float = ATR_TARGET_MULTIPLE,
) -> BacktestResult:
    """Simule `strategy` sur les bougies clôturées `df`, enrichies par `add_indicators`.

    `cost_per_side` est une fraction du prix (0.001 = 0,1 %) prélevée à l'entrée et à la sortie.
    Lève ValueError si aucune bougie ne permet d'évaluer la stratégie puis d'entrer en position.
    """
    if cost_per_side < 0 or cost_per_side >= 1:
        raise ValueError("cost_per_side doit être compris dans [0, 1[")
    directions = strategy.directions(df)
    evaluable = np.flatnonzero(directions.notna().to_numpy())
    if not len(evaluable) or evaluable[0] + 1 >= len(df):
        raise ValueError("historique trop court : aucune bougie où la stratégie est évaluable puis exécutable")
    first = int(evaluable[0]) + 1  # première bougie où une entrée est possible

    atr_col = find_column(df, "ATRr_14")
    atr = df[atr_col].to_numpy(dtype=float) if atr_col else np.full(len(df), np.nan)
    signal = directions.fillna(0.0).to_numpy(dtype=float)
    open_, high, low, close = (df[c].to_numpy(dtype=float) for c in ("Open", "High", "Low", "Close"))
    index = df.index

    trades: list[Trade] = []
    equity_values = np.empty(len(df) - first)
    capital = 1.0  # capital hors position, coûts déduits
    side = 0.0  # +1 acheteur, -1 vendeur, 0 sans position
    entry_price = stop = target = 0.0
    entry_bar = 0
    entry_capital = 1.0
    in_position = 0

    def close_position(i: int, price: float, reason: ExitReason) -> None:
        nonlocal capital, side
        gross = side * (price / entry_price - 1)
        capital = entry_capital * (1 + gross) * (1 - cost_per_side)
        trades.append(
            Trade(
                direction="ACHAT" if side > 0 else "VENTE",
                entry_time=pd.Timestamp(index[entry_bar]),
                entry_price=entry_price,
                exit_time=pd.Timestamp(index[i]),
                exit_price=price,
                exit_reason=reason,
                bars_held=i - entry_bar + 1,
                net_return=(1 - cost_per_side) * (1 + gross) * (1 - cost_per_side) - 1,
            )
        )
        side = 0.0

    for i in range(first, len(df)):
        previous = signal[i - 1]  # signal connu à la clôture précédente
        # 1. À l'ouverture : gap au-delà du stop ou de l'objectif, ou signal opposé.
        if side != 0:
            if (side > 0 and open_[i] <= stop) or (side < 0 and open_[i] >= stop):
                close_position(i, open_[i], "stop")
            elif (side > 0 and open_[i] >= target) or (side < 0 and open_[i] <= target):
                close_position(i, open_[i], "objectif")
            elif previous == -side:
                close_position(i, open_[i], "signal opposé")
        # 2. Entrée à l'ouverture si un signal était présent à la clôture précédente.
        if side == 0 and previous != 0 and math.isfinite(atr[i - 1]) and atr[i - 1] > 0:
            side, entry_price, entry_bar = previous, open_[i], i
            entry_capital = capital * (1 - cost_per_side)
            stop = entry_price - side * stop_multiple * atr[i - 1]
            target = entry_price + side * target_multiple * atr[i - 1]
        # Une bougie compte comme exposée si une position est ouverte après son ouverture.
        in_position += side != 0
        # 3. Pendant la bougie : stop prioritaire sur l'objectif.
        if side != 0:
            hit_stop = low[i] <= stop if side > 0 else high[i] >= stop
            hit_target = high[i] >= target if side > 0 else low[i] <= target
            if hit_stop:
                close_position(i, stop, "stop")
            elif hit_target:
                close_position(i, target, "objectif")
        if side != 0 and i == len(df) - 1:
            close_position(i, close[i], "fin des données")
        # Valorisation à la clôture.
        if side != 0:
            equity_values[i - first] = entry_capital * (1 + side * (close[i] / entry_price - 1))
        else:
            equity_values[i - first] = capital

    window = index[first:]
    equity = pd.Series(equity_values, index=window, name="Stratégie")
    buy_hold = pd.Series(close[first:] / open_[first] * (1 - cost_per_side), index=window, name="Achat-conservation")
    buy_hold.iloc[-1] *= 1 - cost_per_side  # sortie à la dernière clôture

    return BacktestResult(
        strategy=strategy.name,
        cost_per_side=cost_per_side,
        start=pd.Timestamp(window[0]),
        end=pd.Timestamp(window[-1]),
        trades=tuple(trades),
        equity=equity,
        buy_hold=buy_hold,
        metrics=_metrics(trades, equity, buy_hold, in_position),
    )


def trades_frame(result: BacktestResult) -> pd.DataFrame:
    """Liste des trades sous forme de tableau, pour l'affichage."""
    rows = [
        {
            "Sens": t.direction,
            "Entrée": t.entry_time,
            "Prix d'entrée": t.entry_price,
            "Sortie": t.exit_time,
            "Prix de sortie": t.exit_price,
            "Motif": t.exit_reason,
            "Bougies": t.bars_held,
            "Rendement net (%)": t.net_return * 100,
        }
        for t in result.trades
    ]
    return pd.DataFrame(rows)


def metrics_row(result: BacktestResult) -> dict[str, float | int | str | None]:
    """Métriques principales d'un backtest, en pourcentages lisibles."""
    m = result.metrics

    def pct(x: float | None) -> float | None:
        return None if x is None else round(x * 100, 2)

    return {
        "Trades": m.trades,
        "Réussite (%)": pct(m.win_rate),
        "Profit factor": None if m.profit_factor is None else round(m.profit_factor, 2),
        "Espérance / trade (%)": pct(m.expectancy),
        "Rendement (%)": pct(m.total_return),
        "Drawdown max (%)": pct(m.max_drawdown),
        "Sharpe": None if m.sharpe is None else round(m.sharpe, 2),
        "Exposition (%)": pct(m.exposure),
        "Achat-conservation (%)": pct(m.buy_hold_return),
        "Drawdown achat-cons. (%)": pct(m.buy_hold_max_drawdown),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Rapport de backtest par actif, en ligne de commande (appelle Yahoo Finance).

    Exemple : python -m trading_analyzer.backtest --interval 1d --category Crypto
    """
    # Imports locaux : le calcul du backtest ne dépend ni du réseau ni de la configuration des actifs.
    from trading_analyzer.config import ASSETS, CALC_PERIOD, COST_PER_SIDE
    from trading_analyzer.data import DataError, fetch_ohlcv
    from trading_analyzer.indicators import add_indicators

    parser = argparse.ArgumentParser(description="Backtest de la stratégie par défaut sur les actifs configurés.")
    parser.add_argument("--interval", default="1d", choices=list(CALC_PERIOD))
    parser.add_argument("--category", choices=list(ASSETS), help="limiter à une catégorie d'actifs")
    parser.add_argument("--cost", type=float, help="coût par ordre en %% (sinon : valeur par catégorie)")
    args = parser.parse_args(argv)

    rows = []
    for category, assets in ASSETS.items():
        if args.category and category != args.category:
            continue
        cost = args.cost / 100 if args.cost is not None else COST_PER_SIDE[category]
        for name, symbol in assets.items():
            row: dict[str, float | int | str | None] = {"Catégorie": category, "Actif": name, "Coût (%)": cost * 100}
            try:
                df = add_indicators(fetch_ohlcv(symbol, args.interval).bars)
                result = run_backtest(df, cost_per_side=cost)
            except (DataError, ValueError) as e:
                row["Erreur"] = str(e)
            else:
                row |= {"Début": f"{result.start:%Y-%m-%d}", **metrics_row(result)}
            rows.append(row)

    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(f"Stratégie : {DEFAULT_STRATEGY.name} · unité {args.interval} · coûts par ordre")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
