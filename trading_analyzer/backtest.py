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

La validation walk-forward (`walk_forward`) découpe l'historique en fenêtres glissantes :
les multiples ATR du stop et de l'objectif sont choisis sur une fenêtre d'apprentissage,
puis évalués sur la fenêtre suivante, jamais vue. Les fenêtres de test, mises bout à bout,
forment le résultat hors échantillon.

Aucune fonction de ce module n'appelle Streamlit.
"""

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from trading_analyzer.config import (
    ATR_STOP_MULTIPLE,
    ATR_TARGET_MULTIPLE,
    WALK_FORWARD_FOLDS,
    WALK_FORWARD_MIN_TEST_BARS,
    WALK_FORWARD_STOP_GRID,
    WALK_FORWARD_TARGET_GRID,
    WALK_FORWARD_TRAIN_RATIO,
)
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


@dataclass(frozen=True)
class WalkForwardFold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    stop_multiple: float
    """Multiple ATR du stop retenu sur la fenêtre d'apprentissage."""
    target_multiple: float
    train: BacktestMetrics
    """Métriques en échantillon, avec les paramètres retenus (optimistes par construction)."""
    test: BacktestMetrics
    """Métriques hors échantillon, sur la fenêtre de test."""


@dataclass(frozen=True)
class WalkForwardResult:
    strategy: str
    cost_per_side: float
    anchored: bool
    folds: tuple[WalkForwardFold, ...]
    trades: tuple[Trade, ...]
    """Trades des seules fenêtres de test."""
    equity: pd.Series
    """Capital hors échantillon (base 1), fenêtres de test enchaînées."""
    buy_hold: pd.Series
    """Achat-conservation sur les mêmes fenêtres de test, enchaînées."""
    metrics: BacktestMetrics
    """Métriques hors échantillon, sur l'ensemble des fenêtres de test."""

    @property
    def positive_folds(self) -> int:
        return sum(f.test.total_return > 0 for f in self.folds)


def _rank(metrics: BacktestMetrics) -> float:
    """Critère d'optimisation en échantillon : le Sharpe (absent = le pire)."""
    return -math.inf if metrics.sharpe is None else metrics.sharpe


def _chain(parts: Sequence[pd.Series]) -> pd.Series:
    """Enchaîne des courbes de capital en base 1 : chacune repart du capital final de la précédente."""
    out, level = [], 1.0
    for part in parts:
        out.append(part * level)
        level *= float(part.iloc[-1])
    return pd.concat(out)


def walk_forward(
    df: pd.DataFrame,
    *,
    strategy: Strategy = DEFAULT_STRATEGY,
    cost_per_side: float = 0.0,
    folds: int = WALK_FORWARD_FOLDS,
    train_ratio: int = WALK_FORWARD_TRAIN_RATIO,
    anchored: bool = False,
    stop_grid: Sequence[float] = WALK_FORWARD_STOP_GRID,
    target_grid: Sequence[float] = WALK_FORWARD_TARGET_GRID,
    min_test_bars: int = WALK_FORWARD_MIN_TEST_BARS,
) -> WalkForwardResult:
    """Validation walk-forward de `strategy` sur les bougies clôturées `df`, enrichies par `add_indicators`.

    Les bougies où une entrée est possible sont découpées en `folds + train_ratio` blocs de
    même longueur. La fenêtre k apprend sur `train_ratio` blocs (glissants, ou depuis le
    début si `anchored`) et teste sur le bloc suivant ; la dernière fenêtre de test s'étend
    jusqu'à la fin des données. Sur l'apprentissage, chaque couple (stop, objectif) de la
    grille est backtesté et le meilleur Sharpe est retenu (en cas d'égalité, le premier de
    la grille). Les indicateurs étant causaux, chaque fenêtre ne voit que des données passées ;
    une position encore ouverte à la fin d'une fenêtre est soldée à sa dernière clôture.

    Lève ValueError si l'historique ne permet pas `folds` fenêtres de test d'au moins
    `min_test_bars` bougies.
    """
    if folds < 1 or train_ratio < 1:
        raise ValueError("folds et train_ratio doivent valoir au moins 1")
    if not stop_grid or not target_grid:
        raise ValueError("les grilles de stop et d'objectif ne doivent pas être vides")
    evaluable = np.flatnonzero(strategy.directions(df).notna().to_numpy())
    if not len(evaluable):
        raise ValueError("historique trop court : la stratégie n'est évaluable sur aucune bougie")
    first = int(evaluable[0]) + 1  # première bougie où une entrée est possible
    block = (len(df) - first) // (folds + train_ratio)
    if block < min_test_bars:
        raise ValueError(
            f"historique trop court pour {folds} fenêtres de test d'au moins {min_test_bars} bougies "
            f"({len(df) - first} bougies exploitables)"
        )

    def segment(begin: int, end: int, stop: float, target: float) -> BacktestResult:
        # La bougie begin-1 fournit le signal qui permet une entrée dès l'ouverture de begin.
        return run_backtest(
            df.iloc[begin - 1 : end], strategy=strategy, cost_per_side=cost_per_side,
            stop_multiple=stop, target_multiple=target,
        )

    fold_results: list[WalkForwardFold] = []
    tests: list[BacktestResult] = []
    for k in range(folds):
        test_begin = first + (train_ratio + k) * block
        test_end = len(df) if k == folds - 1 else test_begin + block
        train_begin = first if anchored else first + k * block
        candidates = [
            ((stop, target), segment(train_begin, test_begin, stop, target))
            for stop in stop_grid
            for target in target_grid
        ]
        (stop, target), best = max(candidates, key=lambda c: _rank(c[1].metrics))
        test = segment(test_begin, test_end, stop, target)
        tests.append(test)
        fold_results.append(
            WalkForwardFold(
                train_start=pd.Timestamp(df.index[train_begin]),
                train_end=pd.Timestamp(df.index[test_begin - 1]),
                test_start=test.start,
                test_end=test.end,
                stop_multiple=stop,
                target_multiple=target,
                train=best.metrics,
                test=test.metrics,
            )
        )

    trades = tuple(t for r in tests for t in r.trades)
    equity = _chain([r.equity for r in tests]).rename("Stratégie (hors échantillon)")
    buy_hold = _chain([r.buy_hold for r in tests]).rename("Achat-conservation")
    in_position = sum(round(r.metrics.exposure * len(r.equity)) for r in tests)
    return WalkForwardResult(
        strategy=strategy.name,
        cost_per_side=cost_per_side,
        anchored=anchored,
        folds=tuple(fold_results),
        trades=trades,
        equity=equity,
        buy_hold=buy_hold,
        metrics=_metrics(trades, equity, buy_hold, in_position),
    )


def has_out_of_sample_edge(result: WalkForwardResult) -> bool:
    """Critère d'entrée de la phase 4 de l'audit : avantage hors échantillon, coûts inclus.

    Il faut à la fois au moins `MIN_TRADES_FOR_STATS` trades hors échantillon, une espérance
    par trade positive, un profit factor supérieur à 1, un rendement cumulé positif (une
    espérance moyenne positive peut coexister avec une perte une fois les trades capitalisés),
    et une majorité stricte de fenêtres de test gagnantes (l'avantage ne doit pas tenir à une
    seule période). Battre l'achat-conservation n'est pas exigé, mais il est affiché à côté.
    """
    m = result.metrics
    return (
        m.trades >= MIN_TRADES_FOR_STATS
        and m.expectancy is not None
        and m.expectancy > 0
        and m.profit_factor is not None
        and m.profit_factor > 1
        and m.total_return > 0
        and result.positive_folds * 2 > len(result.folds)
    )


def folds_frame(result: WalkForwardResult) -> pd.DataFrame:
    """Une ligne par fenêtre : période, paramètres retenus, Sharpe en et hors échantillon."""

    def pct(x: float | None) -> float | None:
        return None if x is None else round(x * 100, 2)

    def num(x: float | None) -> float | None:
        return None if x is None else round(x, 2)

    return pd.DataFrame(
        [
            {
                "Apprentissage": f"{f.train_start:%Y-%m-%d} → {f.train_end:%Y-%m-%d}",
                "Test": f"{f.test_start:%Y-%m-%d} → {f.test_end:%Y-%m-%d}",
                "Stop (ATR)": f.stop_multiple,
                "Objectif (ATR)": f.target_multiple,
                "Sharpe appr.": num(f.train.sharpe),
                "Sharpe test": num(f.test.sharpe),
                "Trades test": f.test.trades,
                "Rendement test (%)": pct(f.test.total_return),
                "Achat-cons. test (%)": pct(f.test.buy_hold_return),
            }
            for f in result.folds
        ]
    )


def trades_frame(result: BacktestResult | WalkForwardResult) -> pd.DataFrame:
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


def metrics_row(result: BacktestResult | WalkForwardResult) -> dict[str, float | int | str | None]:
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
    parser.add_argument(
        "--walk-forward", action="store_true",
        help="validation walk-forward : métriques hors échantillon seulement",
    )
    parser.add_argument("--anchored", action="store_true", help="walk-forward ancré (apprentissage depuis le début)")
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
                if args.walk_forward:
                    wf = walk_forward(df, cost_per_side=cost, anchored=args.anchored)
                    row |= {
                        "Début test": f"{wf.folds[0].test_start:%Y-%m-%d}",
                        **metrics_row(wf),
                        "Fenêtres +": f"{wf.positive_folds}/{len(wf.folds)}",
                        "Avantage": "oui" if has_out_of_sample_edge(wf) else "non",
                    }
                else:
                    result = run_backtest(df, cost_per_side=cost)
                    row |= {"Début": f"{result.start:%Y-%m-%d}", **metrics_row(result)}
            except (DataError, ValueError) as e:
                row["Erreur"] = str(e)
            rows.append(row)

    with pd.option_context("display.max_columns", None, "display.width", 250):
        mode = " · walk-forward hors échantillon" + (" ancré" if args.anchored else "") if args.walk_forward else ""
        print(f"Stratégie : {DEFAULT_STRATEGY.name} · unité {args.interval} · coûts par ordre{mode}")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
