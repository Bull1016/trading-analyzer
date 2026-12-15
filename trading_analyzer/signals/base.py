"""Types communs des signaux : un signal est une fonction déterministe des bougies clôturées."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

import pandas as pd

Direction = Literal["ACHAT", "VENTE", "ATTENTE"]
DIRECTIONS: tuple[Direction, ...] = ("ACHAT", "VENTE", "ATTENTE")


@dataclass(frozen=True)
class Condition:
    """Une règle de la stratégie et son résultat sur la dernière bougie clôturée."""

    label: str
    met: bool


@dataclass(frozen=True)
class RiskLevels:
    """Stop et objectif dérivés de l'ATR (audit A13). Prix exprimés dans la devise de l'actif."""

    entry: float
    """Clôture de la dernière bougie clôturée, prise comme prix de référence."""
    stop: float
    target: float
    atr: float

    @property
    def risk_reward(self) -> float:
        """Ratio gain potentiel / perte potentielle (hors coûts de transaction)."""
        return abs(self.target - self.entry) / abs(self.entry - self.stop)


@dataclass(frozen=True)
class Signal:
    """Résultat d'une stratégie : direction, justifications et niveaux de risque."""

    strategy: str
    direction: Direction
    as_of: pd.Timestamp
    """Horodatage de la bougie clôturée sur laquelle le signal est calculé."""
    close: float
    conditions: tuple[Condition, ...] = ()
    """Règles évaluées, dans l'ordre de la stratégie."""
    risk: RiskLevels | None = None
    """Stop et objectif ; absents pour ATTENTE ou si l'ATR est indisponible."""
    missing: tuple[str, ...] = field(default=())
    """Indicateurs indisponibles : leur absence force ATTENTE."""


class Strategy(Protocol):
    """Une stratégie transforme des bougies enrichies d'indicateurs en signal."""

    name: str

    def evaluate(self, df: pd.DataFrame) -> Signal:
        """Signal détaillé sur la dernière bougie de `df`."""
        ...

    def directions(self, df: pd.DataFrame) -> pd.Series:
        """Direction sur chaque bougie, avec les seules données ≤ t (pour le backtest).

        Valeurs : 1.0 (ACHAT), -1.0 (VENTE), 0.0 (ATTENTE), NaN (indicateurs indisponibles).
        Doit coïncider avec `evaluate` appliqué à chaque préfixe de `df`.
        """
        ...
