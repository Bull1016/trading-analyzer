"""Synthèse multi-timeframe déterministe (audit B-06).

- Le biais vient de l'unité de temps la plus longue.
- Les unités plus courtes ne servent qu'à confirmer ou retarder l'entrée.
- Une divergence entre unités est signalée explicitement comme un conflit.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from trading_analyzer.signals.base import Direction, Signal

Status = Literal["confluence", "conflit", "non confirmé", "sans biais", "incomplet"]


@dataclass(frozen=True)
class MultiTimeframeSynthesis:
    direction: Direction
    """Signal retenu : ACHAT ou VENTE seulement si toutes les unités concordent."""
    bias: Direction | None
    """Direction de l'unité la plus longue ; None si elle est indisponible."""
    status: Status
    explanation: str


def synthesize(signals: Mapping[str, Signal], timeframes: Sequence[str]) -> MultiTimeframeSynthesis:
    """Combine les signaux de `timeframes`, ordonnés de l'unité la plus longue à la plus courte."""
    if not timeframes:
        raise ValueError("aucune unité de temps à synthétiser")
    absent = [tf for tf in timeframes if tf not in signals]
    higher = timeframes[0]
    bias = signals[higher].direction if higher in signals else None
    if absent:
        return MultiTimeframeSynthesis(
            "ATTENTE", bias, "incomplet", f"Signal indisponible pour {', '.join(absent)} : aucune synthèse possible."
        )

    if bias is None or bias == "ATTENTE":
        return MultiTimeframeSynthesis(
            "ATTENTE", bias, "sans biais", f"Aucun biais directionnel sur l'unité de fond ({higher})."
        )

    lower = list(timeframes[1:])
    opposite = "VENTE" if bias == "ACHAT" else "ACHAT"
    conflicting = [tf for tf in lower if signals[tf].direction == opposite]
    if conflicting:
        return MultiTimeframeSynthesis(
            "ATTENTE",
            bias,
            "conflit",
            f"Conflit : biais {bias} en {higher}, mais {opposite} en {', '.join(conflicting)}.",
        )

    pending = [tf for tf in lower if signals[tf].direction != bias]
    if pending:
        return MultiTimeframeSynthesis(
            "ATTENTE",
            bias,
            "non confirmé",
            f"Biais {bias} en {higher}, entrée non confirmée en {', '.join(pending)} : attendre.",
        )

    return MultiTimeframeSynthesis(
        bias, bias, "confluence", f"Confluence : {bias} sur toutes les unités ({', '.join(timeframes)})."
    )
