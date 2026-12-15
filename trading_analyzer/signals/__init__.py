"""Signaux déterministes calculés en Python : le LLM les explique, il ne les décide pas."""

from trading_analyzer.signals.base import DIRECTIONS, Condition, Direction, RiskLevels, Signal, Strategy
from trading_analyzer.signals.mtf import MultiTimeframeSynthesis, synthesize
from trading_analyzer.signals.trend_rsi import (
    DEFAULT_STRATEGY,
    TrendMomentumStrategy,
    evaluate_signal,
    risk_levels,
)

__all__ = [
    "DEFAULT_STRATEGY",
    "DIRECTIONS",
    "Condition",
    "Direction",
    "MultiTimeframeSynthesis",
    "RiskLevels",
    "Signal",
    "Strategy",
    "TrendMomentumStrategy",
    "evaluate_signal",
    "risk_levels",
    "synthesize",
]
