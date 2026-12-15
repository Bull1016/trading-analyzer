"""Explication des signaux par un LLM local."""

from trading_analyzer.llm.client import (
    Explanation,
    LLMClient,
    LLMExplanation,
    LLMUnavailableError,
    explain_signal,
)
from trading_analyzer.llm.prompts import build_facts, build_prompt, fallback_explanation

__all__ = [
    "Explanation",
    "LLMClient",
    "LLMExplanation",
    "LLMUnavailableError",
    "build_facts",
    "build_prompt",
    "explain_signal",
    "fallback_explanation",
]
