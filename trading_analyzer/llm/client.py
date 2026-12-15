"""Appel du LLM local (Ollama)."""

import logging
from typing import Any, Protocol

import httpx
import ollama

from trading_analyzer.config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TIMEOUT
from trading_analyzer.llm.prompts import build_prompt

logger = logging.getLogger(__name__)

# ResponseError : modèle absent, mémoire insuffisante… ; ConnectionError / httpx : serveur
# injoignable ou délai dépassé (httpx.TimeoutException hérite de httpx.HTTPError).
LLM_ERRORS: tuple[type[Exception], ...] = (
    ollama.ResponseError,
    ollama.RequestError,
    ConnectionError,
    httpx.HTTPError,
)


class LLMUnavailableError(Exception):
    """Le LLM n'a pas pu produire d'analyse (serveur arrêté, modèle absent, mémoire insuffisante…)."""


class LLMClient(Protocol):
    """Sous-ensemble de `ollama.Client` utilisé ici ; permet de simuler le LLM dans les tests."""

    def generate(self, model: str = ..., prompt: str = ...) -> Any: ...


def default_client() -> LLMClient:
    """Client Ollama avec délai maximal, pour ne jamais bloquer l'interface indéfiniment."""
    return ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT)


def generate_ai_analysis(
    data_summary: str,
    timeframe_label: str,
    *,
    client: LLMClient | None = None,
    model: str = OLLAMA_MODEL,
) -> str:
    """Génère l'analyse via Ollama.

    Lève LLMUnavailableError si Ollama ne répond pas : l'appelant doit alors
    afficher un avertissement, jamais présenter l'erreur comme une analyse.
    """
    prompt = build_prompt(data_summary, timeframe_label)
    llm = client if client is not None else default_client()
    try:
        response = llm.generate(model=model, prompt=prompt)
    except LLM_ERRORS as e:
        logger.warning("LLM indisponible (%s, %s) : %s", model, timeframe_label, e)
        raise LLMUnavailableError(str(e)) from e
    # GenerateResponse se lit comme un dictionnaire, tout comme les réponses simulées des tests.
    text = str(response["response"] or "").strip()
    if not text:
        raise LLMUnavailableError(f"réponse vide du modèle '{model}'")
    return text
