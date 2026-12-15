"""Appel du LLM local (Ollama) pour expliquer un signal déjà calculé (audit B-05, A12)."""

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx
import ollama
from pydantic import BaseModel, Field, ValidationError

from trading_analyzer.config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_SEED, OLLAMA_TIMEOUT
from trading_analyzer.llm.prompts import build_prompt, fallback_explanation
from trading_analyzer.signals import Signal

logger = logging.getLogger(__name__)

# ResponseError : modèle absent, mémoire insuffisante… ; ConnectionError / httpx : serveur
# injoignable ou délai dépassé (httpx.TimeoutException hérite de httpx.HTTPError).
LLM_ERRORS: tuple[type[Exception], ...] = (
    ollama.ResponseError,
    ollama.RequestError,
    ConnectionError,
    httpx.HTTPError,
)

# Sortie reproductible : même entrée, même texte.
GENERATION_OPTIONS: dict[str, Any] = {"temperature": 0, "seed": OLLAMA_SEED}


class LLMUnavailableError(Exception):
    """Le LLM n'a pas pu répondre (serveur arrêté, modèle absent, mémoire insuffisante…)."""


class LLMExplanation(BaseModel):
    """Schéma JSON imposé au LLM via le paramètre `format` d'Ollama."""

    signal: Literal["ACHAT", "VENTE", "ATTENTE"]
    explication: str = Field(min_length=1)


@dataclass(frozen=True)
class Explanation:
    """Texte affiché sous le signal, et son origine."""

    text: str
    source: Literal["llm", "gabarit"]
    rejection: str | None = None
    """Raison du rejet de la réponse du LLM quand le texte vient du gabarit."""
    raw: str | None = None
    """Réponse brute du modèle, conservée pour le journal (audit A15)."""


class LLMClient(Protocol):
    """Sous-ensemble de `ollama.Client` utilisé ici ; permet de simuler le LLM dans les tests."""

    def generate(self, model: str = ..., prompt: str = ..., *, format: Any = ..., options: Any = ...) -> Any: ...


def default_client() -> LLMClient:
    """Client Ollama avec délai maximal, pour ne jamais bloquer l'interface indéfiniment."""
    return ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT)


def _validate(raw: str, signal: Signal) -> tuple[LLMExplanation | None, str | None]:
    """Valide la réponse brute : JSON conforme au schéma et signal identique au signal calculé."""
    try:
        parsed = LLMExplanation.model_validate_json(raw)
    except ValidationError as e:
        return None, f"réponse non conforme au schéma JSON ({e.error_count()} erreur(s))"
    if parsed.signal != signal.direction:
        return None, f"le modèle a répondu {parsed.signal} au lieu du signal calculé {signal.direction}"
    return parsed, None


def explain_signal(
    facts: dict[str, Any],
    signal: Signal,
    *,
    client: LLMClient | None = None,
    model: str = OLLAMA_MODEL,
) -> Explanation:
    """Demande au LLM d'expliquer `signal` à partir de `facts`.

    - Lève LLMUnavailableError si Ollama ne répond pas : l'appelant affiche un avertissement,
      jamais l'erreur comme une analyse.
    - Si la réponse est invalide ou contredit le signal calculé, elle est rejetée et
      remplacée par un texte généré par gabarit (`source="gabarit"`, avec la raison du rejet).
    """
    prompt = build_prompt(facts)
    llm = client if client is not None else default_client()
    interval = facts.get("unite_de_temps", "?")
    try:
        response = llm.generate(
            model=model, prompt=prompt, format=LLMExplanation.model_json_schema(), options=GENERATION_OPTIONS
        )
    except LLM_ERRORS as e:
        logger.warning("LLM indisponible (%s, %s) : %s", model, interval, e)
        raise LLMUnavailableError(str(e)) from e

    # GenerateResponse se lit comme un dictionnaire, tout comme les réponses simulées des tests.
    raw = str(response["response"] or "").strip()
    if not raw:
        raise LLMUnavailableError(f"réponse vide du modèle '{model}'")

    # Traçabilité : entrée, réponse et modèle sont aussi conservés dans le journal SQLite (A15).
    logger.info(
        "LLM %s, %s : faits=%s réponse=%s", model, interval, json.dumps(facts, ensure_ascii=False, default=str), raw
    )
    parsed, rejection = _validate(raw, signal)
    if parsed is None:
        logger.warning("Réponse du LLM rejetée (%s, %s) : %s", model, interval, rejection)
        return Explanation(fallback_explanation(signal), "gabarit", rejection, raw)
    return Explanation(parsed.explication.strip(), "llm", raw=raw)
