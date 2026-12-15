import json
from typing import Any

import httpx
import ollama
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from trading_analyzer.indicators import add_indicators
from trading_analyzer.llm import (
    LLMUnavailableError,
    build_facts,
    build_prompt,
    explain_signal,
    fallback_explanation,
)
from trading_analyzer.signals import Condition, RiskLevels, Signal, evaluate_signal

SIGNAL = Signal(
    "test",
    "ACHAT",
    pd.Timestamp("2026-01-02", tz="UTC"),
    110.0,
    conditions=(Condition("Clôture au-dessus de l'EMA 200", True), Condition("RSI entre 50 et 70", True)),
    risk=RiskLevels(entry=110.0, stop=107.0, target=116.0, atr=2.0),
)
FACTS = {"unite_de_temps": "1d", "signal_calcule": "ACHAT"}


class FakeClient:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response, self.error = response, error
        self.calls: list[dict[str, Any]] = []

    def generate(self, model: str = "", prompt: str = "", *, format: Any = None, options: Any = None) -> Any:
        self.calls.append({"model": model, "prompt": prompt, "format": format, "options": options})
        if self.error is not None:
            raise self.error
        return self.response


def _json(signal: str, text: str = "Tendance haussière confirmée.") -> dict[str, str]:
    return {"response": json.dumps({"signal": signal, "explication": text})}


# --- faits et prompt ---------------------------------------------------------


def _facts(df: pd.DataFrame) -> dict[str, Any]:
    enriched = add_indicators(df)
    return build_facts(enriched, evaluate_signal(enriched), asset_name="Apple (US)", symbol="AAPL", interval="1d")


def test_facts_contain_asset_date_signal_and_history(ohlcv: pd.DataFrame) -> None:
    facts = _facts(ohlcv)
    assert facts["actif"] == "Apple (US)"
    assert facts["symbole"] == "AAPL"
    assert facts["unite_de_temps"] == "1d"
    assert facts["bougie_cloturee"] == ohlcv.index[-1].isoformat()
    assert facts["signal_calcule"] in ("ACHAT", "VENTE", "ATTENTE")
    assert len(facts["clotures_recentes"]) == 10
    assert {"EMA 200", "ATR 14", "MACD Histogramme"} <= facts["indicateurs"].keys()
    assert facts["indicateurs_indisponibles"] == []


def test_facts_have_no_nan_and_flag_missing_indicators() -> None:
    facts = _facts(make_ohlcv(60))
    dumped = json.dumps(facts, ensure_ascii=False)
    assert "NaN" not in dumped and "nan" not in dumped.lower()
    assert "EMA 200" in facts["indicateurs_indisponibles"]
    assert "EMA 200" not in facts["indicateurs"]


def test_facts_include_risk_levels() -> None:
    facts = build_facts(make_ohlcv(5), SIGNAL, asset_name="X", symbol="X", interval="1d")
    assert facts["niveaux"] == {"stop": 107.0, "objectif": 116.0, "ratio_gain_risque": 2.0}


def test_prompt_embeds_facts_and_forbids_bollinger_support() -> None:
    facts = _facts(make_ohlcv(300))
    prompt = build_prompt(facts)
    assert '"symbole": "AAPL"' in prompt
    assert f'"signal_calcule": "{facts["signal_calcule"]}"' in prompt
    assert "ne les présente pas comme des supports" in prompt
    assert "Ne mentionne pas que tu es une IA" not in prompt


def test_fallback_explanation_lists_rules_and_levels() -> None:
    text = fallback_explanation(SIGNAL)
    assert "ACHAT" in text and "Clôture au-dessus de l'EMA 200" in text
    assert "107.00000" in text and "116.00000" in text


# --- appel du LLM ------------------------------------------------------------


def test_valid_response_is_used_and_call_is_deterministic() -> None:
    client = FakeClient(_json("ACHAT", "  Tendance haussière confirmée.  "))
    explanation = explain_signal(FACTS, SIGNAL, client=client)
    assert explanation.source == "llm"
    assert explanation.text == "Tendance haussière confirmée."
    call = client.calls[0]
    assert call["options"]["temperature"] == 0
    assert "seed" in call["options"]
    assert call["format"]["properties"]["signal"]["enum"] == ["ACHAT", "VENTE", "ATTENTE"]


def test_signal_mismatch_is_rejected_for_template() -> None:
    explanation = explain_signal(FACTS, SIGNAL, client=FakeClient(_json("VENTE")))
    assert explanation.source == "gabarit"
    assert explanation.rejection is not None and "VENTE" in explanation.rejection
    assert explanation.text == fallback_explanation(SIGNAL)


@pytest.mark.parametrize(
    "raw",
    ["Signal : ACHAT, tendance haussière.", '{"signal": "ACHAT"}', '{"signal": "PEUT-ÊTRE", "explication": "x"}'],
)
def test_invalid_json_falls_back_to_template(raw: str) -> None:
    explanation = explain_signal(FACTS, SIGNAL, client=FakeClient({"response": raw}))
    assert explanation.source == "gabarit"
    assert explanation.rejection is not None and "schéma" in explanation.rejection


@pytest.mark.parametrize(
    "error",
    [
        ollama.ResponseError("model requires more system memory"),
        ollama.RequestError("bad request"),
        ConnectionError("Failed to connect to Ollama"),
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("timeout"),
    ],
)
def test_llm_errors_become_llm_unavailable(error: Exception) -> None:
    with pytest.raises(LLMUnavailableError):
        explain_signal(FACTS, SIGNAL, client=FakeClient(error=error))


@pytest.mark.parametrize("response", [{"response": ""}, {"response": "   "}, {"response": None}])
def test_empty_response_is_an_error_not_an_analysis(response: dict[str, Any]) -> None:
    with pytest.raises(LLMUnavailableError, match="vide"):
        explain_signal(FACTS, SIGNAL, client=FakeClient(response))
