from typing import Any

import httpx
import ollama
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from trading_analyzer.indicators import add_indicators
from trading_analyzer.llm import LLMUnavailableError, build_data_summary, build_prompt, generate_ai_analysis


class FakeClient:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response, self.error = response, error
        self.prompts: list[str] = []

    def generate(self, model: str = "", prompt: str = "") -> Any:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


# --- résumé et prompt --------------------------------------------------------


def test_summary_contains_timestamp_and_no_nan(ohlcv: pd.DataFrame) -> None:
    summary = build_data_summary(add_indicators(ohlcv))
    assert ohlcv.index[-1].isoformat() in summary
    assert "nan" not in summary.lower()
    assert "EMA 200" in summary
    assert "indisponibles" not in summary


def test_summary_flags_missing_indicators() -> None:
    summary = build_data_summary(add_indicators(make_ohlcv(60)))
    assert "Indicateurs indisponibles" in summary
    assert "EMA 200" in summary.split("Indicateurs indisponibles")[1]
    assert "nan" not in summary.lower()


def test_summary_with_single_bar_does_not_crash() -> None:
    summary = build_data_summary(make_ohlcv(1))
    assert "Clôture" in summary
    assert "Variation" not in summary


def test_prompt_contains_timeframe_and_summary() -> None:
    prompt = build_prompt("- Clôture : 1.00000\n", "4h")
    assert "timeframe 4h" in prompt
    assert "- Clôture : 1.00000" in prompt


# --- appel du LLM ------------------------------------------------------------


def test_generate_returns_text() -> None:
    client = FakeClient({"response": "  Tendance haussière. Signal : ATTENTE  "})
    assert generate_ai_analysis("- Clôture : 1\n", "1d", client=client) == "Tendance haussière. Signal : ATTENTE"
    assert "- Clôture : 1" in client.prompts[0]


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
        generate_ai_analysis("x", "1d", client=FakeClient(error=error))


@pytest.mark.parametrize("response", [{"response": ""}, {"response": "   "}, {"response": None}])
def test_empty_response_is_an_error_not_an_analysis(response: dict[str, Any]) -> None:
    with pytest.raises(LLMUnavailableError, match="vide"):
        generate_ai_analysis("x", "1d", client=FakeClient(response))
