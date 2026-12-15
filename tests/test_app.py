"""Tests de l'interface avec AppTest : Yahoo et Ollama sont simulés, aucun appel réseau."""

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import ollama
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.conftest import as_yfinance, make_ohlcv
from trading_analyzer.config import BAR_DURATION, JOURNAL_ENV_VAR
from trading_analyzer.data import yahoo
from trading_analyzer.llm import client as llm_client

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
ANALYSIS_TEXT = "Explication simulée du signal."


class FakeYahoo:
    def __init__(self, empty_for: set[str] | None = None) -> None:
        self.empty_for = empty_for or set()
        self.calls: list[tuple[str, str]] = []

    def __call__(self, symbol: str, *, interval: str, **_: Any) -> pd.DataFrame:
        self.calls.append((symbol, interval))
        if interval in self.empty_for:
            return pd.DataFrame()
        # Bougies terminées dans le passé : toutes sont clôturées.
        freq = BAR_DURATION[interval]
        end = pd.Timestamp("2026-01-02", tz="UTC")
        df = make_ohlcv(400, freq=freq, tz="UTC")
        df.index = pd.date_range(end=end, periods=400, freq=freq)
        return as_yfinance(df, symbol)


class WeekdayYahoo(FakeYahoo):
    """Comme FakeYahoo, sans les week-ends : marché fermé samedi et dimanche."""

    def __call__(self, symbol: str, *, interval: str, **kwargs: Any) -> pd.DataFrame:
        df = super().__call__(symbol, interval=interval, **kwargs)
        return df[df.index.day_of_week < 5]


class FakeOllama:
    """Recopie le signal calculé lu dans le prompt, ou répond `forced_signal` s'il est donné."""

    def __init__(self, error: Exception | None = None, forced_signal: str | None = None) -> None:
        self.error, self.forced_signal = error, forced_signal

    def generate(self, model: str = "", prompt: str = "", *, format: Any = None, options: Any = None) -> dict[str, str]:
        if self.error is not None:
            raise self.error
        match = re.search(r'"signal_calcule": "(\w+)"', prompt)
        assert match is not None
        signal = self.forced_signal or match.group(1)
        return {"response": json.dumps({"signal": signal, "explication": ANALYSIS_TEXT})}


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _run_app(monkeypatch: pytest.MonkeyPatch, yahoo_fake: FakeYahoo, llm: FakeOllama) -> AppTest:
    monkeypatch.setattr(yahoo.yf, "download", yahoo_fake)
    monkeypatch.setattr(llm_client, "default_client", lambda: llm)
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _click_analyze(at: AppTest) -> None:
    at.button[0].click().run()
    assert not at.exception


def test_multi_timeframe_creates_three_tabs(monkeypatch: pytest.MonkeyPatch) -> None:
    yahoo_fake = FakeYahoo()
    at = _run_app(monkeypatch, yahoo_fake, FakeOllama())
    _click_analyze(at)

    assert [t.label for t in at.tabs] == ["Analyse 1d", "Analyse 4h", "Analyse 15m"]
    assert any(ANALYSIS_TEXT in m.value for m in at.markdown)
    assert sum("Signal calculé" in h.value for h in at.subheader) == 3
    assert any("Synthèse multi-timeframe" in h.value for h in at.subheader)
    assert [i for _, i in yahoo_fake.calls] == ["1d", "4h", "15m"]


def test_results_survive_a_widget_change(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama())
    _click_analyze(at)
    first_asset = at.selectbox[1].value

    at.selectbox[1].set_value(at.selectbox[1].options[1]).run()

    assert not at.exception
    assert len(at.tabs) == 3, "les résultats doivent rester affichés après une interaction"
    assert any(f"Résultats affichés pour **{first_asset}**" in i.value for i in at.info)


def test_data_cache_avoids_second_download(monkeypatch: pytest.MonkeyPatch) -> None:
    yahoo_fake = FakeYahoo()
    at = _run_app(monkeypatch, yahoo_fake, FakeOllama())
    _click_analyze(at)
    _click_analyze(at)
    assert len(yahoo_fake.calls) == 3


def test_data_error_is_displayed(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, FakeYahoo(empty_for={"4h"}), FakeOllama())
    _click_analyze(at)

    assert len(at.tabs) == 3
    assert any("Données indisponibles pour 4h" in e.value for e in at.error)


def test_llm_error_is_a_warning_not_an_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ollama.ResponseError("model requires more system memory")
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama(error=error))
    _click_analyze(at)

    assert any("Explication IA indisponible" in w.value for w in at.warning)
    assert sum("Signal calculé" in h.value for h in at.subheader) == 3, "le signal reste affiché sans LLM"
    assert not any(ANALYSIS_TEXT in m.value for m in at.markdown)
    assert not any("more system memory" in m.value for m in at.markdown)


def test_llm_contradicting_the_signal_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    # Les bougies simulées ne produisent jamais un signal égal à « INCONNU ».
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama(forced_signal="INCONNU"))
    _click_analyze(at)

    assert any("Réponse du modèle rejetée" in w.value for w in at.warning)
    assert not any(ANALYSIS_TEXT in m.value for m in at.markdown)


def test_single_timeframe_has_no_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama())
    at.radio[0].set_value(at.radio[0].options[1]).run()
    _click_analyze(at)

    assert len(at.tabs) == 1
    assert not any("Synthèse multi-timeframe" in h.value for h in at.subheader)


def test_backtest_is_displayed_for_each_timeframe(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama())
    _click_analyze(at)

    assert sum("Backtest de la stratégie" in h.value for h in at.subheader) == 3
    assert any(m.label == "Profit factor" for m in at.metric)
    assert any(m.label == "Achat-conservation" for m in at.metric)


def test_each_timeframe_is_recorded_in_the_journal(monkeypatch: pytest.MonkeyPatch, _isolated_journal: Path) -> None:
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama())
    _click_analyze(at)

    with closing(sqlite3.connect(_isolated_journal)) as conn:
        query = "SELECT interval, run_id, llm_source, llm_raw_response FROM analyses ORDER BY id"
        rows = conn.execute(query).fetchall()
    assert [r[0] for r in rows] == ["1d", "4h", "15m"]
    assert len({r[1] for r in rows}) == 1, "un même clic partage un identifiant d'analyse"
    assert all(r[2] == "llm" and json.loads(r[3])["explication"] == ANALYSIS_TEXT for r in rows)
    assert not any("non enregistrée dans le journal" in w.value for w in at.warning)


def test_journal_failure_is_a_warning_not_a_crash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    blocker = tmp_path / "fichier"
    blocker.write_text("")
    # Le dossier parent du journal est un fichier : l'écriture échoue.
    monkeypatch.setenv(JOURNAL_ENV_VAR, str(blocker / "journal.sqlite3"))
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama())
    _click_analyze(at)

    assert sum("Signal calculé" in h.value for h in at.subheader) == 3
    assert any("non enregistrée dans le journal" in w.value for w in at.warning)


def _chart_specs(at: AppTest) -> list[dict[str, Any]]:
    return [json.loads(el.proto.spec) for el in at.get("plotly_chart")]


def test_chart_plots_volume_rsi_and_macd(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama())
    _click_analyze(at)

    spec = _chart_specs(at)[0]
    names = {trace.get("name") for trace in spec["data"]}
    assert {"Prix", "Volume", "RSI", "MACD", "Signal MACD", "Histogramme MACD"} <= names
    # Marché continu : aucune période masquée.
    assert not spec["layout"]["xaxis"].get("rangebreaks")


def test_chart_hides_closed_market_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, WeekdayYahoo(), FakeOllama())
    _click_analyze(at)

    daily = _chart_specs(at)[0]  # premier onglet : 1d
    breaks = daily["layout"]["xaxis"]["rangebreaks"]
    assert breaks, "les week-ends doivent être masqués"
    start, end = (pd.Timestamp(b) for b in breaks[0]["bounds"])
    assert start.day_of_week == 5 and end.day_of_week == 0


def test_chart_without_volume_has_no_volume_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoVolumeYahoo(FakeYahoo):
        def __call__(self, symbol: str, *, interval: str, **kwargs: Any) -> pd.DataFrame:
            df = super().__call__(symbol, interval=interval, **kwargs)
            df[("Volume", symbol)] = 0
            return df

    at = _run_app(monkeypatch, NoVolumeYahoo(), FakeOllama())
    _click_analyze(at)

    spec = _chart_specs(at)[0]
    assert "Volume" not in {trace.get("name") for trace in spec["data"]}
    assert "Volume" not in {a.get("text") for a in spec["layout"]["annotations"]}


def test_walk_forward_is_optional_and_displayed(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, FakeYahoo(), FakeOllama())
    _click_analyze(at)
    assert not any("walk-forward" in h.value for h in at.subheader)

    at.toggle[0].set_value(True).run()
    _click_analyze(at)
    assert sum("Validation walk-forward" in h.value for h in at.subheader) == 3
    assert any(m.label == "Trades (test)" for m in at.metric)
