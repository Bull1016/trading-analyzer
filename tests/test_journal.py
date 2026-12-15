"""Tests du journal SQLite : enregistrement, relecture, ajout seul."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from trading_analyzer import journal
from trading_analyzer.signals import Condition, RiskLevels, Signal

AS_OF = pd.Timestamp("2026-01-02", tz="UTC")
SIGNAL = Signal(
    strategy="Test",
    direction="ACHAT",
    as_of=AS_OF,
    close=110.0,
    conditions=(Condition("Clôture au-dessus de l'EMA 200", True),),
    risk=RiskLevels(entry=110.0, stop=107.0, target=116.0, atr=2.0),
)


def _entry(**overrides: object) -> journal.JournalEntry:
    values: dict[str, object] = {
        "run_id": "run-1", "asset_name": "Bitcoin", "symbol": "BTC-USD", "interval": "1d", "signal": SIGNAL,
        "facts": {"signal_calcule": "ACHAT", "cloture": 110.0}, "llm_model": "mistral", "llm_source": "llm",
        "explanation": "Tendance haussière.", "llm_raw_response": '{"signal": "ACHAT"}',
    }
    return journal.JournalEntry(**(values | overrides))  # type: ignore[arg-type]


def _rows(path: Path) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute("SELECT * FROM analyses ORDER BY id").fetchall()


def test_default_path_comes_from_environment(_isolated_journal: Path) -> None:
    assert journal.journal_path() == _isolated_journal


def test_record_stores_signal_facts_and_llm_response(_isolated_journal: Path) -> None:
    now = pd.Timestamp("2026-01-03 10:00", tz="UTC")
    row_id = journal.record(_entry(), now=now)

    (row,) = _rows(_isolated_journal)
    assert row["id"] == row_id
    assert row["recorded_at"] == now.isoformat()
    assert (row["symbol"], row["interval"], row["direction"]) == ("BTC-USD", "1d", "ACHAT")
    assert row["bar_time"] == AS_OF.isoformat()
    assert (row["stop"], row["target"], row["atr"]) == (107.0, 116.0, 2.0)
    assert json.loads(row["conditions"]) == [{"regle": "Clôture au-dessus de l'EMA 200", "verifiee": True}]
    assert json.loads(row["facts"])["signal_calcule"] == "ACHAT"
    assert row["llm_raw_response"] == '{"signal": "ACHAT"}'
    assert row["llm_model"] == "mistral"


def test_unavailable_llm_and_wait_signal_are_recorded(_isolated_journal: Path) -> None:
    wait = Signal("Test", "ATTENTE", AS_OF, 100.0, missing=("EMA 200",))
    journal.record(_entry(signal=wait, llm_source="indisponible", explanation=None, llm_error="mémoire"))
    (row,) = _rows(_isolated_journal)
    assert row["direction"] == "ATTENTE" and row["stop"] is None
    assert json.loads(row["missing"]) == ["EMA 200"]
    assert (row["llm_source"], row["llm_error"], row["explanation"]) == ("indisponible", "mémoire", None)


def test_journal_is_append_only(_isolated_journal: Path) -> None:
    journal.record(_entry())
    with closing(sqlite3.connect(_isolated_journal)) as conn:
        with pytest.raises(sqlite3.DatabaseError, match="ajout seul"):
            conn.execute("UPDATE analyses SET direction = 'VENTE'")
        with pytest.raises(sqlite3.DatabaseError, match="ajout seul"):
            conn.execute("DELETE FROM analyses")
    assert len(_rows(_isolated_journal)) == 1


def test_invalid_llm_source_is_refused() -> None:
    with pytest.raises(sqlite3.IntegrityError):
        journal.record(_entry(llm_source="inventé"))


def test_read_recent_newest_first(_isolated_journal: Path) -> None:
    journal.record(_entry(asset_name="Bitcoin"))
    journal.record(_entry(asset_name="Ethereum"))
    recent = journal.read_recent(10)
    assert recent["Actif"].tolist() == ["Ethereum", "Bitcoin"]
    assert list(recent.columns) == list(journal.RECENT_COLUMNS.values())
    assert len(journal.read_recent(1)) == 1


def test_read_recent_without_journal_is_empty(tmp_path: Path) -> None:
    recent = journal.read_recent(path=tmp_path / "absent.sqlite3")
    assert recent.empty
    assert not (tmp_path / "absent.sqlite3").exists(), "la lecture ne doit pas créer le fichier"

