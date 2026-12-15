"""Journal SQLite des analyses : signaux, faits transmis au LLM et réponses (audit A15, S-01).

Le journal est en ajout seul : des déclencheurs SQLite refusent toute modification ou
suppression d'une ligne. Chaque ligne permet de retrouver ce qui a été affiché, sur quelles
données, et ce que le modèle a répondu.

Aucune fonction de ce module n'appelle Streamlit : les erreurs (sqlite3.Error, OSError)
remontent à l'appelant, qui décide de leur affichage.
"""

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from trading_analyzer.config import DEFAULT_JOURNAL_PATH, JOURNAL_ENV_VAR
from trading_analyzer.signals import Signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    asset_name TEXT NOT NULL,
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    strategy TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('ACHAT', 'VENTE', 'ATTENTE')),
    bar_time TEXT NOT NULL,
    close REAL NOT NULL,
    stop REAL,
    target REAL,
    atr REAL,
    conditions TEXT NOT NULL,
    missing TEXT NOT NULL,
    facts TEXT NOT NULL,
    llm_model TEXT,
    llm_source TEXT NOT NULL CHECK (llm_source IN ('llm', 'gabarit', 'indisponible')),
    llm_raw_response TEXT,
    llm_rejection TEXT,
    llm_error TEXT,
    explanation TEXT
);
CREATE INDEX IF NOT EXISTS analyses_symbol ON analyses (symbol, interval, recorded_at);
CREATE TRIGGER IF NOT EXISTS analyses_no_update BEFORE UPDATE ON analyses
BEGIN SELECT RAISE(ABORT, 'journal en ajout seul : modification interdite'); END;
CREATE TRIGGER IF NOT EXISTS analyses_no_delete BEFORE DELETE ON analyses
BEGIN SELECT RAISE(ABORT, 'journal en ajout seul : suppression interdite'); END;
"""

# Colonnes affichées par `read_recent`, avec leur libellé.
RECENT_COLUMNS: dict[str, str] = {
    "recorded_at": "Enregistré le (UTC)",
    "asset_name": "Actif",
    "interval": "Unité",
    "direction": "Signal",
    "bar_time": "Bougie",
    "close": "Clôture",
    "stop": "Stop",
    "target": "Objectif",
    "llm_source": "Explication",
}


@dataclass(frozen=True)
class JournalEntry:
    """Une analyse d'une unité de temps, telle qu'elle a été présentée."""

    run_id: str
    """Identifiant commun aux unités de temps d'un même clic sur « Lancer l'analyse »."""
    asset_name: str
    symbol: str
    interval: str
    signal: Signal
    facts: dict[str, Any]
    llm_model: str | None
    llm_source: str
    """« llm », « gabarit » (réponse rejetée) ou « indisponible »."""
    explanation: str | None = None
    llm_raw_response: str | None = None
    llm_rejection: str | None = None
    llm_error: str | None = None


def journal_path() -> Path:
    """Chemin du journal : variable d'environnement, sinon `journal/analyses.sqlite3` dans le projet."""
    configured = os.environ.get(JOURNAL_ENV_VAR)
    return Path(configured) if configured else PROJECT_ROOT / DEFAULT_JOURNAL_PATH


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Ouvre le journal (en le créant au besoin) et garantit son schéma."""
    target = path if path is not None else journal_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.executescript(SCHEMA)
    return conn


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def record(entry: JournalEntry, *, path: Path | None = None, now: pd.Timestamp | None = None) -> int:
    """Ajoute `entry` au journal et renvoie l'identifiant de la ligne créée."""
    signal, risk = entry.signal, entry.signal.risk
    recorded_at = (now if now is not None else pd.Timestamp.now(tz="UTC")).isoformat()
    row = {
        "run_id": entry.run_id,
        "recorded_at": recorded_at,
        "asset_name": entry.asset_name,
        "symbol": entry.symbol,
        "interval": entry.interval,
        "strategy": signal.strategy,
        "direction": signal.direction,
        "bar_time": pd.Timestamp(signal.as_of).isoformat(),
        "close": signal.close,
        "stop": risk.stop if risk else None,
        "target": risk.target if risk else None,
        "atr": risk.atr if risk else None,
        "conditions": _json([{"regle": c.label, "verifiee": c.met} for c in signal.conditions]),
        "missing": _json(list(signal.missing)),
        "facts": _json(entry.facts),
        "llm_model": entry.llm_model,
        "llm_source": entry.llm_source,
        "llm_raw_response": entry.llm_raw_response,
        "llm_rejection": entry.llm_rejection,
        "llm_error": entry.llm_error,
        "explanation": entry.explanation,
    }
    columns = ", ".join(row)
    placeholders = ", ".join(f":{k}" for k in row)
    with closing(connect(path)) as conn, conn:
        cursor = conn.execute(f"INSERT INTO analyses ({columns}) VALUES ({placeholders})", row)
        return int(cursor.lastrowid or 0)


def read_recent(limit: int = 50, *, path: Path | None = None) -> pd.DataFrame:
    """Dernières analyses enregistrées, de la plus récente à la plus ancienne."""
    target = path if path is not None else journal_path()
    if not target.exists():
        return pd.DataFrame(columns=list(RECENT_COLUMNS.values()))
    with closing(connect(target)) as conn:
        df = pd.read_sql_query(
            f"SELECT {', '.join(RECENT_COLUMNS)} FROM analyses ORDER BY id DESC LIMIT ?", conn, params=(limit,)
        )
    return df.rename(columns=RECENT_COLUMNS)
