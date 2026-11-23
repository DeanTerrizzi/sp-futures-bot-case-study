"""SQLite trade journal - every signal, whether taken, and how it turned out."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT, mode TEXT, strategy TEXT, direction INTEGER,
    signal_time TEXT, entry_time TEXT, entry REAL, stop REAL, target REAL,
    exit_time TEXT, exit REAL, exit_reason TEXT,
    taken INTEGER, contracts INTEGER, r_multiple REAL, pnl REAL,
    p_win REAL, ev REAL, ai_reason TEXT, features TEXT
)"""


class Journal:
    def __init__(self, path: str | Path = "data/journal.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(SCHEMA)

    def record(self, run_id: str, mode: str, pos, commit: bool = True) -> None:
        s = pos.sig
        self.conn.execute(
            "INSERT INTO signals (run_id, mode, strategy, direction, signal_time, entry_time, entry, stop, target,"
            " exit_time, exit, exit_reason, taken, contracts, r_multiple, pnl, p_win, ev, ai_reason, features)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, mode, s.strategy, s.direction, str(s.ts), str(pos.entry_ts), pos.entry, pos.stop, pos.target,
             str(pos.exit_ts), pos.exit, pos.exit_reason, int(s.taken), s.contracts, pos.r, pos.pnl,
             s.p_win, s.ev, s.reason, json.dumps(s.features)),
        )
        if commit:
            self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    def load(self, run_id: str | None = None) -> pd.DataFrame:
        q, args = "SELECT * FROM signals", ()
        if run_id:
            q, args = q + " WHERE run_id = ?", (run_id,)
        return pd.read_sql_query(q + " ORDER BY id", self.conn, params=args)

    def runs(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT run_id, mode, COUNT(*) signals, SUM(taken) trades, ROUND(SUM(pnl),2) pnl,"
            " MIN(signal_time) first, MAX(exit_time) last FROM signals GROUP BY run_id ORDER BY MIN(id)", self.conn)
