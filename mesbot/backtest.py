"""Walk-forward backtest: the AI starts knowing nothing and learns only from trades that have already closed."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd

from .config import BotConfig
from .data import to_bars
from .engine import Engine
from .indicators import is_rth, prepare
from .journal import Journal
from .learner import TradeLearner


class Rows:
    """The prepared bars as dicts, built when asked for (years of bars don't fit in memory as dicts)."""

    def __init__(self, df: pd.DataFrame):
        self.index = df.index
        self.cols = {c: df[c].to_numpy() for c in df.columns if c != "ts"}
        self._cache: dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        row = self._cache.get(i)
        if row is None:
            if len(self._cache) > 4:
                self._cache.clear()
            row = {c: a[i] for c, a in self.cols.items()}
            row["ts"] = self.index[i]
            self._cache[i] = row
        return row


def run_backtest(df: pd.DataFrame, cfg: BotConfig, use_ai: bool = True, learner: Optional[TradeLearner] = None,
                 journal: Optional[Journal] = None, run_id: Optional[str] = None, verbose: bool = False) -> Engine:
    prepared = prepare(to_bars(df, cfg.bar_minutes), cfg.session)
    rows = Rows(prepared)
    learner = learner or TradeLearner(cfg.learner, cfg.brain_settings())
    run_id = run_id or datetime.now().strftime("bt-%Y%m%d-%H%M%S") + ("-ai" if use_ai else "-base")
    eng = Engine(cfg, learner, journal, use_ai=use_ai, run_id=run_id, mode="backtest",
                 log=print if verbose else (lambda m: None))
    for i in range(len(rows)):
        eng.on_bar(rows, i)
    if journal:
        journal.commit()
    return eng


def trades_frame(eng: Engine) -> pd.DataFrame:
    return pd.DataFrame([{
        "strategy": p.sig.strategy,
        "window": "day (9:30-4)" if is_rth(p.sig.features.get("minute", 0)) else "overnight",
        "year": p.sig.date.year if p.sig.date else None,
        "direction": p.sig.direction, "signal_time": p.sig.ts,
        "entry_time": p.entry_ts, "entry": p.entry, "exit_time": p.exit_ts, "exit": p.exit,
        "exit_reason": p.exit_reason, "taken": p.sig.taken, "contracts": p.sig.contracts,
        "r_multiple": p.r, "pnl": p.pnl, "p_win": p.sig.p_win, "ev": p.sig.ev, "ai_reason": p.sig.reason,
    } for p in eng.closed])
