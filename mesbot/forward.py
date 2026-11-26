"""Forward-test scorecard: is the live paper bot doing what its backtest predicted, or no better than chance?

The backtest's taken trades (on saved MES history from before the forward test began, with the bot's
current settings) give the expectation: an average result per trade (mu, in R) and its spread (sigma).
After n paper trades, the total R lands, 95% of the time, within

    n * mu  +/-  1.96 * sigma * sqrt(n)     if the backtest was right
    0       +/-  1.96 * sigma * sqrt(n)     if there is no edge at all

The verdict says which of those the live results fit. With few trades both ranges overlap almost
completely, which is exactly why a handful of wins or losses means nothing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .config import BotConfig
from .data import TZ

BASELINE = Path("data/forward_baseline.json")
FIRST_LOOK = 30  # trades before the verdict says anything beyond "too early"


def forward_start(cfg: BotConfig) -> pd.Timestamp:
    return pd.Timestamp(cfg.forward_start, tz=TZ)


def baseline(cfg: BotConfig, history: pd.DataFrame) -> dict:
    """Backtest the current settings on history from before the forward test, and save the expectation."""
    from .backtest import run_backtest, trades_frame

    start = forward_start(cfg)
    before = history[history.index < start]
    t = trades_frame(run_backtest(before, cfg, use_ai=True))
    taken = t[t["taken"].astype(bool)]
    if len(taken) < 10:
        raise SystemExit("Not enough saved history before the forward test to set an expectation.")
    r = taken["r_multiple"].astype(float)
    base = {"settings": cfg.brain_settings(), "forward_start": str(start), "history_from": str(before.index[0]),
            "history_to": str(before.index[-1]), "trades": int(len(r)), "mean_r": float(r.mean()),
            "sd_r": float(r.std(ddof=1)), "win_rate": float((r > 0).mean())}
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(base, indent=1))
    return base


def load_baseline(cfg: BotConfig) -> dict | None:
    if not BASELINE.exists():
        return None
    base = json.loads(BASELINE.read_text())
    ok = base.get("settings") == cfg.brain_settings() and base.get("forward_start") == str(forward_start(cfg))
    return base if ok else None


def paper_trades(cfg: BotConfig, journal_path: str | Path = "data/journal.db") -> pd.DataFrame:
    """The live paper trades closed since the forward test began."""
    from .journal import Journal

    if not Path(journal_path).exists():
        return pd.DataFrame()
    j = Journal(journal_path).load("paper")
    if not len(j):
        return j
    j = j[j["taken"] == 1].copy()
    j["exit_ts"] = pd.to_datetime(j["exit_time"].astype(str), utc=True, errors="coerce").dt.tz_convert(TZ)
    return j[j["exit_ts"] >= forward_start(cfg)]


def score(trades: pd.DataFrame, base: dict) -> dict:
    n = len(trades)
    r = trades["r_multiple"].astype(float) if n else pd.Series(dtype=float)
    total = float(r.sum())
    half = 1.96 * base["sd_r"] * math.sqrt(n) if n else 0.0
    expected = n * base["mean_r"]
    if n < FIRST_LOOK:
        verdict = f"Too early to tell: {n} of the ~{FIRST_LOOK} trades needed for a first read (a few hundred to be sure)."
    elif total < expected - half and total < -half:
        verdict = "Losing: worse than the backtest predicted, and worse than bad luck alone would explain."
    elif total < expected - half:
        verdict = "Behind the backtest: below its predicted range (it could still be bad luck on a strategy with no edge)."
    elif total > half:
        verdict = "Ahead: better than luck alone would explain so far, and in line with the backtest."
    else:
        verdict = "In line with the backtest so far, but not yet distinguishable from having no edge."
    return {"trades": n, "total_r": total, "avg_r": float(r.mean()) if n else None,
            "win_rate": float((r > 0).mean()) if n else None, "pnl": float(trades["pnl"].sum()) if n else 0.0,
            "expected": (expected - half, expected + half), "no_edge": (-half, half), "verdict": verdict}


def report(cfg: BotConfig, base: dict, s: dict) -> str:
    start = pd.Timestamp(base["forward_start"])
    lines = [
        f"Forward test since {start:%a %b %d %Y} ({cfg.bar_minutes}-minute bars, cost filter "
        f"{'off' if cfg.risk.max_cost_r is None else f'{cfg.risk.max_cost_r:.2f}R'})",
        f"  paper trades    : {s['trades']}" + ("" if not s["trades"] else
            f"   win rate {s['win_rate']:.0%}   avg {s['avg_r']:+.2f}R   total {s['total_r']:+.1f}R   "
            f"P&L ${s['pnl']:+,.2f}"),
        f"  backtest said   : {base['mean_r']:+.2f}R per trade ({base['trades']} trades, "
        f"{pd.Timestamp(base['history_from']):%b %d} to {pd.Timestamp(base['history_to']):%b %d %Y})",
    ]
    if s["trades"]:
        lo, hi = s["expected"]
        zlo, zhi = s["no_edge"]
        lines += [f"  normal range    : {lo:+.1f}R to {hi:+.1f}R if the backtest is right; "
                  f"{zlo:+.1f}R to {zhi:+.1f}R if there's no edge"]
    lines.append(f"  verdict         : {s['verdict']}")
    return "\n".join(lines)


def one_line(cfg: BotConfig, journal_path: str | Path = "data/journal.db") -> str | None:
    """For the evening notification. None if there's no expectation saved yet."""
    base = load_baseline(cfg)
    if base is None:
        return None
    s = score(paper_trades(cfg, journal_path), base)
    if not s["trades"]:
        return "Forward test: no trades yet."
    short = s["verdict"].split(":")[0]
    n = s["trades"]
    return f"Forward test: {n} trade{'s' if n != 1 else ''}, {s['total_r']:+.1f}R total. {short}."
