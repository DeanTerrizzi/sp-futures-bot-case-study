"""Signal generators. Each looks at the just-closed bar and may propose a trade that fills at the next bar's open.

These are well-documented intraday setups, not secret edges:
  orb             - Opening Range Breakout of the 9:30-10:00 AM cash-open range, in the direction of VWAP
                    (10:00-11:30 AM only)
  vwap_revert     - Fade a 2-sigma stretch away from the session VWAP (resets at the 6 PM open) when the
                    market is not trending - day or night
  trend_pullback  - Buy/sell a pullback to the 20 EMA inside an established EMA20/50 + ADX trend - day or night
The learner decides which of these to trust, under which conditions (it sees the time of day too).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd


@dataclass
class Signal:
    strategy: str
    direction: int          # +1 long, -1 short
    stop_dist: float        # points from entry
    target_dist: float      # points from entry
    max_hold: int           # bars
    ts: Any = None
    date: Any = None
    features: dict = field(default_factory=dict)
    p_win: Optional[float] = None
    ev: Optional[float] = None
    approved: bool = True
    reason: str = ""
    taken: bool = False
    contracts: int = 0

    @property
    def rr(self) -> float:
        return self.target_dist / self.stop_dist


def _ok(*vals) -> bool:
    return all(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in vals)


class Strategy:
    name = "base"
    cooldown_minutes = 60

    def __init__(self):
        self._last_ts = None

    def _cooling(self, ts) -> bool:
        return self._last_ts is not None and (ts - self._last_ts) < pd.Timedelta(minutes=self.cooldown_minutes)

    def signal(self, rows: list, i: int) -> Optional[Signal]:
        if i < 1:
            return None
        r = rows[i]
        if self._cooling(r["ts"]) or not _ok(r["atr"]) or r["atr"] <= 0:
            return None
        sig = self._check(rows[i - 1], r)
        if sig:
            sig.ts, sig.date = r["ts"], r["date"]
            self._last_ts = r["ts"]
        return sig

    def _check(self, p: dict, r: dict) -> Optional[Signal]:
        raise NotImplementedError


class OpeningRangeBreakout(Strategy):
    name = "orb"
    cooldown_minutes = 30

    def __init__(self):
        super().__init__()
        self._fired: set = set()

    def _check(self, p, r):
        # 10:00-11:30 AM: breakouts of the 9:30-10:00 range (a cash-open setup, so daytime only)
        if not (30 <= r["rth_minute"] <= 120) or not _ok(r["or_high"], r["or_low"]) or p["date"] != r["date"]:
            return None
        a, rng = r["atr"], r["or_high"] - r["or_low"]
        if rng <= 0:
            return None
        stop = min(max(rng * 0.5, 1.0 * a), 3.0 * a)
        for d, broke in ((1, r["close"] > r["or_high"] >= p["close"] and r["close"] > r["vwap"]),
                         (-1, r["close"] < r["or_low"] <= p["close"] and r["close"] < r["vwap"])):
            if broke and (r["date"], d) not in self._fired:
                self._fired.add((r["date"], d))
                return Signal(self.name, d, stop, 2.0 * stop, max_hold=48)
        return None


class VwapReversion(Strategy):
    name = "vwap_revert"
    cooldown_minutes = 30

    def _check(self, p, r):
        # any time in the session once its VWAP has an hour of bars (the engine enforces the rest)
        if r["minute"] < 60 or not _ok(r["vwap"], r["vwap_std"]):
            return None
        a, sd = r["atr"], r["vwap_std"]
        if sd < 0.5 * a or r["adx"] >= 25:
            return None
        dev = (r["close"] - r["vwap"]) / sd
        gap_to_vwap = abs(r["vwap"] - r["close"])
        if dev <= -2.0 and r["rsi"] < 30:
            return Signal(self.name, 1, 1.2 * a, max(gap_to_vwap, 0.8 * a), max_hold=24)
        if dev >= 2.0 and r["rsi"] > 70:
            return Signal(self.name, -1, 1.2 * a, max(gap_to_vwap, 0.8 * a), max_hold=24)
        return None


class TrendPullback(Strategy):
    name = "trend_pullback"
    cooldown_minutes = 60

    def _check(self, p, r):
        if r["minute"] < 60 or r["adx"] <= 20:
            return None
        a = r["atr"]
        up = r["ema20"] > r["ema50"] and r["ema50_slope"] > 0 and r["close"] > r["vwap"]
        dn = r["ema20"] < r["ema50"] and r["ema50_slope"] < 0 and r["close"] < r["vwap"]
        if up and r["low"] <= r["ema20"] < r["close"] and r["close"] > r["open"]:
            return Signal(self.name, 1, 1.5 * a, 2.5 * a, max_hold=36)
        if dn and r["high"] >= r["ema20"] > r["close"] and r["close"] < r["open"]:
            return Signal(self.name, -1, 1.5 * a, 2.5 * a, max_hold=36)
        return None


class GapFill(Strategy):
    """Fade a large gap at the 9:30 AM cash open back toward the previous day's 4 PM close."""
    name = "gap_fill"
    cooldown_minutes = 30

    def __init__(self):
        super().__init__()
        self._fired: set = set()

    def _check(self, p, r):
        if r["rth_minute"] != 0 or not _ok(r["prev_rth_close"]) or r["date"] in self._fired:
            return None
        self._fired.add(r["date"])
        a, gap = r["atr"], r["open"] - r["prev_rth_close"]
        if abs(gap) < 1.0 * a:
            return None  # no real gap
        d = -1 if gap > 0 else 1
        left = (r["prev_rth_close"] - r["close"]) * d  # how much of the gap is still unfilled
        stop = min(max(0.5 * abs(gap), 1.0 * a), 3.0 * a)
        if left < 0.5 * stop:
            return None  # mostly filled already in the first bar
        return Signal(self.name, d, stop, left, max_hold=8)


ALL_STRATEGIES = {"orb": OpeningRangeBreakout, "vwap_revert": VwapReversion, "trend_pullback": TrendPullback,
                  "gap_fill": GapFill}


def default_strategies(names=("orb", "vwap_revert", "trend_pullback")) -> list[Strategy]:
    return [ALL_STRATEGIES[n]() for n in names]


STRATEGY_NAMES = list(ALL_STRATEGIES)
