"""The trading engine. The same code runs backtests and paper trading, bar by bar, so a backtest
behaves the way the bot would have behaved live (no peeking at future bars).

Order of events on each closed bar:
  1. Fill signals from the previous bar at this bar's open (+ slippage)
  2. Check stops / targets / time exits on this bar (stop assumed first if both are touched - conservative)
  3. Generate new signals from this bar's close; the AI scores them; risk sizes the chosen one
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from .config import BotConfig
from .journal import Journal
from .learner import TradeLearner, build_features
from .risk import RiskManager
from .strategies import Signal, default_strategies


@dataclass
class Position:
    sig: Signal
    entry_ts: Any
    entry: float
    stop: float
    target: float
    bars_held: int = 0
    best: Optional[float] = None  # most favourable price so far (for breakeven / trailing stops)
    exit_ts: Any = None
    exit: Optional[float] = None
    exit_reason: str = ""
    r: float = 0.0
    pnl: float = 0.0


class Engine:
    def __init__(self, cfg: BotConfig, learner: TradeLearner, journal: Optional[Journal] = None,
                 use_ai: bool = True, run_id: str = "run", mode: str = "backtest",
                 log: Callable[[str], None] = lambda m: None):
        self.cfg, self.learner, self.journal = cfg, learner, journal
        self.use_ai, self.run_id, self.mode, self.log = use_ai, run_id, mode, log
        self.strategies = default_strategies(cfg.strategies)
        self.risk = RiskManager(cfg.risk, cfg.contract)
        self.equity = cfg.risk.starting_equity
        self.pending: list[Signal] = []
        self.open: list[Position] = []
        self.closed: list[Position] = []
        self.equity_curve: list[tuple[Any, float]] = []
        self.cur_date = None
        self.too_costly = 0  # signals skipped by the cost filter (risk.max_cost_r)

    @property
    def has_live_trade(self) -> bool:
        return any(s.taken for s in self.pending) or any(p.sig.taken for p in self.open)

    # ------------------------------------------------------------------
    def entries_allowed(self, r: dict) -> bool:
        sc = self.cfg.session
        if not (sc.first_entry_minute <= r["minute"] <= sc.last_entry_minute):
            return False
        return not sc.rth_only or 30 <= r["rth_minute"] <= 360  # 10:00 AM - 3:30 PM

    def cost_r(self, sig: Signal) -> float:
        """Round-trip commission + slippage as a share of the trade's risk (its stop)."""
        spec = self.cfg.contract
        return spec.round_trip_cost / (sig.stop_dist * spec.point_value)

    def _worth_the_costs(self, sig: Signal) -> bool:
        limit = self.cfg.risk.max_cost_r
        if limit is None or self.cost_r(sig) <= limit:
            return True
        self.too_costly += 1
        self.log(f"{sig.ts}  skip {sig.strategy}: stop {sig.stop_dist:.2f} pts is too tight - costs would be "
                 f"{self.cost_r(sig):.2f}R (limit {limit:.2f}R)")
        return False

    def on_bar(self, rows: list, i: int, allow_entries: bool = True) -> None:
        """allow_entries=False: only manage open positions (bars missed while the Mac slept - a real
        broker's resting stop/target orders would still have worked, but no new trades get placed)."""
        r = rows[i]
        sc, spec = self.cfg.session, self.cfg.contract
        if r["date"] != self.cur_date:
            self.cur_date = r["date"]
            self.risk.new_day(r["date"], self.equity)
        if not allow_entries:
            self.pending = []

        # 1. fills
        for sig in self.pending:
            if sig.date != r["date"]:
                continue  # session ended before fill - drop it
            entry = r["open"] + sig.direction * spec.slippage
            pos = Position(sig, r["ts"], entry, entry - sig.direction * sig.stop_dist,
                           entry + sig.direction * sig.target_dist)
            self.open.append(pos)
            if sig.taken:
                self.risk.on_entry()
                self.log(f"{r['ts']}  ENTER {'LONG ' if sig.direction > 0 else 'SHORT'} {sig.contracts}x MES @ {entry:.2f}"
                         f"  stop {pos.stop:.2f}  target {pos.target:.2f}  [{sig.strategy}] {sig.reason}")
        self.pending = []

        # 2. exits - flat at the close of the bar that contains the flatten time (the 4:55 PM bar on
        # 5-minute candles, the 4:45 PM one on 15-minute candles), so always out before 5 PM
        flatten = (r["minute"] + self.cfg.bar_minutes > sc.flatten_minute
                   or (self.mode == "backtest" and r["last_bar"]))
        for pos in list(self.open):
            ex = self._check_exit(pos, r)
            pos.bars_held += 1
            if ex is None and (flatten or pos.bars_held >= pos.sig.max_hold):
                ex = (r["close"] - pos.sig.direction * spec.slippage, "eod" if flatten else "time")
            if ex:
                self._close(pos, r["ts"], *ex)
            else:
                self._manage(pos, r)

        # 3. new signals
        if flatten or not allow_entries or not self.entries_allowed(r):
            return
        # a signal whose stop is too tight to cover its costs isn't a candidate at all: not traded, and
        # not learned from either (the AI should learn about the trades it may actually be offered)
        cands = [s for s in (st.signal(rows, i) for st in self.strategies) if s]
        scale = self.cfg.exits.stop_scale
        for s in cands:
            s.stop_dist, s.target_dist = s.stop_dist * scale, s.target_dist * scale
        cands = [s for s in cands if self._worth_the_costs(s)]
        if not cands:
            return
        for sig in cands:
            sig.features = build_features(r, sig)
            if self.use_ai:
                d = self.learner.evaluate(sig)
                sig.approved, sig.p_win, sig.ev, sig.reason = d.approved, d.p_win, d.ev, d.reason
            else:
                sig.approved, sig.reason = True, "baseline (AI off)"
        can, why = self.risk.can_trade(self.equity)
        approved = sorted([s for s in cands if s.approved], key=lambda s: -(s.ev if s.ev is not None else 0))
        if approved and not self.has_live_trade and can:
            best = approved[0]
            n = self.risk.size(self.equity, best.stop_dist)
            if n > 0:
                best.taken, best.contracts = True, n
            else:
                best.reason += " | stop too wide for account size"
        elif approved and not can:
            self.log(f"{r['ts']}  skip {approved[0].strategy}: {why}")
        for sig in cands:
            if not sig.approved:
                self.log(f"{r['ts']}  AI rejected {sig.strategy} {'long' if sig.direction > 0 else 'short'}: {sig.reason}")
        self.pending = cands  # every signal is tracked (taken or shadow) so the AI learns from all of them

    def flatten(self, r: dict, reason: str = "eod") -> None:
        """Close everything at this bar's close (end of a day whose last bar came early)."""
        self.pending = []
        for pos in list(self.open):
            self._close(pos, r["ts"], r["close"] - pos.sig.direction * self.cfg.contract.slippage, reason)

    # ------------------------------------------------------------------
    def _manage(self, pos: Position, r: dict) -> None:
        """Breakeven / trailing stops. Uses this bar's best price, so the new stop counts from the next
        bar on (within a bar we can't know whether the high or the low came first)."""
        ex = self.cfg.exits
        if ex.mode == "fixed":
            return
        d = pos.sig.direction
        price = r["high"] if d > 0 else r["low"]
        pos.best = price if pos.best is None else (max(pos.best, price) if d > 0 else min(pos.best, price))
        trigger = ex.trigger_r * pos.sig.stop_dist
        if (pos.best - pos.entry) * d < trigger:
            return
        new = pos.entry if ex.mode == "breakeven" else pos.best - d * trigger
        pos.stop = max(pos.stop, new) if d > 0 else min(pos.stop, new)  # only ever tightens

    def _check_exit(self, pos: Position, r: dict):
        d, slip = pos.sig.direction, self.cfg.contract.slippage
        first = pos.bars_held == 0  # entry bar: we entered at the open, so no gap logic
        if d > 0:
            if r["low"] <= pos.stop:
                px = pos.stop if first else min(pos.stop, r["open"])
                return px - slip, "stop"
            if r["high"] >= pos.target:
                return pos.target, "target"
        else:
            if r["high"] >= pos.stop:
                px = pos.stop if first else max(pos.stop, r["open"])
                return px + slip, "stop"
            if r["low"] <= pos.target:
                return pos.target, "target"
        return None

    def _close(self, pos: Position, ts, price: float, reason: str) -> None:
        spec, s = self.cfg.contract, pos.sig
        self.open.remove(pos)
        pos.exit_ts, pos.exit, pos.exit_reason = ts, price, reason
        pts = (price - pos.entry) * s.direction
        per_contract = pts * spec.point_value - 2 * spec.commission_per_side
        pos.r = per_contract / (s.stop_dist * spec.point_value)
        if s.taken:
            pos.pnl = per_contract * s.contracts
            self.equity += pos.pnl
            self.risk.on_exit(pos.pnl)
            self.equity_curve.append((ts, self.equity))
            self.log(f"{ts}  EXIT  {reason:6s} @ {price:.2f}  P&L ${pos.pnl:+,.2f} ({pos.r:+.2f}R)  equity ${self.equity:,.2f}")
        self.closed.append(pos)
        self.learner.add_outcome(s.features, pos.r, s.strategy)
        if self.journal:
            self.journal.record(self.run_id, self.mode, pos, commit=self.mode != "backtest")
