"""Paper trading. No real orders are ever sent: fills are simulated by the engine.

Data sources:
  tastytrade (default) - real-time candles streamed from your tastytrade account, like the SPY bot
  yahoo                - delayed ~10 minutes, for when tastytrade isn't set up

`daily=True` is how the automatic service runs it: one futures session per run (6 PM to 5 PM ET),
using the session's hours from tastytrade (skips holidays, flattens early on half-days), then it exits.

After the Mac sleeps, the bars it missed are caught up for exits only: a real broker's stop and
target orders would have kept working, but no new trades are placed on old bars.
"""
from __future__ import annotations

import asyncio
import json
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config import BotConfig
from .data import TZ, fetch_yahoo, to_bars
from .engine import Engine, Position
from .indicators import prepare
from .journal import Journal
from .learner import TradeLearner
from .strategies import Signal
from .notify import notify

STATE = Path("data/paper_state.json")
POSITIONS = Path("data/paper_positions.json")  # open trades, so a restart (crash, reboot) can carry on
EXIT_DONE, EXIT_CRASH, EXIT_MARKET_CLOSED, EXIT_SETUP = 0, 1, 3, 4
AFTER_CLOSE = timedelta(minutes=3)  # time for the last candle to arrive


class PaperRunner:
    """Feeds newly closed bars to the engine exactly once each, and saves the brain as it learns."""

    def __init__(self, cfg: BotConfig, brain_path: str, alerts: bool = False):
        self.cfg, self.brain_path, self.alerts = cfg, brain_path, alerts
        settings = cfg.brain_settings()
        self.learner = (TradeLearner.load(brain_path, settings) if Path(brain_path).exists()
                        else TradeLearner(cfg.learner, settings))
        self.engine = Engine(cfg, self.learner, Journal(), use_ai=True, run_id="paper", mode="paper", log=self._log)
        if STATE.exists():
            self.engine.equity = json.loads(STATE.read_text()).get("equity", self.engine.equity)
        self.last_ts = None
        self.last_row = None
        self.contract = None
        self.stale_after = pd.Timedelta(minutes=10)  # a bar closed longer ago than this is "missed"
        self._catching_up = False
        self._battery_warned = False
        print(self.learner.status())
        print(f"Trading {cfg.bar_minutes}-minute candles"
              + ("" if cfg.risk.max_cost_r is None else
                 f"; skipping trades whose costs would exceed {cfg.risk.max_cost_r:.2f}R"), flush=True)
        print(f"Paper account equity ${self.engine.equity:,.2f}  (simulated fills only)\n", flush=True)

    def _log(self, message: str) -> None:
        print(message, flush=True)
        if self.alerts and ("  ENTER " in message or "  EXIT " in message):
            notify("MES bot (paper)", message.split("  ", 1)[-1].split("  [")[0])

    def process(self, df: pd.DataFrame, contract: str = "") -> None:
        if len(df) < 120:
            return  # not enough bars for indicators yet
        if self.last_ts is not None and df.index[-1] <= self.last_ts and contract in ("", self.contract):
            return  # no new closed bar since last time
        if self.contract and contract and contract != self.contract:
            self.last_ts = df.index[-1]  # contract rolled: indicators restart on the new contract's prices
            print(f"Now trading {contract}")
        self.contract = contract or self.contract
        rows = prepare(df, self.cfg.session).to_dict("records")
        if self.last_ts is None and self._resume(df):
            pass  # carries on from where the previous run stopped: the missed bars are caught up below
        elif self.last_ts is None:
            self.last_ts = rows[-1]["ts"]  # start fresh: don't trade bars that already happened
            print(f"Warmed up on {len(rows)} bars; trading from the bar after {self.last_ts:%a %Y-%m-%d %H:%M} ET",
                  flush=True)
            return
        closed_before = len(self.engine.closed)
        now = pd.Timestamp.now(tz=TZ)
        bar = pd.Timedelta(minutes=self.cfg.bar_minutes)
        for i, r in enumerate(rows):
            if r["ts"] > self.last_ts:
                fresh = self.stale_after is None or r["ts"] + bar + self.stale_after >= now
                if not fresh and not self._catching_up:
                    print(f"Catching up on bars missed since {r['ts']:%a %H:%M} (the Mac was asleep or restarting?): "
                          "exits only, no new trades", flush=True)
                self._catching_up = not fresh
                self.engine.on_bar(rows, i, allow_entries=fresh)
                self.last_ts, self.last_row = r["ts"], r
                self._heartbeat(r)
        if len(self.engine.closed) > closed_before:
            self.save()
        self.save_positions()
        if self.alerts and not self._catching_up:
            self._check_power()

    def _check_power(self) -> None:
        """Warn once if the Mac is on battery: it may sleep (lid closed, or after a minute idle) and pause the bot."""
        if not on_battery():
            self._battery_warned = False  # plugged back in: warn again if it's unplugged later
        elif not self._battery_warned:
            self._battery_warned = True
            print("The Mac is running on battery: plug it in, or it may sleep and pause the bot", flush=True)
            notify("MES bot", "The Mac is on battery. Plug it in (lid open) so the bot keeps running.")

    def _heartbeat(self, r: dict) -> None:
        """One log line per candle, so the log shows the bot is alive and what it's holding.
        Timed by when the candle closed: the 00:00-00:15 candle is "00:15"."""
        spec = self.cfg.contract
        held = [p for p in self.engine.open if p.sig.taken]
        coming = [s for s in self.engine.pending if s.taken]
        if held:
            p = held[0]
            open_pnl = (r["close"] - p.entry) * p.sig.direction * spec.point_value * p.sig.contracts
            state = f"in {p.sig.contracts}x {'long' if p.sig.direction > 0 else 'short'} from {p.entry:.2f} (open P&L ${open_pnl:+,.2f})"
        elif coming:
            s = coming[0]
            state = f"{'buying' if s.direction > 0 else 'selling short'} {s.contracts}x at the next open"
        else:
            state = "flat"
        end = r["ts"] + pd.Timedelta(minutes=self.cfg.bar_minutes)
        print(f"{end:%a %H:%M}  candle closed {r['close']:.2f}  (range {r['low']:.2f}-{r['high']:.2f})  {state}",
              flush=True)

    def end_of_day(self) -> None:
        """The session is over: anything still open is closed at the last price (as the engine
        would have at 4:55 PM, had the session's last bar come at the usual time)."""
        if self.last_row is not None and self.engine.open:
            self.engine.flatten(self.last_row, "eod")
        self.save()
        self.save_positions()

    def save_positions(self) -> None:
        """Open trades (taken and shadow) and today's risk counters, written after every bar."""
        if self.last_ts is None:
            return
        risk = self.engine.risk
        state = {
            "last_ts": str(self.last_ts), "session": str(self.engine.cur_date),
            "risk": {"day_start_equity": risk.day_start_equity, "day_pnl": risk.day_pnl,
                     "trades_today": risk.trades_today, "consec_losses": risk.consec_losses},
            "positions": [_position_to_dict(pos) for pos in self.engine.open],
        }
        POSITIONS.parent.mkdir(parents=True, exist_ok=True)
        tmp = POSITIONS.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(POSITIONS)  # all or nothing, even if the Mac loses power mid-write

    def _resume(self, df: pd.DataFrame) -> bool:
        """After a restart: put back the trades that were open, and replay the bars missed since then
        (exits only). False if there is nothing to resume."""
        if not POSITIONS.exists():
            return False
        try:
            state = json.loads(POSITIONS.read_text())
            last_ts = pd.Timestamp(state["last_ts"])
            positions = [_position_from_dict(d) for d in state["positions"]]
        except (ValueError, KeyError, TypeError) as e:
            print(f"Couldn't read the saved open trades ({e}); starting flat", flush=True)
            return False
        if not positions:
            return False
        if last_ts < df.index[0] or last_ts > df.index[-1]:
            print(f"Saved open trades from {last_ts:%a %H:%M} are outside the candles available; "
                  "starting flat", flush=True)
            return False
        self.engine.open = positions
        self.engine.cur_date = pd.Timestamp(state["session"]).date()
        for k, v in state["risk"].items():
            setattr(self.engine.risk, k, v)
        self.last_ts = last_ts
        taken = [p for p in positions if p.sig.taken]
        what = ", ".join(f"{p.sig.contracts}x {'long' if p.sig.direction > 0 else 'short'} from {p.entry:.2f}"
                         for p in taken) or "no paper trades, only tracked signals"
        print(f"Resuming after a restart: {what}. Catching up on candles since {last_ts:%a %H:%M} "
              "(exits only)", flush=True)
        return True

    def save(self) -> None:
        self.learner.save(self.brain_path)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"equity": self.engine.equity, "updated": str(datetime.now())}))


def on_battery() -> bool:
    """True if this Mac is running on battery power (always False elsewhere, or if it can't tell)."""
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "'Battery Power'" in out


def _position_to_dict(pos: Position) -> dict:
    s = pos.sig
    return {"strategy": s.strategy, "direction": s.direction, "stop_dist": s.stop_dist,
            "target_dist": s.target_dist, "max_hold": s.max_hold, "ts": str(s.ts), "date": str(s.date),
            "features": s.features, "p_win": s.p_win, "ev": s.ev, "reason": s.reason, "taken": s.taken,
            "contracts": s.contracts, "entry_ts": str(pos.entry_ts), "entry": pos.entry, "stop": pos.stop,
            "target": pos.target, "bars_held": pos.bars_held, "best": pos.best}


def _position_from_dict(d: dict) -> Position:
    sig = Signal(d["strategy"], d["direction"], d["stop_dist"], d["target_dist"], d["max_hold"],
                 ts=pd.Timestamp(d["ts"]), date=pd.Timestamp(d["date"]).date(), features=d["features"],
                 p_win=d["p_win"], ev=d["ev"], reason=d["reason"], taken=d["taken"], contracts=d["contracts"])
    return Position(sig, pd.Timestamp(d["entry_ts"]), d["entry"], d["stop"], d["target"], bars_held=d["bars_held"],
                    best=d.get("best"))


def _apply_hours(cfg: BotConfig, open_at: datetime, close_at: datetime) -> None:
    """Move the flatten / last-entry times to this session's close ("minute" counts from 6 PM the
    evening before the close: a 5 PM close is minute 1380, a 1 PM half-day close 1140)."""
    six_pm = datetime.combine(close_at.date() - timedelta(days=1), dt_time(18, 0), tzinfo=close_at.tzinfo)
    close_minute = int((close_at - six_pm).total_seconds() // 60)
    cfg.session.flatten_minute = min(cfg.session.flatten_minute, close_minute - 5)        # 4:55 PM normally
    cfg.session.last_entry_minute = min(cfg.session.last_entry_minute, close_minute - 30)  # 4:30 PM normally


def usual_session(now: datetime):
    """The regular CME schedule, for when tastytrade can't be asked: (open, close) of the session open
    now or opening within 30 minutes, else None."""
    for days_back in (0, 1):
        open_day = now.date() - timedelta(days=days_back)
        if open_day.weekday() in (4, 5):  # no session opens Friday or Saturday evening
            continue
        open_at = datetime.combine(open_day, dt_time(18, 0), tzinfo=now.tzinfo)
        close_at = datetime.combine(open_day + timedelta(days=1), dt_time(17, 0), tzinfo=now.tzinfo)
        if open_at - timedelta(minutes=30) <= now < close_at:
            return open_at, close_at
    return None


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def run_paper(cfg: BotConfig, brain_path: str, source: str = "tastytrade", daily: bool = False) -> int:
    stop_at = None
    if daily:
        from .tasty import futures_session

        try:
            hours = futures_session()
        except Exception as e:  # noqa: BLE001 - fall back to the usual hours
            hours = usual_session(datetime.now(ZoneInfo(TZ)))
            print(f"Couldn't get the session hours from tastytrade ({e}); assuming the usual 6 PM-5 PM",
                  flush=True)
        if hours is None:
            print("The futures market is closed now (weekend, holiday or the 5-6 PM break).", flush=True)
            return EXIT_MARKET_CLOSED
        _apply_hours(cfg, *hours)
        stop_at = hours[1] + AFTER_CLOSE
        print(f"Futures session: {hours[0]:%a %H:%M} to {hours[1]:%a %H:%M} ET", flush=True)

    runner = PaperRunner(cfg, brain_path, alerts=daily)
    signal.signal(signal.SIGTERM, _raise_interrupt)  # the service stops it with SIGTERM: save first
    try:
        if source == "tastytrade":
            from .tasty import stream_bars
            asyncio.run(stream_bars(runner.process, product=cfg.contract.symbol,
                                    interval_minutes=cfg.bar_minutes, stop_at=stop_at,
                                    alert=(lambda m: notify("MES bot", m)) if daily else None))
            runner.end_of_day()
            print(f"Session over. Paper equity ${runner.engine.equity:,.2f}", flush=True)
            return EXIT_DONE
        _poll_yahoo(cfg, runner)
    except KeyboardInterrupt:
        runner.save()
        runner.save_positions()
        print("\nStopped. Open paper trades are saved and picked up again when the bot restarts.", flush=True)
    return EXIT_DONE


def _poll_yahoo(cfg: BotConfig, runner: PaperRunner, poll_seconds: int = 30) -> None:
    bar = pd.Timedelta(minutes=cfg.bar_minutes)
    while True:
        try:
            df = to_bars(fetch_yahoo(cfg.contract.yahoo_ticker, period="5d", interval="5m"), cfg.bar_minutes)
            runner.process(df[df.index + bar <= pd.Timestamp.now(tz=TZ)], "MES=F")
        except Exception as e:  # network hiccups etc. - keep running
            print(f"{datetime.now():%H:%M:%S} data error: {e}", flush=True)
        time.sleep(poll_seconds)
