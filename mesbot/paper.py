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
import time
from datetime import datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .config import BotConfig
from .data import TZ, fetch_yahoo, to_bars
from .engine import Engine
from .indicators import prepare
from .journal import Journal
from .learner import TradeLearner
from .notify import notify

STATE = Path("data/paper_state.json")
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
        if self.last_ts is None:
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
                    print(f"Catching up on bars missed since {r['ts']:%a %H:%M} (the Mac was asleep?): "
                          "exits only, no new trades", flush=True)
                self._catching_up = not fresh
                self.engine.on_bar(rows, i, allow_entries=fresh)
                self.last_ts, self.last_row = r["ts"], r
                self._heartbeat(r)
        if len(self.engine.closed) > closed_before:
            self.save()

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

    def save(self) -> None:
        self.learner.save(self.brain_path)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"equity": self.engine.equity, "updated": str(datetime.now())}))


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
                                    interval_minutes=cfg.bar_minutes, stop_at=stop_at))
            runner.end_of_day()
            print(f"Session over. Paper equity ${runner.engine.equity:,.2f}", flush=True)
            return EXIT_DONE
        _poll_yahoo(cfg, runner)
    except KeyboardInterrupt:
        runner.save()
        print("\nStopped. Any open paper position is discarded (the bot never holds overnight).", flush=True)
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
