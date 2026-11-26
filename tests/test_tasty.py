"""tastytrade plumbing, tested offline (no login, no network)."""
import asyncio
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from mesbot import store
from mesbot.config import BotConfig
from mesbot.data import TZ, synthetic
from mesbot.tasty import candle_row, rows_to_frame


def candle(ts_et: str, o=5000, h=5002, l=4999, c=5001, v=120):
    ms = int(pd.Timestamp(ts_et, tz=TZ).tz_convert("UTC").timestamp() * 1000)
    return SimpleNamespace(time=ms, open=Decimal(o), high=Decimal(h), low=Decimal(l), close=Decimal(c),
                           volume=Decimal(v), event_symbol="/MESZ26:XCME{=5m}")


class TestTasty(unittest.TestCase):
    def test_candle_row_converts_time_and_prices(self):
        r = candle_row(candle("2026-11-20 09:30"))
        self.assertEqual(r[0], pd.Timestamp("2026-11-20 09:30", tz=TZ))
        self.assertEqual(r[1:], (5000.0, 5002.0, 5001.0 - 2, 5001.0, 120.0))

    def test_bad_candles_are_dropped(self):
        self.assertIsNone(candle_row(SimpleNamespace(time=0, open=None, high=1, low=1, close=1, volume=0)))
        self.assertIsNone(candle_row(candle("2026-11-20 09:30", o=float("nan"))))
        r = candle_row(SimpleNamespace(**{**vars(candle("2026-11-20 09:30")), "volume": None}))
        self.assertEqual(r[5], 0.0)

    def test_only_futures_session_hours_are_kept(self):
        rows = {}
        kept = ["2026-11-19 16:55", "2026-11-19 18:00", "2026-11-20 03:00", "2026-11-20 09:30",
                "2026-11-20 16:55", "2026-11-22 18:00"]
        dropped = ["2026-11-19 17:00", "2026-11-19 17:55",   # Thursday's 5-6 PM break
                   "2026-11-20 17:00", "2026-11-20 20:00",   # Friday after the close
                   "2026-11-21 10:00",                       # Saturday
                   "2026-11-22 17:55"]                       # Sunday before the 6 PM open
        for t in kept + dropped:
            r = candle_row(candle(t))
            rows[r[0]] = r
        df = rows_to_frame(rows)
        self.assertEqual([f"{t:%Y-%m-%d %H:%M}" for t in df.index], kept)


class TestStore(unittest.TestCase):
    def test_merge_prefers_tastytrade_and_grows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bars.csv"
            yahoo = synthetic(days=3, seed=1)
            store.merge(yahoo, "yahoo", "MES=F", path=path)
            tt = yahoo.iloc[78:].copy() + 1.0  # overlaps days 2-3 with different prices
            later = synthetic(days=5, seed=2).iloc[-78:]  # a new day
            later.index = later.index + pd.Timedelta(days=30)
            store.merge(pd.concat([tt, later]), "tastytrade", "/MESZ26", path=path)
            saved = store.load(path)
            self.assertEqual(len(saved), 78 * 4)
            self.assertEqual((saved["source"] == "yahoo").sum(), 78)  # only day 1 left from yahoo
            self.assertAlmostEqual(saved["close"].iloc[100], tt["close"].iloc[22])
            self.assertEqual(str(saved.index.tz), TZ)


class FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeStreamer:
    """Connection 1 sends two candles, then drops the way the real SDK's does (its task group
    cancels us and raises an ExceptionGroup); connection 2 re-sends them plus a newer one."""
    CANDLES = [[candle("2026-11-20 09:30"), candle("2026-11-20 09:45")],
               [candle("2026-11-20 09:30"), candle("2026-11-20 09:45"), candle("2026-11-20 10:00", c=5003)]]
    connections: list = []

    def __init__(self, session):
        self.n = len(FakeStreamer.connections)
        self.listener_cancelled = False
        FakeStreamer.connections.append(self)

    async def __aenter__(self):
        self.host = asyncio.current_task()
        if self.n == 0:
            asyncio.get_running_loop().call_later(0.1, self.host.cancel)  # the connection drops
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self.n == 0 and exc_type is asyncio.CancelledError:
            self.host.uncancel()
            raise ExceptionGroup("unhandled errors in a TaskGroup", [ConnectionError("keepalive timeout")])
        return False

    async def subscribe_candle(self, symbols, interval, start_time=None, extended_trading_hours=False):
        self.interval = interval

    async def listen(self, kind):
        try:
            for c in self.CANDLES[self.n]:
                yield c
            await asyncio.Event().wait()  # the stream stays open, waiting for the next candle
        except asyncio.CancelledError:
            self.listener_cancelled = True
            raise


class TestStream(unittest.TestCase):
    def test_reconnects_after_a_dropped_connection_and_stops_the_old_listener(self):
        from mesbot import tasty

        async def fake_front_month(session, product="MES"):
            return SimpleNamespace(symbol="/MESZ6", streamer_symbol="/MESZ26:XCME")

        frames, logs = [], []

        async def run():
            FakeStreamer.connections = []
            stop_at = datetime.now(timezone.utc) + timedelta(seconds=0.6)
            await tasty.stream_bars(lambda df, contract: frames.append(df), interval_minutes=15,
                                    grace_seconds=0, stop_at=stop_at, log=logs.append,
                                    poll_seconds=0.02, retry_seconds=0.05)
            await asyncio.sleep(0)  # let cancelled tasks finish
            return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

        with patch("tastytrade.Session", FakeSession), patch("tastytrade.DXLinkStreamer", FakeStreamer), \
                patch.object(tasty, "front_month", fake_front_month), patch.object(tasty, "load_env", lambda: None):
            left_over = asyncio.run(run())

        first, second = FakeStreamer.connections
        self.assertTrue(first.listener_cancelled)            # no listener left waiting forever
        self.assertEqual(left_over, [])
        self.assertEqual(first.interval, "15m")
        problem = [m for m in logs if "connection problem" in m]
        self.assertEqual(len(problem), 1)
        self.assertIn("ConnectionError: keepalive timeout", problem[0])   # the real error, unwrapped
        self.assertEqual(len(frames[-1]), 3)                  # candles keep coming after the reconnect
        self.assertEqual(frames[-1].index[-1], pd.Timestamp("2026-11-20 10:00", tz=TZ))


class FlakyStreamer(FakeStreamer):
    """The first `fail_first` connections fail with `error` (e.g. no internet), then it works."""
    fail_first, error, attempts = 0, ConnectionError("offline"), 0

    def __init__(self, session):
        FlakyStreamer.attempts += 1
        self.n = 1  # once connected, behave like a healthy connection
        self.listener_cancelled = False
        FakeStreamer.connections.append(self)

    async def __aenter__(self):
        if FlakyStreamer.attempts <= FlakyStreamer.fail_first:
            raise FlakyStreamer.error
        self.host = asyncio.current_task()
        return self


class TestOutages(unittest.TestCase):
    def run_stream(self, fail_first, error, seconds=0.6):
        from mesbot import tasty

        async def fake_front_month(session, product="MES"):
            return SimpleNamespace(symbol="/MESZ6", streamer_symbol="/MESZ26:XCME")

        FakeStreamer.connections, FlakyStreamer.attempts = [], 0
        FlakyStreamer.fail_first, FlakyStreamer.error = fail_first, error
        frames, logs, alerts = [], [], []
        stop_at = datetime.now(timezone.utc) + timedelta(seconds=seconds)
        with patch("tastytrade.Session", FakeSession), patch("tastytrade.DXLinkStreamer", FlakyStreamer), \
                patch.object(tasty, "front_month", fake_front_month), patch.object(tasty, "load_env", lambda: None), \
                patch.object(tasty, "OFFLINE_ALERT", 0.05), patch.object(tasty, "MAX_RETRY_WAIT", 0.01):
            asyncio.run(tasty.stream_bars(lambda df, c: frames.append(df), interval_minutes=15, grace_seconds=0,
                                          stop_at=stop_at, log=logs.append, alert=alerts.append,
                                          poll_seconds=0.02, retry_seconds=0.005))
        return frames, logs, alerts

    def test_a_long_internet_outage_is_waited_out_with_one_alert_each_way(self):
        from mesbot.tasty import MAX_FAILURES

        # more failures in a row than the old give-up limit; the retry waits alone outlast the alert delay
        frames, logs, alerts = self.run_stream(fail_first=MAX_FAILURES + 4, error=ConnectionError("offline"),
                                               seconds=3)
        self.assertGreater(FlakyStreamer.attempts, MAX_FAILURES + 4)       # kept trying, didn't give up
        self.assertEqual(len(alerts), 2, alerts)
        self.assertIn("No connection to tastytrade", alerts[0])
        self.assertIn("Back online", alerts[1])
        self.assertEqual(sum("connection problem" in m for m in logs), 1)  # not one line per retry
        self.assertEqual(len(frames[-1]), 3)                              # candles flow again

    def test_login_problems_still_give_up_so_the_service_can_alert(self):
        from mesbot.tasty import MAX_FAILURES

        with self.assertRaises(RuntimeError) as caught:
            self.run_stream(fail_first=10_000, error=ValueError("authentication failed"), seconds=5)
        self.assertIn(f"{MAX_FAILURES} times in a row", str(caught.exception))
        self.assertEqual(FlakyStreamer.attempts, MAX_FAILURES)


class TestPaperRunner(unittest.TestCase):
    def test_each_bar_is_traded_once_and_history_is_not_traded(self):
        from mesbot.data import to_bars
        from mesbot.paper import PaperRunner

        five = BotConfig()
        five.bar_minutes, five.risk.max_cost_r = 5, None  # the original setup
        setups = [("5-minute, no cost filter", five, synthetic(days=30, seed=4), 1000),
                  ("live settings: 15-minute + cost filter", BotConfig(), to_bars(synthetic(days=60, seed=4), 15), 300)]
        for name, cfg, df, warm in setups:
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                cwd = os.getcwd()
                os.chdir(d)
                try:
                    runner = PaperRunner(cfg, str(Path(d) / "brain.pkl"))
                    runner.stale_after = None  # these bars are from 2024: treat them as live
                    seen = []
                    orig = runner.engine.on_bar
                    runner.engine.on_bar = lambda rows, i, **kw: (seen.append(rows[i]["ts"]), orig(rows, i, **kw))
                    runner.process(df.iloc[:warm], "/MESZ26")      # warm-up: nothing traded
                    self.assertEqual(seen, [])
                    out = io.StringIO()
                    with redirect_stdout(out):
                        for n in range(warm, len(df) + 1, 7):       # bars arrive; same frame re-sent often
                            runner.process(df.iloc[:n], "/MESZ26")
                            runner.process(df.iloc[:n], "/MESZ26")
                        runner.process(df, "/MESZ26")
                    self.assertEqual(len(seen), len(set(seen)))
                    beats = [line for line in out.getvalue().splitlines() if "  candle closed " in line]
                    self.assertEqual(len(beats), len(seen))         # one log line per candle
                    end = (seen[0] + pd.Timedelta(minutes=cfg.bar_minutes)).strftime("%a %H:%M")
                    self.assertTrue(beats[0].startswith(end), beats[0])   # timed by when it closed
                    self.assertTrue(any("x long from " in b or "x short from " in b for b in beats))  # shows trades
                    self.assertEqual(seen[0], df.index[warm])
                    self.assertEqual(seen[-1], df.index[-1])
                    self.assertGreater(len(runner.engine.closed), 0)
                    self.assertEqual(runner.learner.settings, cfg.brain_settings())
                    runner.engine.journal.conn.close()
                finally:
                    os.chdir(cwd)

    def test_open_trades_survive_a_restart(self):
        """A reboot or crash mid-trade: the new run picks the trade up and closes it on the missed bars."""
        from mesbot.data import to_bars
        from mesbot.paper import PaperRunner

        df = to_bars(synthetic(days=60, seed=4), 15)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                with redirect_stdout(io.StringIO()):
                    first = PaperRunner(BotConfig(), str(Path(d) / "brain.pkl"))
                    first.stale_after = None
                    first.process(df.iloc[:300], "/MESZ26")
                    for n in range(301, len(df)):
                        first.process(df.iloc[:n], "/MESZ26")
                        if any(p.sig.taken for p in first.engine.open):
                            break
                held = next(p for p in first.engine.open if p.sig.taken)
                first.engine.journal.conn.close()
                del first  # the Mac restarts here

                out = io.StringIO()
                with redirect_stdout(out):
                    second = PaperRunner(BotConfig(), str(Path(d) / "brain.pkl"))
                    second.process(df, "/MESZ26")  # everything since is "missed": exits only
                self.assertIn("Resuming after a restart", out.getvalue())
                closed = [p for p in second.engine.closed if p.sig.taken]
                self.assertEqual(len(closed), 1)                       # the same trade, closed - no new ones
                self.assertEqual((closed[0].entry, closed[0].entry_ts), (held.entry, held.entry_ts))
                self.assertAlmostEqual(second.engine.equity, 10_000 + closed[0].pnl, places=6)
                saved = json.loads(Path("data/paper_positions.json").read_text())["positions"]
                self.assertFalse(any(p["taken"] for p in saved))       # nothing left open to resume
                second.engine.journal.conn.close()
            finally:
                os.chdir(cwd)

    def test_warns_once_when_the_mac_is_on_battery(self):
        from mesbot import paper

        cfg = BotConfig()
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            sent, power = [], {"battery": True}
            try:
                with redirect_stdout(io.StringIO()), \
                        patch.object(paper, "notify", lambda title, msg: sent.append(msg)), \
                        patch.object(paper, "on_battery", lambda: power["battery"]):
                    runner = paper.PaperRunner(cfg, str(Path(d) / "brain.pkl"), alerts=True)
                    for _ in range(3):
                        runner._check_power()
                    power["battery"] = False      # plugged in...
                    runner._check_power()
                    power["battery"] = True       # ...and unplugged again later
                    runner._check_power()
                    runner.engine.journal.conn.close()
                self.assertEqual(len(sent), 2)
                self.assertIn("on battery", sent[0])
            finally:
                os.chdir(cwd)

    def test_bars_missed_while_asleep_only_close_trades(self):
        from mesbot.paper import PaperRunner

        df = synthetic(days=30, seed=4)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                cfg = BotConfig()
                cfg.bar_minutes, cfg.risk.max_cost_r = 5, None
                runner = PaperRunner(cfg, str(Path(d) / "brain.pkl"))
                runner.process(df.iloc[:1000], "/MESZ26")  # warm-up
                with redirect_stdout(io.StringIO()):
                    runner.process(df, "/MESZ26")           # all old bars: "missed"
                self.assertEqual([p for p in runner.engine.closed if p.sig.taken], [])
                self.assertEqual(runner.engine.pending, [])
                runner.engine.journal.conn.close()
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
