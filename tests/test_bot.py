"""Run: .venv/bin/python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from mesbot.backtest import run_backtest, trades_frame
from mesbot.config import BotConfig, LearnerConfig
from mesbot.data import TZ
from mesbot.learner import FEATURES, TradeLearner
from mesbot.risk import RiskManager
from mesbot.strategies import Signal


def original_cfg():
    """The original 5-minute, no-cost-filter setup these engine tests were written for (the live
    bot's settings in config.py may differ: it runs 15-minute bars with the cost filter)."""
    cfg = BotConfig()
    cfg.bar_minutes, cfg.risk.max_cost_r = 5, None
    return cfg


def random_walk(days=150, seed=1):
    rng, rows, price = np.random.default_rng(seed), [], 5000.0
    for d in pd.bdate_range("2024-01-02", periods=days):
        for k in range(78):
            ts = pd.Timestamp(d.date()).tz_localize(TZ) + pd.Timedelta(minutes=570 + 5 * k)
            path = price + np.cumsum(rng.normal(0, 1.2, 5))
            q = lambda x: round(x * 4) / 4
            rows.append((ts, q(price), q(max(price, path.max())), q(min(price, path.min())), q(path[-1]), 5000.0))
            price = path[-1]
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")


def futures_walk(weeks=6, seed=2):
    """5m bars for whole futures sessions: Sunday 6 PM - Friday 5 PM ET, minus the 5-6 PM breaks."""
    from mesbot.data import futures_hours

    rng, price = np.random.default_rng(seed), 5000.0
    idx = pd.date_range("2024-01-07 18:00", periods=weeks * 7 * 288, freq="5min", tz=TZ)
    idx = futures_hours(pd.DataFrame(index=idx)).index
    rows = []
    for ts in idx:
        path = price + np.cumsum(rng.normal(0, 0.8, 5))
        q = lambda x: round(x * 4) / 4
        rows.append((q(price), q(max(price, path.max())), q(min(price, path.min())), q(path[-1]), 800.0))
        price = path[-1]
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close", "volume"])


class TestFuturesSession(unittest.TestCase):
    def test_bars_are_labelled_by_futures_session(self):
        from mesbot.indicators import prepare

        df = prepare(futures_walk(weeks=2), BotConfig().session)
        at = lambda t: df.loc[pd.Timestamp(t, tz=TZ)]
        sunday_open = at("2024-01-14 18:00")
        self.assertEqual(str(sunday_open["date"]), "2024-01-15")   # Sunday 6 PM opens Monday's session
        self.assertEqual(sunday_open["minute"], 0)
        self.assertEqual(at("2024-01-15 09:30")["minute"], 930)
        self.assertEqual(at("2024-01-15 09:30")["rth_minute"], 0)
        self.assertEqual(str(at("2024-01-15 16:55")["date"]), "2024-01-15")
        self.assertEqual(str(at("2024-01-15 18:00")["date"]), "2024-01-16")
        # the opening range is the 9:30-10:00 AM range, visible from 10:00
        self.assertTrue(np.isnan(at("2024-01-15 09:55")["or_high"]))
        day = df[(df["date"] == at("2024-01-15 10:00")["date"])]
        rth_or = day[(day["rth_minute"] >= 0) & (day["rth_minute"] < 30)]
        self.assertEqual(at("2024-01-15 10:00")["or_high"], rth_or["high"].max())

    def test_trades_all_session_but_flat_before_every_5pm_break(self):
        eng = run_backtest(futures_walk(), original_cfg(), use_ai=False)
        t = trades_frame(eng)
        self.assertGreater((t["window"] == "overnight").sum(), 20)   # it does trade at night
        self.assertGreater((t["window"] != "overnight").sum(), 20)
        for p in eng.closed:
            entry, exit_ = p.entry_ts, p.exit_ts
            self.assertNotEqual(entry.hour, 17)                       # nothing in the 5-6 PM break
            self.assertNotEqual(exit_.hour, 17)
            # entered and exited in the same session: 6 PM rolls over to the next day's session
            same = (entry.tz_localize(None) + pd.Timedelta(hours=6)).date() == \
                   (exit_.tz_localize(None) + pd.Timedelta(hours=6)).date()
            self.assertTrue(same, (entry, exit_))
            minute = p.sig.features["minute"]
            self.assertTrue(60 <= minute <= 1350, minute)            # 7 PM - 4:30 PM entries

    def test_15_minute_bars_combine_and_still_flatten_before_5pm(self):
        from mesbot.data import to_bars

        five = futures_walk(weeks=1)
        fifteen = to_bars(five, 15)
        bar = fifteen.loc[pd.Timestamp("2024-01-08 09:30", tz=TZ)]
        parts = five.loc[pd.Timestamp("2024-01-08 09:30", tz=TZ):pd.Timestamp("2024-01-08 09:40", tz=TZ)]
        self.assertEqual(len(parts), 3)
        self.assertEqual((bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]),
                         (parts["open"].iloc[0], parts["high"].max(), parts["low"].min(),
                          parts["close"].iloc[-1], parts["volume"].sum()))
        self.assertEqual(fifteen.index[0], pd.Timestamp("2024-01-07 18:00", tz=TZ))  # bars start on the open
        self.assertTrue(to_bars(fifteen, 15).equals(fifteen))                         # already 15m: unchanged

        cfg = original_cfg()
        cfg.bar_minutes = 15
        eng = run_backtest(futures_walk(), cfg, use_ai=False)
        self.assertGreater(len(eng.closed), 20)
        for p in eng.closed:
            self.assertEqual(p.entry_ts.minute % 15, 0)
            entry, exit_ = (ts.tz_localize(None) + pd.Timedelta(hours=6) for ts in (p.entry_ts, p.exit_ts))
            self.assertEqual(entry.date(), exit_.date(), (p.entry_ts, p.exit_ts))  # same session
            self.assertLessEqual(exit_.hour * 60 + exit_.minute, 1365)             # 4:45 PM bar at the latest
        eod = [p for p in eng.closed if p.exit_reason == "eod"]
        self.assertTrue(eod and all(p.exit_ts.strftime("%H:%M") == "16:45" for p in eod))

    def test_cost_filter_skips_tight_stops(self):
        self.assertEqual(BotConfig().risk.max_cost_r, 0.10)  # the live bot's setting
        cfg = original_cfg()
        spec = cfg.contract
        self.assertAlmostEqual(spec.round_trip_cost / spec.point_value / 0.10, 8.4)  # 0.1R = 8.4-point stops
        everything = run_backtest(futures_walk(), cfg, use_ai=False)
        min_stop = float(np.median([p.sig.stop_dist for p in everything.closed]))  # this quiet market's stops
        cfg.risk.max_cost_r = spec.round_trip_cost / spec.point_value / min_stop
        filtered = run_backtest(futures_walk(), cfg, use_ai=False)
        self.assertGreater(filtered.too_costly, 10)
        self.assertTrue(filtered.closed)
        self.assertTrue(all(p.sig.stop_dist >= min_stop for p in filtered.closed))   # not traded or learned from
        self.assertEqual(len(filtered.learner.samples), len(filtered.closed))

    def test_rth_only_setting_keeps_the_old_daytime_behaviour(self):
        cfg = original_cfg()
        cfg.session.rth_only = True
        t = trades_frame(run_backtest(futures_walk(), cfg, use_ai=False))
        self.assertGreater(len(t), 10)
        self.assertEqual(set(t["window"]), {"day (9:30-4)"})


class TestBot(unittest.TestCase):
    def test_no_free_lunch_on_random_walk(self):
        """With no edge in the data, the engine must not invent one (guards against lookahead bugs)."""
        t = trades_frame(run_backtest(random_walk(), original_cfg(), use_ai=False))
        self.assertGreater(len(t), 100)
        self.assertLess(t["r_multiple"].mean(), 0.05)

    def test_no_free_lunch_on_15_minute_bars(self):
        """Combining candles mustn't leak the future either (a 15-minute bar is only used once it has closed)."""
        cfg = original_cfg()
        cfg.bar_minutes = 15
        t = trades_frame(run_backtest(random_walk(days=400), cfg, use_ai=False))
        self.assertGreater(len(t), 100)
        self.assertLess(t["r_multiple"].mean(), 0.05)

    def test_brain_from_other_settings_is_not_reused(self):
        import tempfile
        from pathlib import Path

        five, fifteen = original_cfg(), BotConfig()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "brain.pkl"
            brain = TradeLearner(LearnerConfig(), five.brain_settings())
            brain.add_outcome({k: 0.0 for k in FEATURES}, 1.0, "orb")
            brain.save(path)
            self.assertEqual(len(TradeLearner.load(path, five.brain_settings()).samples), 1)   # same: kept
            fresh = TradeLearner.load(path, fifteen.brain_settings())                          # 15m: fresh
            self.assertEqual((len(fresh.samples), fresh.settings), (0, fifteen.brain_settings()))

    def test_learner_finds_planted_pattern(self):
        """If outcomes really depend on context, the AI should detect it and filter the bad trades."""
        rng = np.random.default_rng(0)
        L = TradeLearner(LearnerConfig())
        for _ in range(600):
            f = {k: 0.0 for k in FEATURES}
            f.update(is_orb=1.0, direction=1.0, rr=2.0, prev_move=rng.normal())
            win = rng.random() < (0.55 if f["prev_move"] > 0 else 0.15)  # edge only when yesterday moved our way
            L.add_outcome(f, 2.0 if win else -1.0, "orb")
        self.assertTrue(L.model_ok, f"AUC {L.model_auc}")
        base = {**{k: 0.0 for k in FEATURES}, "is_orb": 1, "direction": 1, "rr": 2}

        def approval_rate(gaps):
            return np.mean([L.evaluate(Signal("orb", 1, 4, 8, 48, features={**base, "prev_move": g})).approved for g in gaps])

        self.assertGreater(approval_rate(np.abs(rng.normal(size=200))), 0.7)   # with yesterday: mostly taken
        self.assertLess(approval_rate(-np.abs(rng.normal(size=200))), 0.1)     # against yesterday: filtered out

    def test_learner_stays_out_of_the_way_on_noise(self):
        rng = np.random.default_rng(3)
        L = TradeLearner(LearnerConfig())
        for _ in range(400):
            f = {k: float(rng.normal()) for k in FEATURES}
            L.add_outcome(f, 2.0 if rng.random() < 0.34 else -1.0, "orb")
        self.assertFalse(L.model_ok, f"AUC {L.model_auc}")

    def test_position_sizing_respects_risk(self):
        cfg = BotConfig()
        rm = RiskManager(cfg.risk, cfg.contract)
        n = rm.size(10_000, stop_dist=6.0)  # $100 budget, ~$34.2 risk/contract -> 2
        self.assertEqual(n, 2)
        self.assertEqual(rm.size(10_000, stop_dist=40.0), 0)  # too wide -> no trade
        self.assertEqual(rm.size(1_000_000, stop_dist=2.0), cfg.risk.max_contracts)


if __name__ == "__main__":
    unittest.main()
