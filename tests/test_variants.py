"""Research variants: breakeven / trailing stops, wider stops, the gap-fill setup. All off in the live bot."""
import unittest

import numpy as np
import pandas as pd

from mesbot.backtest import run_backtest, trades_frame
from mesbot.config import BotConfig, ExitConfig
from mesbot.engine import Engine, Position
from mesbot.learner import TradeLearner
from mesbot.strategies import GapFill, Signal


def long_position(entry=100.0, stop_dist=4.0):
    sig = Signal("orb", 1, stop_dist, 3 * stop_dist, 48)
    return Position(sig, None, entry, entry - stop_dist, entry + 3 * stop_dist)


def engine(mode):
    cfg = BotConfig()
    cfg.exits = ExitConfig(mode=mode)
    return Engine(cfg, TradeLearner(cfg.learner))


class TestExits(unittest.TestCase):
    def test_fixed_leaves_the_stop_alone(self):
        pos = long_position()
        engine("fixed")._manage(pos, {"high": 110.0, "low": 99.0})
        self.assertEqual(pos.stop, 96.0)

    def test_breakeven_moves_the_stop_to_entry_after_1r(self):
        e, pos = engine("breakeven"), long_position()
        e._manage(pos, {"high": 103.0, "low": 99.0})   # +0.75R: not yet
        self.assertEqual(pos.stop, 96.0)
        e._manage(pos, {"high": 104.5, "low": 101.0})  # +1.1R
        self.assertEqual(pos.stop, 100.0)
        e._manage(pos, {"high": 108.0, "low": 104.0})  # breakeven doesn't trail
        self.assertEqual(pos.stop, 100.0)

    def test_trailing_follows_the_best_price_and_never_loosens(self):
        e, pos = engine("trail"), long_position()
        e._manage(pos, {"high": 106.0, "low": 101.0})
        self.assertEqual(pos.stop, 102.0)              # 1R (4 pts) behind the best price
        e._manage(pos, {"high": 105.0, "low": 102.5})  # pulls back: stop stays
        self.assertEqual(pos.stop, 102.0)
        e._manage(pos, {"high": 109.0, "low": 105.0})
        self.assertEqual(pos.stop, 105.0)

    def test_short_trailing_mirrors_long(self):
        e = engine("trail")
        sig = Signal("orb", -1, 4.0, 12.0, 48)
        pos = Position(sig, None, 100.0, 104.0, 88.0)
        e._manage(pos, {"high": 99.0, "low": 94.0})
        self.assertEqual(pos.stop, 98.0)

    def test_wider_stops_scale_stop_and_target(self):
        from tests.test_bot import futures_walk, original_cfg

        base = run_backtest(futures_walk(weeks=2), original_cfg(), use_ai=False)
        cfg = original_cfg()
        cfg.exits = ExitConfig(stop_scale=1.5)
        wide = run_backtest(futures_walk(weeks=2), cfg, use_ai=False)
        by_signal = {(p.sig.ts, p.sig.strategy): p.sig for p in base.closed}
        matched = [(by_signal[(p.sig.ts, p.sig.strategy)], p.sig) for p in wide.closed
                   if (p.sig.ts, p.sig.strategy) in by_signal]
        self.assertGreater(len(matched), 10)
        for b, w in matched:
            self.assertAlmostEqual(w.stop_dist, 1.5 * b.stop_dist)
            self.assertAlmostEqual(w.target_dist, 1.5 * b.target_dist)

    def test_non_default_variants_change_the_brain_fingerprint(self):
        cfg = BotConfig()
        self.assertEqual(set(cfg.brain_settings()), {"bar_minutes", "max_cost_r"})  # the live bot: unchanged
        cfg.exits = ExitConfig(mode="trail")
        cfg.strategies = cfg.strategies + ("gap_fill",)
        self.assertIn("exits", cfg.brain_settings())
        self.assertIn("strategies", cfg.brain_settings())


class TestGapFill(unittest.TestCase):
    def row(self, open_, close, prev_close=5000.0, atr=5.0, rth_minute=0, date="d1"):
        return {"rth_minute": rth_minute, "prev_rth_close": prev_close, "date": date, "atr": atr,
                "open": open_, "close": close}

    def test_fades_a_big_gap_toward_yesterdays_close(self):
        sig = GapFill()._check(None, self.row(open_=5020.0, close=5018.0))  # gapped up 20 pts (4 ATR)
        self.assertEqual(sig.direction, -1)
        self.assertEqual(sig.target_dist, 18.0)                               # back to 5000
        self.assertEqual(sig.stop_dist, 10.0)                                 # half the gap (capped at 3 ATR=15)

    def test_ignores_small_gaps_filled_gaps_other_bars_and_repeats(self):
        g = GapFill()
        self.assertIsNone(g._check(None, self.row(open_=5003.0, close=5003.0, date="a")))   # < 1 ATR
        self.assertIsNone(g._check(None, self.row(open_=5020.0, close=5002.0, date="b")))   # already filled
        self.assertIsNone(g._check(None, self.row(open_=5020.0, close=5018.0, rth_minute=15, date="c")))
        self.assertIsNotNone(g._check(None, self.row(open_=4980.0, close=4982.0, date="d")))
        self.assertIsNone(g._check(None, self.row(open_=4980.0, close=4982.0, date="d")))   # once a day

    def test_previous_close_is_yesterdays_4pm_bar(self):
        from mesbot.indicators import prepare
        from tests.test_bot import futures_walk

        df = futures_walk(weeks=2)
        p = prepare(df, BotConfig().session)
        tue = p.loc[pd.Timestamp("2024-01-16 09:30", tz=df.index.tz)]
        self.assertEqual(tue["prev_rth_close"], df.loc[pd.Timestamp("2024-01-15 15:55", tz=df.index.tz), "close"])


if __name__ == "__main__":
    unittest.main()
