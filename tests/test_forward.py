"""Forward-test scorecard."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from mesbot import forward
from mesbot.config import BotConfig
from mesbot.journal import Journal

BASE = {"settings": BotConfig().brain_settings(), "forward_start": str(forward.forward_start(BotConfig())),
        "history_from": "2026-09-14", "history_to": "2026-11-20", "trades": 100, "mean_r": 0.15, "sd_r": 1.2}


def trades(rs):
    return pd.DataFrame({"r_multiple": rs, "pnl": [r * 50 for r in rs]})


class TestScorecard(unittest.TestCase):
    def test_a_few_trades_are_always_too_early(self):
        self.assertTrue(forward.score(trades([-1.0, -1.0]), BASE)["verdict"].startswith("Too early"))
        self.assertTrue(forward.score(trades([2.0] * 10), BASE)["verdict"].startswith("Too early"))

    def test_verdicts_follow_the_ranges(self):
        self.assertTrue(forward.score(trades([0.15] * 100), BASE)["verdict"].startswith("In line"))   # as predicted
        self.assertTrue(forward.score(trades([0.6] * 100), BASE)["verdict"].startswith("Ahead"))      # +60R
        self.assertTrue(forward.score(trades([-0.15] * 100), BASE)["verdict"].startswith("Behind"))   # -15R
        self.assertTrue(forward.score(trades([-0.4] * 100), BASE)["verdict"].startswith("Losing"))    # -40R

    def test_ranges_widen_with_the_square_root_of_trades(self):
        s = forward.score(trades([0.0] * 100), BASE)
        self.assertAlmostEqual(s["no_edge"][1], 1.96 * 1.2 * 10)
        self.assertAlmostEqual(sum(s["expected"]) / 2, 15.0)

    def test_only_paper_trades_since_the_start_count(self):
        cfg = BotConfig()
        start = forward.forward_start(cfg)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                j = Journal("data/journal.db")

                def pos(exit_ts, taken, run="paper"):
                    sig = SimpleNamespace(strategy="orb", direction=1, ts=exit_ts, taken=taken, contracts=1,
                                          p_win=None, ev=None, reason="", features={})
                    j.record(run, "paper", SimpleNamespace(sig=sig, entry_ts=exit_ts, entry=1.0, stop=0.0,
                                                           target=2.0, exit_ts=exit_ts, exit=2.0,
                                                           exit_reason="target", r=1.0, pnl=50.0))

                pos(start - pd.Timedelta(days=1), True)            # before the forward test
                pos(start + pd.Timedelta(hours=10), True)          # counts
                pos(start + pd.Timedelta(hours=11), False)         # shadow signal, not a trade
                pos(start + pd.Timedelta(hours=12), True, "bt")    # a backtest run
                j.conn.close()
                self.assertEqual(len(forward.paper_trades(cfg)), 1)
                Path(forward.BASELINE).parent.mkdir(exist_ok=True)
                Path(forward.BASELINE).write_text(__import__("json").dumps(BASE))
                self.assertEqual(forward.one_line(cfg), "Forward test: 1 trade, +1.0R total. Too early to tell.")
                other = BotConfig()
                other.bar_minutes = 5                               # settings changed: old baseline doesn't apply
                self.assertIsNone(forward.one_line(other))
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
