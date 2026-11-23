"""Research data loaders, tested offline."""
import lzma
import unittest
from datetime import date

import numpy as np
import pandas as pd

from mesbot.data import TZ
from mesbot.research_data import DUKA_RECORD, _decode, compare_to_mes


def duka_bytes(minutes, price=5000.0, volume=1.0):
    rec = np.zeros(len(minutes), dtype=DUKA_RECORD)
    rec["t"] = np.array(minutes) * 60
    for k, field in enumerate(("open", "close", "low", "high")):
        rec[field] = int((price + k * 0.25) * 1000)
    rec["volume"] = volume
    return lzma.compress(rec.tobytes())


class TestDukascopy(unittest.TestCase):
    def test_decode_prices_times_and_closed_minutes(self):
        raw = duka_bytes([0, 1, 870])  # 00:00, 00:01, 14:30 UTC
        df = _decode(date(2024, 1, 3), raw)
        self.assertEqual(list(df.index.strftime("%H:%M")), ["00:00", "00:01", "14:30"])
        self.assertEqual(str(df.index.tz), "UTC")
        row = df.iloc[0]
        self.assertEqual((row["open"], row["close"], row["low"], row["high"]), (5000.0, 5000.25, 5000.5, 5000.75))
        self.assertEqual(len(_decode(date(2024, 1, 3), duka_bytes([0, 1], volume=0.0))), 0)  # no ticks: dropped
        self.assertEqual(len(_decode(date(2024, 1, 3), b"")), 0)

    def test_compare_to_mes(self):
        idx = pd.date_range("2026-10-01 09:30", periods=400, freq="5min", tz=TZ)
        rng = np.random.default_rng(0)
        close = 6000 + np.cumsum(rng.normal(0, 2, len(idx)))
        mes = pd.DataFrame({"close": close, "high": close + 1, "low": close - 1}, index=idx)
        proxy = pd.DataFrame({"close": close - 40, "high": close - 39, "low": close - 41}, index=idx)  # basis
        text = compare_to_mes(proxy, mes)
        self.assertIn("correlation of 5-min moves 1.000", text)
        self.assertIn("bar ranges 100%", text)


if __name__ == "__main__":
    unittest.main()
