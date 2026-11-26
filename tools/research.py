"""Research variants, tested under rules fixed BEFORE running them (Nov 26, 2026):

  Development : SPY x10, Jan 2023 - Dec 2024 (daytime)      -> variants are compared here
  Holdout 1   : SPY x10, Jan 2025 - Nov 2026 (daytime)      -> not looked at until the end
  Holdout 2   : Dukascopy US500, Jan - Apr 2023 (full hours) -> not looked at until the end
  Reference   : real MES, Sep - Nov 2026 (full hours)        -> reported, never used to choose

  Every run: the live bot's settings (15-minute bars, 0.1R cost filter), every signal taken (AI off).
  Metric: average R per signal after costs, with a 95% interval.

  A variant PASSES only if it beats the current setup on development AND averages above zero on BOTH
  holdouts. Passing earns a forward test of its own - not a switch in the live bot.

  .venv/bin/python tools/research.py   (~10 minutes; writes public/docs/variants.json)
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "public" / "docs" / "variants.json"

VARIANTS = {
    "current setup": {},
    "breakeven stop": {"mode": "breakeven"},
    "trailing stop": {"mode": "trail"},
    "1.5x wider stops": {"stop_scale": 1.5},
    "+ gap fill": {"strategies": ("orb", "vwap_revert", "trend_pullback", "gap_fill")},
}
DATASETS = {
    "dev": "SPY 2023-24 (development)",
    "hold1": "SPY 2025-26 (holdout 1)",
    "hold2": "Dukascopy 2023 (holdout 2)",
    "ref": "Real MES Sep-Nov 2026",
}


def _data(name):
    from datetime import date

    import pandas as pd

    from mesbot import research_data as rd
    from mesbot import store
    from mesbot.data import TZ, _to_5m, futures_hours

    if name in ("dev", "hold1"):
        df = rd.spy_x10()
        cut = pd.Timestamp("2025-01-01", tz=df.index.tz)
        return df[(df.index >= pd.Timestamp("2023-01-01", tz=df.index.tz)) & (df.index < cut)] if name == "dev" \
            else df[df.index >= cut]
    if name == "hold2":  # only the days already downloaded - never contacts the server
        frames = [rd._decode(date.fromisoformat(f.stem), f.read_bytes())
                  for f in sorted((rd.DUKA_CACHE / "2023").glob("*.bi5")) if f.stat().st_size]
        df = pd.concat(frames).sort_index()
        df.index = df.index.tz_convert(TZ)
        df = futures_hours(_to_5m(df[~df.index.duplicated()]))
        return df[df["volume"] > 0]
    return store.load()[["open", "high", "low", "close", "volume"]]


def _run(job):
    import numpy as np

    from mesbot.backtest import run_backtest, trades_frame
    from mesbot.config import BotConfig, ExitConfig
    from mesbot.report import summarize

    variant, dataset = job
    os.chdir(ROOT)
    cfg = BotConfig()  # the live settings: 15-minute bars, 0.1R cost filter
    opts = dict(VARIANTS[variant])
    if "strategies" in opts:
        cfg.strategies = opts.pop("strategies")
    cfg.exits = ExitConfig(**opts)
    t = trades_frame(run_backtest(_data(dataset), cfg, use_ai=False))
    r = t["r_multiple"].astype(float)
    s = summarize(t, cfg.risk.starting_equity)
    out = {"variant": variant, "dataset": dataset, "signals": int(len(r)), "avg_r": float(r.mean()),
           "ci": float(1.96 * r.std(ddof=1) / np.sqrt(len(r))), "return_pct": float(s.get("return_pct", 0.0))}
    gf = t[t["strategy"] == "gap_fill"]["r_multiple"]
    if len(gf):
        out["gap_fill"] = {"signals": int(len(gf)), "avg_r": float(gf.mean())}
    return out


def main():
    jobs = [(v, d) for d in DATASETS for v in VARIANTS]
    with ProcessPoolExecutor(max_workers=7) as pool:
        results = list(pool.map(_run, jobs))
    OUT.write_text(json.dumps(results, indent=1))
    get = {(r["variant"], r["dataset"]): r for r in results}
    print(f"{'':18s}" + "".join(f"{DATASETS[d]:>30s}" for d in DATASETS) + "   verdict")
    base_dev = get[("current setup", "dev")]["avg_r"]
    for v in VARIANTS:
        cells = "".join(f"{get[(v, d)]['avg_r']:+.3f}R ±{get[(v, d)]['ci']:.3f} ({get[(v, d)]['return_pct']:+4.0f}%)".rjust(30)
                        for d in DATASETS)
        if v == "current setup":
            verdict = "(the bar to beat)"
        elif get[(v, "dev")]["avg_r"] <= base_dev:
            verdict = "fails: not better on development"
        elif get[(v, "hold1")]["avg_r"] > 0 and get[(v, "hold2")]["avg_r"] > 0:
            verdict = "PASSES: earns its own forward test"
        else:
            verdict = "fails: not above zero on both holdouts"
        print(f"{v:18s}{cells}   {verdict}")
    for r in results:
        if "gap_fill" in r:
            print(f"  gap fill alone, {DATASETS[r['dataset']]}: {r['gap_fill']['signals']} signals, "
                  f"{r['gap_fill']['avg_r']:+.3f}R")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
