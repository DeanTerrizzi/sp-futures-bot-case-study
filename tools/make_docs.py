"""Builds the figures and screenshots for the public case study (public/docs/images/).

  .venv/bin/python tools/make_docs.py backtests   # slow (~15 min): re-runs the research backtests -> public/docs/
  .venv/bin/python tools/make_docs.py charts      # renders charts from that data (light + dark PNGs)
  .venv/bin/python tools/make_docs.py screens     # terminal screenshots (tests, a compare run) + the HTML report

Needs requirements-dev.txt (rich, matplotlib) and, for `screens`, Google Chrome (headless) for the report
screenshot. Every screenshot is the real program output; local paths are replaced with "." before saving.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "public" / "docs"
DATA = DOCS / "backtests.json"
IMAGES = DOCS / "images"
SETUPS = [(5, None), (5, 0.10), (15, None), (15, 0.10)]
LABELS = {(5, None): "5-min", (5, 0.10): "5-min + cost filter", (15, None): "15-min", (15, 0.10): "15-min + cost filter"}
DATASETS = {"spy": "SPY x10, 4 years, daytime", "mes": "Real MES, full session"}


# ---------------------------------------------------------------- backtests

def _load(name):
    import pandas as pd
    from mesbot import research_data, store

    if name == "spy":
        df = research_data.spy_x10()
        return df[df.index >= pd.Timestamp("2023-01-01", tz=df.index.tz)]
    return store.load()[["open", "high", "low", "close", "volume"]]


def _run(job):
    import numpy as np
    import pandas as pd
    from mesbot.backtest import run_backtest, trades_frame
    from mesbot.config import BotConfig
    from mesbot.report import summarize

    name, bars, cost = job
    os.chdir(ROOT)
    cfg = BotConfig()
    cfg.bar_minutes, cfg.risk.max_cost_r = bars, cost
    cfg.session.rth_only = name == "spy"
    eng = run_backtest(_load(name), cfg, use_ai=False)
    t = trades_frame(eng)
    s = summarize(t, cfg.risk.starting_equity)
    curve = pd.Series([e for _, e in eng.equity_curve],
                      index=pd.DatetimeIndex([ts for ts, _ in eng.equity_curve]))
    daily = curve.groupby(curve.index.date).last()
    r = t["r_multiple"]
    return {"dataset": name, "bars": bars, "max_cost_r": cost, "signals": int(len(t)),
            "avg_r": float(r.mean()), "se_r": float(r.std(ddof=1) / np.sqrt(len(r))),
            "trades": int(s.get("trades", 0)), "return_pct": float(s.get("return_pct", 0.0)),
            "profit_factor": float(s.get("profit_factor", 0.0)),
            "equity": [[str(d), round(float(v), 2)] for d, v in daily.items()]}


def backtests():
    jobs = [(name, bars, cost) for name in ("spy", "mes") for bars, cost in SETUPS]
    with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        results = list(pool.map(_run, jobs))
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(results, indent=1))
    for r in results:
        print(f"{r['dataset']:4s} {LABELS[(r['bars'], r['max_cost_r'])]:20s} signals {r['signals']:5d}  "
              f"avg {r['avg_r']:+.3f}R ± {r['se_r']:.3f}  return {r['return_pct']:+6.1f}%")


# ---------------------------------------------------------------- charts
# Reference palette (dataviz skill): categorical slots 1-4 in fixed order, per mode.
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9",
                  axis="#c3c2b7", series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a",
                 axis="#383835", series=["#3987e5", "#d95926", "#199e70", "#c98500"]),
}


def _pct(x: float) -> str:
    return f"{x:+.0f}%".replace("-", "−")  # a real minus sign


def _style(ax, fig, th):
    fig.patch.set_facecolor(th["surface"])
    ax.set_facecolor(th["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(th["axis"])
    ax.tick_params(colors=th["muted"], labelsize=9, length=0)
    ax.grid(axis="y", color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _equity_chart(results, dataset, mode, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import pandas as pd

    th = THEMES[mode]
    plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    _style(ax, fig, th)
    ends = []
    for k, setup in enumerate(SETUPS):
        r = next(x for x in results if x["dataset"] == dataset and (x["bars"], x["max_cost_r"]) == setup)
        dates = pd.to_datetime([d for d, _ in r["equity"]])
        eq = [10_000] + [v for _, v in r["equity"]]
        dates = [dates[0] - pd.Timedelta(days=1)] + list(dates)
        ax.plot(dates, eq, color=th["series"][k], linewidth=2, solid_capstyle="round",
                label=f"{LABELS[setup]}  ({_pct(r['return_pct'])})")
        ends.append((dates[-1], eq[-1], k, setup, r))
    ax.axhline(10_000, color=th["axis"], linewidth=1)
    # direct labels at the line ends, nudged apart so they don't collide
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.055
    placed = []
    for d, v, k, setup, r in sorted(ends, key=lambda e: e[1]):
        y = v if not placed or v - placed[-1] >= gap else placed[-1] + gap
        placed.append(y)
        ax.annotate(_pct(r["return_pct"]), xy=(d, v), xytext=(8, (y - v) / (hi - lo) * 4.6 * 72 * 0.8),
                    textcoords="offset points", va="center", fontsize=9, color=th["ink2"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    if dataset == "mes":  # two months: "Sep 15, Oct 1, ..."
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    else:
        loc = mdates.MonthLocator(bymonth=[1, 7])  # "2023, Jul, 2024, Jul, ..."
        fmt = mdates.ConciseDateFormatter(loc)
        fmt.offset_formats = [""] * 6  # no stray "2026-Nov" in the corner
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(fmt)
    ax.margins(x=0.06)
    title = {"spy": "Paper account, $10,000 start: 4 years of S&P 500 daytime data (SPY ×10)",
             "mes": "Paper account, $10,000 start: 59 sessions of real MES futures (Sep–Nov 2026)"}[dataset]
    ax.set_title(title, loc="left", fontsize=12, color=th["ink"], pad=34, fontweight="semibold")
    # legend in one row between the title and the plot, so it never covers a line
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5,
                    labelcolor=th["ink2"], ncol=4, handlelength=1.6, columnspacing=1.4, borderaxespad=0.3)
    for line in leg.get_lines():
        line.set_linewidth(2.5)
    fig.tight_layout()
    fig.savefig(path, facecolor=th["surface"])
    plt.close(fig)


def _edge_chart(results, mode, path):
    """Average R per signal with a 95% interval, every setup, both datasets: does any interval clear zero?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = THEMES[mode]
    plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 3.9), dpi=150)
    _style(ax, fig, th)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=th["grid"], linewidth=0.8)
    rows = []
    for dataset in ("spy", "mes"):
        for k, setup in enumerate(SETUPS):
            r = next(x for x in results if x["dataset"] == dataset and (x["bars"], x["max_cost_r"]) == setup)
            rows.append((dataset, k, setup, r))
    ys = []
    for i, (dataset, k, setup, r) in enumerate(rows):
        y = -(i + (1 if dataset == "mes" else 0))  # a gap between the two datasets
        ys.append(y)
        ci = 1.96 * r["se_r"]
        ax.plot([r["avg_r"] - ci, r["avg_r"] + ci], [y, y], color=th["series"][k], linewidth=2,
                solid_capstyle="round")
        ax.plot(r["avg_r"], y, "o", color=th["series"][k], markersize=8, markeredgecolor=th["surface"],
                markeredgewidth=2)
        ax.annotate(f"{r['avg_r']:+.2f}R  (n={r['signals']:,})".replace("-", "−"), xy=(r["avg_r"] + ci, y),
                    xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=th["ink2"])
    ax.axvline(0, color=th["axis"], linewidth=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{DATASETS[d].split(',')[0]}  ·  {LABELS[s]}" for d, _, s, _ in rows], fontsize=9,
                       color=th["ink2"])
    ax.set_xlabel("Average result per signal after costs, in R (multiples of the amount risked), with 95% interval",
                  fontsize=9, color=th["muted"])
    ax.set_title("Is there an edge? Only if the whole interval sits right of zero", loc="left", fontsize=12,
                 color=th["ink"], pad=12, fontweight="semibold")
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax + (xmax - xmin) * 0.25)
    fig.tight_layout()
    fig.savefig(path, facecolor=th["surface"])
    plt.close(fig)


def charts():
    results = json.loads(DATA.read_text())
    IMAGES.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        _equity_chart(results, "spy", mode, IMAGES / f"equity-spy-4y-{mode}.png")
        _equity_chart(results, "mes", mode, IMAGES / f"equity-mes-{mode}.png")
        _edge_chart(results, mode, IMAGES / f"edge-{mode}.png")
    print(f"charts -> {IMAGES.relative_to(ROOT)}")


# ---------------------------------------------------------------- screenshots

def _clean(text: str) -> str:
    return text.replace(str(ROOT), ".").replace(str(Path.home()), "~")


def _terminal_svg(command: list[str], title: str, path: Path, keep=lambda line: True, width=104):
    from rich.console import Console
    from rich.text import Text

    out = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=1800)
    text = _clean(out.stdout + out.stderr)
    lines = [line for line in text.splitlines() if keep(line)]
    console = Console(record=True, width=width, force_terminal=True, color_system="truecolor")
    console.print(Text("$ " + " ".join(command).replace(".venv/bin/", ""), style="bold"))
    for line in lines:
        style = "green" if line.rstrip().endswith(" ok") or line.strip() == "OK" else None
        console.print(Text(line, style=style), highlight=style is None)
    console.save_svg(str(path), title=title)
    return text


AREAS = {"TestBot": "Engine and AI", "TestFuturesSession": "Futures session clock",
         "TestDukascopy": "Research data", "TestSchedule": "Schedule", "TestSupervisor": "Unattended service",
         "TestPaperRunner": "Live paper trading", "TestStore": "Candle store", "TestStream": "Live stream",
         "TestTasty": "tastytrade data", "TestOutages": "Internet outages", "TestScorecard": "Forward-test scorecard",
         "TestExits": "Research variants: exits", "TestGapFill": "Research variants: gap fill"}


def _tests_svg(path: Path):
    """The real `unittest -v` run, summarized test by test (the raw output wraps badly at this width)."""
    import re
    from rich.console import Console
    from rich.text import Text

    run = subprocess.run([".venv/bin/python", "-m", "unittest", "discover", "-v", "tests"], cwd=ROOT,
                         capture_output=True, text=True, timeout=1800)
    text = run.stdout + run.stderr
    results = []
    for m in re.finditer(r"\((test_\w+)\.(\w+)\.(test_\w+)\)", text):
        status = re.search(r"\.\.\. (ok|FAIL|ERROR|skipped)", text[m.end():])
        results.append((m.group(2), m.group(3), status.group(1) if status else "?"))
    summary = next((line for line in text.splitlines() if line.startswith("Ran ")), "")
    verdict = text.strip().splitlines()[-1]
    console = Console(record=True, width=92, force_terminal=True, color_system="truecolor")
    console.print(Text("$ python -m unittest discover -v tests", style="bold"))
    console.print()
    last = None
    for cls, name, status in results:
        if cls != last:
            console.print(Text(AREAS.get(cls, cls), style="bold cyan"))
            last = cls
        mark, style = ("✓", "green") if status == "ok" else ("✗", "bold red")
        console.print(Text.assemble(("  " + mark + " ", style), name.removeprefix("test_").replace("_", " ")))
    console.print()
    console.print(Text(f"{summary}  {verdict}", style="bold green" if verdict == "OK" else "bold red"))
    console.save_svg(str(path), title=f"Test suite: {len(results)} tests (summary of the -v run)")


def screens():
    IMAGES.mkdir(parents=True, exist_ok=True)
    py = ".venv/bin/python"
    # 1. the test suite, test by test
    _tests_svg(IMAGES / "tests.svg")
    # 2. a real comparison run on saved MES history (tastytrade, read-only) + its HTML report
    text = _terminal_svg([py, "main.py", "compare"], "AI vs. every signal", IMAGES / "compare.svg")
    report = next((line.split("Report: ", 1)[1].strip() for line in text.splitlines() if "Report: " in line), None)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if report and Path(chrome).exists():
        html = (ROOT / report).resolve()
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=900,1500",
                        f"--screenshot={IMAGES / 'report.png'}", html.as_uri()],
                       check=True, capture_output=True, timeout=120)
    print(f"screenshots -> {IMAGES.relative_to(ROOT)}")


if __name__ == "__main__":
    os.chdir(ROOT)
    {"backtests": backtests, "charts": charts, "screens": screens}[sys.argv[1]]()
