"""MES (Micro E-mini S&P 500) learning trading bot.

  python main.py backtest            walk-forward backtest with the AI learning as it goes
  python main.py compare             AI-filtered vs. take-every-signal baseline, same data
  python main.py train               learn from all available history and save the AI brain
  python main.py paper               paper trade live tastytrade data using the saved brain
  python main.py check               test the tastytrade login
  python main.py status              show what the AI brain has learned
  python main.py runs                list past runs in the journal
  python main.py forward             forward-test scorecard: live paper results vs. the backtest

Data: --source tastytrade (default) | yahoo | csv --csv FILE | synthetic
tastytrade and yahoo candles are saved to data/candles/MES_5m_all_hours.csv, and backtests use all saved history.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from mesbot.backtest import run_backtest, trades_frame
from mesbot.config import BotConfig
from mesbot.data import fetch_yahoo, load_csv, synthetic
from mesbot.journal import Journal
from mesbot.learner import TradeLearner
from mesbot.report import by_strategy, format_summary, summarize, write_html

BRAIN = "models/brain.pkl"


SETUP_HELP = """tastytrade isn't set up for this bot yet. One-time setup:
  1. In Finder (or Terminal), copy the .env file from your spy-0dte-bot folder into this folder:
       cp ../spy-0dte-bot/.env .env
     It holds TT_SECRET and TT_REFRESH (from my.tastytrade.com > Manage > My Profile > API >
     OAuth Applications). See .env.example.
  2. Test it:  .venv/bin/python main.py check
Or use delayed Yahoo data for now with:  --source yahoo"""


def require_tastytrade():
    from mesbot.tasty import has_credentials
    if not has_credentials():
        raise SystemExit(SETUP_HELP)


def load_data(args, cfg):
    from mesbot import store

    if args.source == "csv":
        if not args.csv:
            raise SystemExit("--csv FILE is required with --source csv")
        df = load_csv(args.csv)
    elif args.source == "synthetic":
        print("!! synthetic random-walk data: tests the plumbing only, results are meaningless")
        df = synthetic(days=args.days)
    elif args.source in ("dukascopy", "spy"):
        from mesbot import research_data
        if args.source == "dukascopy":
            print("Dukascopy US500 (stand-in for MES, full futures hours)")
            df = research_data.dukascopy(datetime.strptime(args.since, "%Y-%m-%d").date())
        else:
            print("SPY x10 from the SPY bot's Alpaca minutes (stand-in for MES, 9:30-4 only)")
            df = research_data.spy_x10()
            df = df[df.index >= pd.Timestamp(args.since, tz=df.index.tz)]
        mes = store.load()
        if len(mes):
            print("  vs. real MES: " + research_data.compare_to_mes(df, mes))
    elif args.source == "tastytrade":
        require_tastytrade()
        from mesbot.tasty import fetch_history
        print("Fetching MES candles from tastytrade...")
        contract, new = fetch_history(cfg.contract.symbol, days=args.days)
        print(f"  got {len(new):,} bars of {contract}")
        df = store.merge(new, "tastytrade", contract)[["open", "high", "low", "close", "volume"]]
        print("  " + store.summary(store.load()))
    else:
        new = fetch_yahoo(cfg.contract.yahoo_ticker, period=f"{min(args.days, 60)}d", interval="5m")
        df = store.merge(new, "yahoo", "MES=F")[["open", "high", "low", "close", "volume"]]
        print("  " + store.summary(store.load()))
    if df.empty:
        raise SystemExit("No bars loaded.")
    print(f"Loaded {len(df):,} 5-minute bars: {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}")
    return df


def apply_overrides(cfg, args):
    if getattr(args, "equity", None):
        cfg.risk.starting_equity = args.equity
    if getattr(args, "risk", None):
        cfg.risk.risk_per_trade_pct = args.risk / 100
    if getattr(args, "max_contracts", None):
        cfg.risk.max_contracts = args.max_contracts
    if getattr(args, "rth_only", False):
        cfg.session.rth_only = True
    if getattr(args, "max_cost", None) is not None:
        cfg.risk.max_cost_r = args.max_cost or None  # 0 turns the filter off
    if getattr(args, "bars", None):
        cfg.bar_minutes = args.bars
    return cfg


def describe_settings(cfg) -> str:
    cost = "off" if cfg.risk.max_cost_r is None else (
        f"skip stops under {cfg.contract.round_trip_cost / cfg.contract.point_value / cfg.risk.max_cost_r:.1f} pts "
        f"(costs > {cfg.risk.max_cost_r:.2f}R)")
    hours = "10:00 AM-3:30 PM entries" if cfg.session.rth_only else "full futures session"
    return f"Settings: {cfg.bar_minutes}-minute bars | {hours} | cost filter {cost}"


def section(eng, title, cfg):
    t = trades_frame(eng)
    s = summarize(t, cfg.risk.starting_equity)
    print(format_summary(s, title))
    if eng.too_costly:
        print(f"  cost filter     : skipped {eng.too_costly} signals with stops too tight for their costs")
    strat = by_strategy(t)
    if len(strat):
        print(strat.to_string())
        print(by_strategy(t, "window").to_string())
        if t["year"].nunique() > 1:
            print(by_strategy(t, "year").to_string())
        print()
    return title, s, strat, t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["backtest", "compare", "train", "paper", "check", "status", "runs", "forward"])
    p.add_argument("--source", choices=["tastytrade", "yahoo", "csv", "synthetic", "dukascopy", "spy"],
                   default="tastytrade")
    p.add_argument("--since", default="2020-01-01", help="dukascopy/spy: first day (YYYY-MM-DD)")
    p.add_argument("--csv")
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--no-ai", action="store_true", help="backtest without the AI filter")
    p.add_argument("--equity", type=float, help="starting account size in $ (default 10000)")
    p.add_argument("--risk", type=float, help="risk per trade in %% of equity (default 1)")
    p.add_argument("--max-contracts", type=int)
    p.add_argument("--verbose", action="store_true", help="print every entry/exit")
    p.add_argument("--rth-only", action="store_true",
                   help="only take entries 10:00 AM-3:30 PM ET instead of the whole futures session")
    p.add_argument("--max-cost", type=float, metavar="R",
                   help="backtest/compare: skip signals whose costs exceed this many R (e.g. 0.1; 0 = off)")
    p.add_argument("--bars", type=int, choices=[5, 15],
                   help="backtest/compare: candle size in minutes (default: bar_minutes in config.py)")
    p.add_argument("--daily", action="store_true",
                   help="paper: trade one session using today's market hours, then exit (used by the service)")
    args = p.parse_args()
    if (args.bars or args.max_cost is not None) and args.command not in ("backtest", "compare"):
        # the saved brain must match what the live bot runs: change those in mesbot/config.py instead
        raise SystemExit("--bars and --max-cost are for backtest/compare. To change the live bot, edit "
                         "bar_minutes / max_cost_r in mesbot/config.py, then run train and reinstall the service.")
    cfg = apply_overrides(BotConfig(), args)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    if args.command == "status":
        print(TradeLearner.load(BRAIN).status() if Path(BRAIN).exists() else "No brain yet - run: python main.py train")
        return
    if args.command == "forward":
        from mesbot import forward, store
        base = forward.load_baseline(cfg)
        if base is None:
            print("Working out what the backtest expects for the current settings (once)...")
            base = forward.baseline(cfg, store.load()[["open", "high", "low", "close", "volume"]])
        print(forward.report(cfg, base, forward.score(forward.paper_trades(cfg), base)))
        return
    if args.command == "runs":
        print(Journal().runs().to_string(index=False))
        return
    if args.command == "check":
        require_tastytrade()
        from mesbot.tasty import check
        print(check(cfg.contract.symbol))
        return
    if args.command == "paper":
        from mesbot.paper import EXIT_SETUP, run_paper
        from mesbot.tasty import has_credentials

        if args.source not in ("tastytrade", "yahoo"):
            raise SystemExit("paper mode needs --source tastytrade or --source yahoo")
        if args.daily and args.source != "tastytrade":
            raise SystemExit("--daily runs on tastytrade data")
        if args.source == "tastytrade" and not has_credentials():
            print(SETUP_HELP)
            sys.exit(EXIT_SETUP)
        sys.exit(run_paper(cfg, BRAIN, source=args.source, daily=args.daily))

    df = load_data(args, cfg)
    print(describe_settings(cfg))
    journal = Journal()

    if args.command == "backtest":
        eng = run_backtest(df, cfg, use_ai=not args.no_ai, journal=journal, verbose=args.verbose)
        sec = section(eng, "AI-filtered (walk-forward)" if not args.no_ai else "Baseline (AI off)", cfg)
        print(eng.learner.status())
        out = write_html(f"reports/backtest-{stamp}.html", [sec], cfg.risk.starting_equity)
        sec[3].to_csv(f"reports/backtest-{stamp}-trades.csv", index=False)
        print(f"\nReport: {out.resolve()}")

    elif args.command == "compare":
        base = run_backtest(df, cfg, use_ai=False, journal=journal, run_id=f"cmp-{stamp}-base")
        ai = run_backtest(df, cfg, use_ai=True, journal=journal, run_id=f"cmp-{stamp}-ai")
        s1 = section(base, "Baseline: every signal", cfg)
        s2 = section(ai, "AI-filtered (walk-forward)", cfg)
        print(ai.learner.status())
        out = write_html(f"reports/compare-{stamp}.html", [s1, s2], cfg.risk.starting_equity)
        print(f"\nReport: {out.resolve()}")

    elif args.command == "train":
        # not journaled: it runs every evening over all saved history, and would duplicate it each time
        eng = run_backtest(df, cfg, use_ai=True, run_id=f"train-{stamp}")
        eng.learner.fit()
        eng.learner.save(BRAIN)
        print(eng.learner.status())
        print(f"\nSaved brain -> {Path(BRAIN).resolve()}  (paper mode will keep learning from here)")


if __name__ == "__main__":
    main()
