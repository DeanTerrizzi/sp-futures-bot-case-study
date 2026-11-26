# MES Futures Bot: a learning paper-trading system for S&P 500 micro futures

[![tests](https://github.com/DeanTerrizzi/sp-futures-bot-case-study/actions/workflows/tests.yml/badge.svg)](https://github.com/DeanTerrizzi/sp-futures-bot-case-study/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Paper trading only](https://img.shields.io/badge/orders-paper%20only-lightgrey)

The bot trades **Micro E-mini S&P 500 futures (MES)** through the whole CME futures session. Real-time candles stream from the tastytrade API, three classic intraday strategies propose trades, and a machine-learning filter learns from the outcome of every signal. A macOS background service runs it unattended, overnight included.

The project also tests itself honestly. Every strategy runs through a walk-forward backtest with realistic costs on four years of data. The bot only simulates fills and never sends an order.

**The result, up front:** after costs, the strategies show no reliable edge. On four years of data they lose money, and the bot's own tests are what show it. The [research write-up](docs/RESULTS.md) covers why, what was tried, and what the bot does next: a forward test on live paper data.

| | |
|---|---|
| **Stack** | Python · pandas · NumPy · scikit-learn · tastytrade SDK (DXLink websocket) · SQLite · macOS launchd |
| **Size** | ~2,650 lines of application code, 51 tests (~950 lines), all runnable offline |
| **Runs** | Unattended, Sunday 6 PM to Friday 5 PM ET; it retrains and sends a summary in the daily 5–6 PM break |
| **Safety** | Read-only market data. Fills are simulated, and no code path can place an order. |

## Contents

- [Architecture](#architecture)
- [Key technical decisions](#key-technical-decisions)
- [Results](#results)
- [Testing](#testing)
- [Screenshots](#screenshots)
- [Run it yourself](#run-it-yourself-no-account-needed)
- [Project layout](#project-layout)
- [How it was built](#how-it-was-built)

## Architecture

```mermaid
flowchart TB
    TT["tastytrade API<br/>live stream + history<br/>(read-only)"] --> STORE[("Candle store<br/>5-min, source-ranked")]
    YF["Yahoo Finance<br/>(fallback)"] --> STORE
    RD["Research stand-ins<br/>SPY ×10 · Dukascopy"] --> BARS
    STORE --> BARS["Bars<br/>5 → 15 min"]
    BARS --> IND["Indicators<br/>session VWAP · EMA · ATR · ADX · RSI<br/>(all causal)"]
    IND --> STRAT["Strategies<br/>opening-range breakout<br/>VWAP reversion · trend pullback"]
    STRAT --> COST{"Cost filter<br/>costs ≤ 0.1R?"}
    COST --> AI["ML filter<br/>P(win) → expected value<br/>trusted only if walk-forward AUC ≥ 0.55"]
    AI --> RISK["Risk<br/>1% sizing · per-session limits"]
    RISK --> ENGINE["Engine<br/>next-bar fills · slippage<br/>stop-first · flat by 5 PM"]
    ENGINE -- "every outcome,<br/>taken or not" --> AI
    ENGINE --> JOURNAL[("SQLite journal")]
    ENGINE --> REPORT["Reports<br/>HTML + CSV"]
```

**One engine, two modes.** The backtester and the live paper trader both feed bars through the same `Engine.on_bar()`. A backtest result is therefore exactly what the live bot would have done; there's no separate "research code" to drift from production.

```mermaid
flowchart TB
    LD["launchd<br/>every minute, and on wake"] --> SUP["Supervisor<br/>file lock · futures session clock · per-session markers"]
    SUP -- "6 PM – 5 PM session" --> PAPER["Paper trader<br/>streams 15-min candles<br/>survives outages and restarts"]
    SUP -- "5 – 6 PM break" --> EVE["Evening run<br/>save candles · retrain AI · daily summary"]
    PAPER --> NOTE["Notifications<br/>macOS + phone (ntfy)"]
    EVE --> NOTE
```

| Module | Responsibility |
|---|---|
| [`mesbot/engine.py`](mesbot/engine.py) | Bar-by-bar event loop: fills, exits, signals, cost filter, journaling |
| [`mesbot/learner.py`](mesbot/learner.py) | The ML layer: features, walk-forward validation, the trust gate, statistical benching |
| [`mesbot/strategies.py`](mesbot/strategies.py) | Three signal generators with time-based cooldowns |
| [`mesbot/indicators.py`](mesbot/indicators.py) | Causal indicators, the futures session clock (6 PM open = next day's session) |
| [`mesbot/tasty.py`](mesbot/tasty.py) | tastytrade login, front-month contract and roll, candle history, live stream with reconnects, CME hours |
| [`mesbot/paper.py`](mesbot/paper.py) | Live paper trading: each bar processed exactly once, catch-up after sleep, open trades survive restarts, per-candle heartbeat |
| [`mesbot/service.py`](mesbot/service.py) | The unattended schedule: holidays, early closes, crash restarts, evening retrain |
| [`mesbot/backtest.py`](mesbot/backtest.py), [`report.py`](mesbot/report.py) | Walk-forward backtests over years of bars, stats, HTML reports |
| [`mesbot/research_data.py`](mesbot/research_data.py) | Multi-year stand-in data, with a check of how closely it tracks real MES |

## Key technical decisions

Each one is written up in [docs/DECISIONS.md](docs/DECISIONS.md), with its context and trade-offs.

1. **Learn from every signal, not just the trades taken.** Skipped signals are followed to their outcome too. Otherwise the filter stops learning about the trades it rejects, and its training data becomes biased by its own past choices.
2. **The model has to earn the right to filter.** It's scored with time-ordered (walk-forward) cross-validation and blocks trades only if its AUC reaches 0.55 or more. Below that, it's ignored. So far it has never passed, so it correctly stays out of the way.
3. **Bench a strategy on statistical evidence, not on a losing streak.** A strategy is switched off when the t-statistic of its last 50 outcomes falls below −2. Losing streaks happen by chance all the time.
4. **Assume the worst about fills.** Orders fill at the next bar's open plus slippage, and commission is charged. When a bar touches both the stop and the target, the stop counts first.
5. **Model the futures day, not the stock day.** A session runs from 6 PM to 5 PM, so the 6 PM open belongs to the next trading day. The bot is always flat before the daily break, and holidays and early closes come from the exchange calendar.
6. **Keep running through sleep, outages and restarts.** On wake, missed bars are used only to close positions, the way a broker's resting stop and target orders would have. Nothing is ever traded on stale prices. Open trades are saved after every candle, so a reboot mid-trade doesn't lose them, and internet outages are waited out instead of crash-looping.
7. **Validate on years of data even though only weeks are free.** Two stand-in datasets are checked against real MES before they're trusted: 5-minute moves correlate at 0.998.
8. **Change the strategy without fooling yourself.** The cost-filter limit was chosen before the tests were run, and a sensitivity sweep checked it. The winning setup then goes to a forward test on unseen data, not straight to "it works".

## Results

| Net P&L on $10k, every signal taken | 5-min | 5-min + cost filter | 15-min | 15-min + cost filter |
|---|---|---|---|---|
| Real MES, full session (59 sessions, Sep–Nov 2026) | −7.5% | −7.6% | +0.9% | **+12.8%** |
| SPY ×10, 4 years, daytime (2023–2026) | −51% | **−12%** | −25% | −16% |
| Dukascopy US500, full session (Jan–Apr 2023) | −39% | **−9%** | −16% | −14% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/edge-dark.png">
  <img alt="Average result per signal with 95% intervals: every interval on the 4-year data sits below or across zero" src="docs/images/edge-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/equity-spy-4y-dark.png">
  <img alt="Equity curves over 4 years for the four setups: all end below the $10,000 start" src="docs/images/equity-spy-4y-light.png">
</picture>

**What the numbers say:**

- **There's no edge after costs.** Before costs the trades make only about +0.03R each, where R is the amount risked. Commission and slippage take about 0.11R.
- **Overnight trading is worse.** Quiet markets mean tight stops, and the same $4.20 round trip then eats a larger share of each trade.
- **The cost filter cuts losses but doesn't create an edge.** On the 4-year data it reduced the loss from −51% to −12%, mainly by paying costs on fewer trades.
- **The good 15-minute result on real MES comes mostly from one month.** It also doesn't reproduce on the stand-in data over the same weeks.

The live paper bot now runs the 15-minute setup with the cost filter as an honest forward test, tracked by a scorecard that compares live results with the backtest's frozen prediction. Four more ideas were then tested under rules fixed in advance: breakeven stops, trailing stops, wider stops and a gap-fill setup. Each one was checked on development data and then on two held-out datasets, and none passed. The full analysis is in [docs/RESULTS.md](docs/RESULTS.md).

## Testing

51 tests, all offline, with no account or network needed. They run on every push ([workflow](.github/workflows/tests.yml)).

| What's tested | Why it matters |
|---|---|
| **No free lunch:** on a pure random walk, on 5- and 15-minute bars, the strategies show no edge | Catches look-ahead bias, the most common backtesting bug |
| **The ML filter finds a planted pattern, and stays out of the way on pure noise** | Shows the learner can learn, and won't invent signal where there is none |
| **Session clock:** labels, flat before every 5 PM break, 15-minute bars close by 4:45 PM | Futures-specific time handling is easy to get subtly wrong |
| **Scheduling:** Thanksgiving early close, Christmas closure, laptop slept through a close, weekend catch-up, crash restarts | The unattended service has to do the right thing on the awkward days |
| **Live plumbing:** each bar is traded exactly once; missed bars only close trades; an open trade survives a restart; a dropped connection reconnects; a long internet outage is waited out with one alert each way, while login errors still give up | Simulated with fakes of the broker's streaming API |
| **Forward-test scorecard:** verdicts follow the luck ranges, and only live paper trades since the switch count | The scorecard decides when results mean something, so its rules are tested |
| **Research variants:** breakeven and trailing stops only ever tighten, wider stops scale correctly, and the gap-fill setup fires once per real gap | So the research measures the idea, not a bug |
| **Cost filter, candle combining, position sizing, data-store merging, brain-settings fingerprint** | Unit-level guarantees for each piece |

![Test run](docs/images/tests.svg)

## Screenshots

**A comparison run on real MES history:** the ML filter against taking every signal, with a breakdown by strategy, by session window, and by year.

![compare run](docs/images/compare.svg)

**The HTML report it writes:**

<img alt="HTML backtest report" src="docs/images/report.png" width="640">

**The live paper trader's log.** The first two lines are from a real session start:

```
Connected to tastytrade: streaming /MESZ6 15m candles (real time)
Warmed up on 400 bars; trading from the bar after Fri 2026-11-20 16:45 ET
```

After that it writes one heartbeat line per candle, plus entries, exits and connection events. The format looks like this (the numbers here are illustrative):

```
Mon 10:30  candle closed 7101.25  (range 7092.00-7103.50)  in 1x long from 7094.75 (open P&L $+32.50)
```

## Run it yourself (no account needed)

```bash
git clone https://github.com/DeanTerrizzi/sp-futures-bot-case-study.git
cd sp-futures-bot-case-study
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover tests                       # the test suite
.venv/bin/python main.py compare --source synthetic                # an end-to-end run on generated data
```

Synthetic data only exercises the plumbing, so its results mean nothing. Live data needs a tastytrade account with API access, configured in a local `.env` file; see [`.env.example`](.env.example). That file is never committed.

## Project layout

```
main.py                 command line: backtest · compare · train · paper · status
mesbot/                 the bot (modules in the table above)
tests/                  51 offline tests
tools/                  docs screenshots/charts, and the script that publishes this sanitized public copy
docs/                   decisions, research write-up, images
```

This repository is a public copy of a private one. It's published by [`tools/publish.py`](tools/publish.py), which builds it only from committed files and leaves out credentials, account data, logs and trading history. Before every push it scans the copy for secrets and personal details.

## How it was built

I built this with Claude Code, an AI coding assistant, as a pair programmer. I set the goals and constraints: tastytrade data, the full futures session, paper trading only, and validation on years of data. I also reviewed the results and made the calls on what to try next. One example is moving the paper bot to 15-minute candles with a cost filter as a forward test. The commit history credits the assistant as co-author.

---

*Educational and research project. Paper trading only; nothing here is financial advice.*
