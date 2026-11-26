# Research write-up: do these strategies make money after costs?

**Short answer: no, not reliably.** This write-up covers how that was tested, what was tried to fix it, and how the next step guards against fooling ourselves.

All results are walk-forward and use the same engine as the live bot ([decision 1](DECISIONS.md#1-one-engine-for-backtests-and-live-paper-trading)). Fills are pessimistic: next-bar open, 1 tick of slippage per side, $0.85 commission per side, and the stop counts first when a bar touches both stop and target. Results are in **R**, the profit or loss of a trade divided by the amount it risked, after costs.

## Data

| Dataset | Covers | How close to real MES |
|---|---|---|
| Real MES, from tastytrade | 59 sessions, Sep 14 to Nov 20, 2026, full futures hours | It is MES |
| SPY minute bars ×10, from Alpaca | Jan 2023 to Nov 2026, 9:30 AM–4 PM only | 5-minute moves correlate 0.998 with MES; bar ranges 97% of MES's |
| Dukascopy US500, a CFD on the S&P 500 index | Jan 1 to Apr 12, 2023, full hours | 5-minute moves correlate 0.998 with SPY ×10; bar ranges 98% |

The broker's 5-minute history only reaches back about 3 months, so the stand-ins are what make a multi-year test possible. Dukascopy's free server started refusing requests partway through the download. It wasn't worked around, so that dataset is short.

## 1. The original setup loses money

On 4 years of daytime SPY data, the 5-minute strategies produced **2,444 signals**:

| | Trades | Net P&L on $10k | Profit factor | Max drawdown |
|---|---|---|---|---|
| Every signal | 1,365 | −$5,115 (−51%) | 0.89 | −64% |
| ML-filtered | 1,254 | −$5,038 (−50%) | 0.88 | −64% |

- **By year (average R per signal):** 2023 −0.09, 2024 −0.12, 2025 −0.14, 2026 +0.05. The strategies lost in three of four years.
- **Before costs, the trades roughly break even,** at +0.03R ± 0.03R. Costs take about 0.11R per trade, which makes them net losers.
- **The ML filter's walk-forward AUC was 0.51,** no better than chance, so it correctly declined to filter.

## 2. Why: costs relative to stop size

Stops are set from recent volatility (ATR). Overnight markets are quiet, so overnight stops come out about 2.5× tighter. The same ~$4.20 round trip per contract then takes a much bigger share of each trade:

| | Window | Avg stop | Costs per trade | Edge before costs | After costs |
|---|---|---|---|---|---|
| Dukascopy, Jan–Apr 2023 | Day | 8.5 pts | 0.12R | +0.05R | −0.08R |
| | Overnight | 3.4 pts | 0.31R | +0.02R | −0.29R |
| Real MES, Sep–Nov 2026 | Day | 12.9 pts | 0.08R | +0.08R | +0.01R |
| | Overnight | 6.1 pts | 0.16R | +0.09R | −0.08R |

The setups have about the same small edge before costs in both windows. The difference is the costs.

## 3. Two fixes, tested on every dataset

- **Cost filter.** Skip any signal whose costs would exceed 0.1R, which means stops of at least 8.4 points. The 0.1R limit was **fixed before running these tests**, based on the cost table above.
- **15-minute bars.** The same strategies on slower candles, so stops come out wider.

Net P&L on $10k, every signal taken:

| | 5-min | 5-min + cost filter | 15-min | 15-min + cost filter |
|---|---|---|---|---|
| Real MES, full session | −7.5% | −7.6% | +0.9% | **+12.8%** |
| Real MES, daytime only | +1.2% | −2.1% | **+10.1%** | +9.6% |
| SPY ×10, 4 years, daytime | −51% | **−12%** | −25% | −16% |
| Dukascopy, full session | −39% | **−9%** | −16% | −14% |
| Dukascopy, daytime only | −11% | **−6%** | −8% | −7% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/edge-dark.png">
  <img alt="Average R per signal with 95% intervals for each setup: on 4 years of data every interval sits below or across zero; on the 59 MES sessions they are wide and cross zero" src="images/edge-light.png">
</picture>

**Reading it:**

- **Neither fix produced a profitable strategy on years of data.** Every combination lost on the 4-year SPY set and on Dukascopy.
- **The cost filter loses money more slowly.** It cut the losses on the long datasets by half to three-quarters, by paying costs on fewer trades. The edge before costs barely moved (+0.03R), and the average per signal stayed negative (−0.04R ± 0.04R on SPY).
- **The limit isn't a robust setting.** With limits of 0.05R, 0.1R, 0.15R and 0.2R on SPY 5-minute bars, the results were −11%, −12%, −56% and −52%. A real effect would change smoothly with the limit, not jump.
- **The 15-minute result on real MES is mostly one month.** November averaged +0.77R per signal (26 signals); September was negative and October flat.
- **It also fails a same-weeks check.**
  - **15-minute bars:** over the same Sep–Nov weeks, SPY averaged −0.06R per signal while real MES averaged +0.19R.
  - **5-minute bars:** the two agree (−0.01R vs −0.02R).
  - **Why they differ on 15-minute bars:** overnight candles feed the indicators, and the daytime-only SPY data has none.
  - **The cross-check:** Dukascopy does have overnight candles, and 15-minute bars lost there too.
- **Statistically, it's indistinguishable from luck.** The best setup averaged +0.15R ± 0.11R per signal on MES, a t-statistic of about 1.4. That's far from significant, and even more so after trying several setups.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/equity-mes-dark.png">
  <img alt="Equity curves for the four setups over 59 sessions of real MES" src="images/equity-mes-light.png">
</picture>

## 4. Decision: forward test, not "it works"

The live paper bot now runs the setup that looked best on real MES: 15-minute candles with the cost filter. Every new session is data the setup was never chosen on, which makes it the honest out-of-sample test that the backtests can't be.

The expectation, stated in advance: it will probably give back some or all of the backtest gain.

Going live with real money would need all of these:

1. A forward-test track record of a few hundred trades, not a few dozen.
2. An edge that's statistically distinguishable from zero.
3. Order handling built and tested separately. Today the bot has no order code at all.

## 5. Four more ideas, under rules fixed in advance (Nov 26, 2026)

With the forward test running unchanged, four more ideas were tried **on backtests only**. The rules were written down before anything was run ([`tools/research.py`](../tools/research.py)):

- **Development:** SPY ×10 2023–2024. The variants are compared here.
- **Holdout 1:** SPY ×10 2025–2026. **Holdout 2:** Dukascopy Jan–Apr 2023, full hours. Neither was looked at until the end.
- **Reference:** real MES Sep–Nov 2026. Reported, but never used to choose.
- **To pass,** a variant must beat the current setup on development **and** average above zero per signal on **both** holdouts. Passing would earn a forward test of its own, not a switch in the live bot.

Every run uses the live settings (15-minute bars, 0.1R cost filter), with every signal taken and the AI off. Each cell is the average R per signal ± its 95% interval, then the net P&L on $10k.

| Variant | SPY 2023–24 (dev) | SPY 2025–26 (holdout 1) | Dukascopy 2023 (holdout 2) | Real MES (reference) | Verdict |
|---|---|---|---|---|---|
| Current setup | −0.05 ± 0.10 (−5%) | −0.10 ± 0.09 (−12%) | −0.12 ± 0.23 (−14%) | +0.12 ± 0.20 (+14%) | the bar to beat |
| Breakeven stop at +1R | −0.06 ± 0.10 (−8%) | −0.07 ± 0.09 (−8%) | −0.09 ± 0.22 (−14%) | +0.11 ± 0.17 (+10%) | fails on development |
| Trailing stop, 1R behind | −0.06 ± 0.09 (−12%) | −0.07 ± 0.08 (−6%) | −0.11 ± 0.20 (−13%) | +0.15 ± 0.17 (+11%) | fails on development |
| 1.5× wider stops | +0.03 ± 0.08 (+15%) | −0.01 ± 0.08 (+4%) | −0.06 ± 0.16 (−2%) | +0.10 ± 0.17 (−3%) | fails on the holdouts |
| Add a gap-fill setup | −0.03 ± 0.08 (−1%) | −0.07 ± 0.08 (−19%) | −0.09 ± 0.20 (−9%) | +0.04 ± 0.18 (+2%) | fails on the holdouts |

**What it shows:**

- **Nothing passed.** On every holdout, every variant averages at or below zero, and every difference between variants sits well inside the noise.
- **Wider stops came closest,** consistent with the cost finding: wider stops mean costs take a smaller share. But it was still slightly negative on both holdouts.
- **The gap-fill setup on its own** averaged +0.02R on development, +0.01R on holdout 1 and −0.01R on holdout 2. That's zero, after 550 signals.
- **The live bot stays as it is.** The MES reference numbers differ slightly from section 3 because the saved MES history now includes the first forward-test week.

## 6. The forward-test scorecard

`python main.py forward` compares the live paper trades since the switch with what the backtest predicted for the same settings. That expectation, +0.17R per trade, was frozen before the test began. The scorecard shows two "normal luck" ranges for the total: one if the backtest is right, one if there's no edge at all. Both widen with the square root of the number of trades.

It won't give a verdict before 30 trades. Until there are a few hundred, the two ranges overlap almost completely, which is why a good or bad week shouldn't change anything. The evening notification includes a one-line version.

## Limitations

- **Stand-in data isn't the contract.** SPY and the Dukascopy CFD track the cash index: no futures basis, different volume, and SPY has no overnight session.
- **Slippage is a fixed assumption** (1 tick per side). Fast markets could be worse.
- **Small samples.** 59 real MES sessions and 3 months of Dukascopy data. Only the SPY set has thousands of signals.
- **Multiple comparisons.** Several setups were tried on the same data, so the best result is biased upward. The forward test is the remedy.

## Reproduce

```bash
.venv/bin/python main.py compare --source spy --since 2023-01-01 --rth-only --bars 5 --max-cost 0
.venv/bin/python main.py compare --source spy --since 2023-01-01 --rth-only --bars 15 --max-cost 0.1
.venv/bin/python main.py compare --bars 15 --max-cost 0.1          # real MES (needs a tastytrade login)
.venv/bin/python tools/make_docs.py backtests && .venv/bin/python tools/make_docs.py charts
.venv/bin/python tools/research.py                              # section 5
.venv/bin/python main.py forward                                # section 6
```

The SPY and Dukascopy loaders read data downloaded separately (see [`mesbot/research_data.py`](../mesbot/research_data.py)). No market data is included in this repository.
