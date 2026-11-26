# Technical decisions

These are the decisions that shaped the bot. Each entry gives the problem, what was chosen, why, and what it costs.

---

## 1. One engine for backtests and live paper trading

**Problem.** Backtests are often written as vectorized research code, and the live system is written separately. The two drift apart, and backtest results stop describing what the live system does.

**Decision.** There is one event loop, `Engine.on_bar(rows, i)`. The backtester calls it for each historical bar. The paper trader calls it for each bar as it closes on the live stream. Each call:

1. Fills orders from the previous bar at this bar's open.
2. Checks exits.
3. Generates new signals from this bar's close.

**Why.** Results carry over by construction, and a bug fixed in one mode is fixed in both.

**Cost.** Bar-by-bar Python is slower than vectorized pandas. Four years of 5-minute bars take several minutes. Columns are kept as NumPy arrays, and rows are built only when they're read (`backtest.Rows`), which keeps memory flat.

---

## 2. Pessimistic fills

**Decision.**

- **Entries** fill at the next bar's open plus 1 tick of slippage.
- **Stops** fill with 1 tick of slippage. A gap through the stop fills at the gap price.
- **Commission** is $0.85 per side.
- **A bar that touches both the stop and the target** counts as a stop.

**Why.** Every approximation is resolved against the strategy, so a backtest can only overstate losses, not profits.

**Cost.** Real results could be slightly better than the backtest. That's the right direction to be wrong in.

---

## 3. The ML filter learns from every signal, including the ones it skipped

**Problem.** A filter that learns only from the trades it took has biased training data. Once it starts rejecting a kind of trade, it never sees how that kind would have turned out.

**Decision.** Every signal is followed to its exit as a "shadow" trade, and its outcome is recorded in R (multiples of the amount risked, after costs) whether or not it was traded.

**Why.** The training data then doesn't depend on the model's own past decisions.

**Cost.** Shadow trades are simulated, so they share the backtest's fill assumptions.

---

## 4. The model has to earn the right to filter

**Decision.**

- **Models:** logistic regression below 400 outcomes, gradient-boosted trees above. Both are kept small and heavily regularized.
- **Trust gate:** walk-forward validation (`TimeSeriesSplit`: always train on the past and test on the future) must reach AUC ≥ 0.55. Until it does, the model is ignored entirely. Its scores can't even change which signal is preferred.
- **Once trusted:** a trade is taken only if expected value is at least +0.05R. EV = P(win) × average win − P(loss) × average loss.

**Why.** On noisy financial data, a model that's no better than a coin flip still produces confident-looking probabilities. Gating on out-of-sample skill stops it from doing harm.

**Outcome.** The model has never passed the gate: AUC was 0.50–0.52 on every dataset. The tests show it does pass on data with a real planted pattern, so the gate is doing its job.

---

## 5. Bench a strategy on statistics, not streaks

**Decision.** A strategy is benched when the mean of its last 50 outcomes has a t-statistic below −2 (minimum 30 outcomes). It comes back when its shadow results recover.

**Why.** An earlier rule benched a strategy whenever its recent average fell below a fixed threshold. It fired on ordinary bad luck and made backtest results worse. Strategies with a real edge still have long losing runs, so a rule has to ask whether a run is more than chance.

---

## 6. A futures-session clock

**Problem.** CME equity futures trade from Sunday 6 PM to Friday 5 PM ET, with a break from 5 to 6 PM every day. Calendar-day logic splits a trading session across two dates.

**Decision.** A bar's session date is its wall-clock time plus 6 hours. That puts 6 PM in the next day's session, so Sunday evening opens Monday's. Times are counted in minutes since the 6 PM open.

- **Session state:** VWAP, daily limits and the opening range reset per session.
- **Flat:** positions close on the bar that contains 4:55 PM, so the bot is always flat before the break.
- **Holidays and early closes:** taken from the exchange calendar through the broker API, with the regular schedule as a fallback.

**Tested.** Session labels, flat before every break on 5- and 15-minute bars, Thanksgiving's early close, and Christmas.

---

## 7. Keep running through sleep, outages and restarts

**Problem.** The bot runs on a laptop. If the lid closes overnight the process freezes, and on wake there are hours of missed bars.

**Decision.**

- **Scheduling:** launchd starts the supervisor every minute and on wake. A file lock prevents duplicates. Per-session marker files record what's already done.
- **Sleep:** `caffeinate` holds off idle sleep while the trader runs.
- **On wake:** missed bars are replayed for exits only, the way a broker's resting stop and target orders would have worked. No new trades are placed on stale prices.
- **Slept through a 5 PM close:** the bot closes out that session and moves straight on to the next one.
- **Restarts:** open trades and the session's risk counters are written to disk after every candle, atomically (write a temporary file, then rename). A restarted trader puts them back and replays the missed candles for exits only. This was added after a real overnight macOS-update restart dropped an open paper trade, which would have quietly skewed the forward test.
- **Internet outages:** network errors (timeouts, DNS failures, dropped websockets) are retried indefinitely with backoff, logged every 5 minutes rather than on every retry, with one alert after 5 minutes and one on recovery. Other errors, such as a rejected login, still give up after 8 tries, so the supervisor can alert. Before this, a 20-minute outage meant 19 crash-and-restart cycles.
- **Power:** the trader warns once per unplugging if the Mac is on battery, because a laptop on battery sleeps, and no software can stop that.

---

## 8. Read-only broker access

**Decision.** The tastytrade SDK is used only for market data, contract lookup and exchange hours. Fills are simulated, and no code path can place an order. Credentials live in a local `.env` file that git ignores.

**Why.** The bot isn't proven, so it isn't allowed to touch money. Going live would mean adding bracket orders (entry + stop + target) on purpose, after a forward test.

---

## 9. A candle store that grows, and "resample on read"

**Decision.** Every fetch merges into one 5-minute CSV store. Where two sources have the same bar, tastytrade's copy beats Yahoo's. The strategies' bar size (5 or 15 minutes) is applied when the store is read, so stored history never has to be re-downloaded.

**Why.** The broker's history only reaches back about 3 months, so saving every session is how the dataset grows. The live stream's own 15-minute candles were checked against candles combined from stored 5-minute ones: 192 of 192 matched exactly.

---

## 10. Years of validation from stand-in data, checked before trusted

**Problem.** There is no free multi-year intraday history for MES.

**Decision.** Two stand-ins are used:

- **SPY minute bars ×10,** 2023–2026, daytime only.
- **Dukascopy's US500 minute candles,** full futures hours.

Each is scored against real MES over the bars they share before it's used (`research_data.compare_to_mes`): 5-minute moves correlate at 0.998, and bar ranges are 97–98% of MES's.

**Also.** The Dukascopy downloader fetches one day at a time with pauses, caches every day, and stops when the server refuses. When the server did start refusing, the download stopped there and the work went on with the data already saved.

---

## 11. Changing the strategy without fooling yourself

**Problem.** After seeing that costs were the problem, it's easy to tune a filter until the backtest looks good.

**Decision.**

- **Limit fixed in advance:** the cost-filter limit (0.1R) was stated before the tests were run.
- **Sensitivity sweep:** 0.05R, 0.15R and 0.2R were also run. The results jumped around with no pattern, which is a sign the limit isn't a robust setting.
- **Forward test:** the best-looking setup (15-minute bars with the filter) went to the paper bot as a forward test on unseen data, rather than being declared a success.

**Safeguard.** The AI's saved state records the settings it learned under (`BotConfig.brain_settings()`). If the settings change without a retrain, the bot starts fresh rather than mixing outcomes from different setups.

---

## 12. Observability for an unattended process

**Decision.**

- **Heartbeat:** one log line per candle (close, range, position and open P&L).
- **Alerts:** a notification on every paper entry and exit, plus a daily summary in the 5 PM break.
- **Crashes:** a crash alert after three crashes in a row.
- **Connection errors:** logged with the real cause, unwrapped from the SDK's exception groups.
- **Reconnects:** after a dropped stream, the old listener is cancelled before reconnecting. A test reproduces exactly that failure.
