"""All tunable settings in one place."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ContractSpec:
    symbol: str = "MES"
    yahoo_ticker: str = "MES=F"
    point_value: float = 5.0           # $ per S&P index point for Micro E-mini
    tick_size: float = 0.25            # 1 tick = $1.25
    commission_per_side: float = 0.85  # $ per contract per side (broker + exchange + NFA) - set to yours
    slippage_ticks: int = 1            # assumed slippage on market/stop orders, per side

    @property
    def slippage(self) -> float:
        return self.slippage_ticks * self.tick_size

    @property
    def round_trip_cost(self) -> float:
        """$ per contract to get in and out: commissions plus slippage on both sides ($4.20 by default)."""
        return 2 * self.commission_per_side + 2 * self.slippage * self.point_value


@dataclass
class RiskConfig:
    starting_equity: float = 10_000.0
    risk_per_trade_pct: float = 0.01      # risk 1% of equity per trade (stop distance x contracts)
    max_contracts: int = 3
    daily_loss_limit_pct: float = 0.03    # stop trading for the day after -3%
    max_trades_per_day: int = 4
    max_consecutive_losses: int = 3       # per day
    # Skip a signal when its round-trip costs would take more than this share of the risk (stop):
    # 0.10 = costs at most 0.1R, i.e. stops of at least 8.4 points on MES. None = no cost filter.
    max_cost_r: Optional[float] = 0.10


@dataclass
class SessionConfig:
    """The CME futures session: 6:00 PM ET to 5:00 PM ET the next day, Sunday evening to Friday,
    with a one-hour break 5-6 PM. Each session is one trading day (the 6 PM open belongs to the
    next day). "minute" = minutes since the 6 PM open: 9:30 AM = 930, 4:55 PM = 1375."""
    timezone: str = "America/New_York"
    first_entry_minute: int = 60          # no new entries in the first hour after the 6 PM reopen
    last_entry_minute: int = 1350         # no new entries after 4:30 PM
    flatten_minute: int = 1375            # exit everything on the 4:55 PM bar: flat before the daily break
    rth_only: bool = False                # True: entries only 10:00 AM-3:30 PM ET (the stock-market day)
    opening_range_minutes: int = 30       # ORB uses the 9:30-10:00 AM range


@dataclass
class ExitConfig:
    """How open trades are managed after entry (the research variants; see docs/RESULTS.md).
    "fixed": the strategy's stop and target, untouched (the live bot).
    "breakeven": once a trade has gone `trigger_r` in our favour, its stop moves to the entry price.
    "trail": from then on the stop follows the best price, `trigger_r` behind it (the target stays)."""
    mode: str = "fixed"
    trigger_r: float = 1.0
    stop_scale: float = 1.0  # multiplies every strategy's stop and target distance (1.5 = 50% wider)


DEFAULT_STRATEGIES = ("orb", "vwap_revert", "trend_pullback")


@dataclass
class LearnerConfig:
    min_samples: int = 100       # signals with known outcomes before the model is used
    retrain_every: int = 10      # retrain after this many new outcomes
    max_samples: int = 3000      # train on the most recent N outcomes (markets change)
    min_ev_r: float = 0.05       # take a trade only if expected value >= +0.05R after costs
    min_auc: float = 0.55        # the model is only trusted if walk-forward AUC beats this
    # strategy "cold streak" gate: bench a strategy only when its last N outcomes are *statistically*
    # negative (t-stat of mean R below gate_t_stat). Plain losing streaks are mostly noise.
    gate_lookback: int = 50
    gate_min_trades: int = 30
    gate_t_stat: float = -2.0


@dataclass
class BotConfig:
    contract: ContractSpec = field(default_factory=ContractSpec)
    risk: RiskConfig = field(default_factory=RiskConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    exits: ExitConfig = field(default_factory=ExitConfig)
    strategies: tuple = DEFAULT_STRATEGIES  # add "gap_fill" to try the gap-fill setup
    # Candle size the strategies run on: 5 or 15. History is saved as 5m candles and combined as needed.
    # 15 with max_cost_r 0.10 since Nov 22, 2026: a paper forward test (5 and None were the original settings).
    # After changing either, run `main.py train` and reinstall the service.
    bar_minutes: int = 15
    # When the bot started paper trading with these settings (the forward test; see mesbot/forward.py).
    # Change it to the next session's 6 PM whenever bar_minutes or max_cost_r change.
    forward_start: str = "2026-11-22 18:00"

    def brain_settings(self) -> dict:
        """What the AI's outcomes depend on: a brain that learned with other values doesn't fit."""
        settings = {"bar_minutes": self.bar_minutes, "max_cost_r": self.risk.max_cost_r}
        if self.exits != ExitConfig():
            settings["exits"] = vars(self.exits).copy()
        if tuple(self.strategies) != DEFAULT_STRATEGIES:
            settings["strategies"] = list(self.strategies)
        return settings
