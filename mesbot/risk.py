"""Position sizing and circuit breakers."""
from __future__ import annotations

import math

from .config import ContractSpec, RiskConfig


class RiskManager:
    def __init__(self, cfg: RiskConfig, spec: ContractSpec):
        self.cfg, self.spec = cfg, spec
        self.day = None
        self.day_start_equity = cfg.starting_equity
        self.day_pnl = 0.0
        self.trades_today = 0
        self.consec_losses = 0

    def new_day(self, day, equity: float) -> None:
        self.day, self.day_start_equity = day, equity
        self.day_pnl, self.trades_today, self.consec_losses = 0.0, 0, 0

    def can_trade(self, equity: float) -> tuple[bool, str]:
        if equity <= 0:
            return False, "account depleted"
        if self.day_pnl <= -self.cfg.daily_loss_limit_pct * self.day_start_equity:
            return False, "daily loss limit hit"
        if self.trades_today >= self.cfg.max_trades_per_day:
            return False, "max trades for today"
        if self.consec_losses >= self.cfg.max_consecutive_losses:
            return False, "too many losses in a row today"
        return True, ""

    def size(self, equity: float, stop_dist: float) -> int:
        """Contracts such that hitting the stop (plus costs) loses at most risk_per_trade_pct of equity."""
        s = self.spec
        risk_per_contract = (stop_dist + 2 * s.slippage) * s.point_value + 2 * s.commission_per_side
        budget = equity * self.cfg.risk_per_trade_pct
        return max(0, min(self.cfg.max_contracts, math.floor(budget / risk_per_contract)))

    def on_entry(self) -> None:
        self.trades_today += 1

    def on_exit(self, pnl: float) -> None:
        self.day_pnl += pnl
        self.consec_losses = self.consec_losses + 1 if pnl <= 0 else 0
