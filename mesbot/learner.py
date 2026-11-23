"""The bot's built-in AI.

How it learns:
  * EVERY signal a strategy produces is followed to its outcome (in R = multiples of the risk taken, after
    costs), including signals the bot chose not to trade. That avoids the classic trap where a filter stops
    learning about the trades it rejects.
  * A model predicts P(trade makes money) from the market context at signal time.
    It is retrained every few outcomes on the most recent history, so it adapts as markets change.
  * Expected value = P(win) * avg win R - P(lose) * avg loss R. A trade is only taken if EV >= min_ev_r.
  * Honesty check: the model is scored with walk-forward cross-validation. If it cannot beat a coin flip
    (AUC < min_auc) it is NOT allowed to filter trades - you get the base strategies plus the bench gate.
  * Bench gate: a strategy whose recent outcomes are *statistically* negative (t-stat of the mean of its last
    gate_lookback outcomes below gate_t_stat) is benched until its shadow results recover. Plain losing
    streaks are mostly noise, so they don't bench anything.
"""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import LearnerConfig
from .indicators import is_rth
from .strategies import STRATEGY_NAMES, Signal

FEATURES = [
    "is_orb", "is_vwap_revert", "is_trend_pullback", "direction", "atr_pct", "adx", "rsi_dir",
    "vwap_dist", "ema_trend", "ema_slope", "minute", "is_rth", "or_range", "day_move", "prev_move",
    "vol_ratio", "rr",
]


def build_features(r: dict, sig: Signal) -> dict:
    d, a = sig.direction, max(r["atr"], 1e-9)

    def num(x):
        return 0.0 if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    f = {
        "is_orb": float(sig.strategy == "orb"),
        "is_vwap_revert": float(sig.strategy == "vwap_revert"),
        "is_trend_pullback": float(sig.strategy == "trend_pullback"),
        "direction": float(d),
        "atr_pct": a / r["close"] * 100,
        "adx": num(r["adx"]),
        "rsi_dir": (num(r["rsi"]) - 50) * d,
        "vwap_dist": num((r["close"] - r["vwap"]) / a) * d,
        "ema_trend": num((r["ema20"] - r["ema50"]) / a) * d,
        "ema_slope": num(r["ema50_slope"] / a) * d,
        "minute": float(r["minute"]),                       # time of day: minutes since the 6 PM open
        "is_rth": float(is_rth(r["minute"])),                # during stock-market hours?
        "or_range": num((r["or_high"] - r["or_low"]) / a),
        "day_move": num((r["close"] - r["day_open"]) / a) * d,
        "prev_move": num(r["prev_session_move"] / a) * d,    # yesterday's session, with or against us
        "vol_ratio": num(r["volume"] / r["vol_ma"]) if num(r["vol_ma"]) > 0 else 1.0,
        "rr": sig.rr,
    }
    return {k: num(v) for k, v in f.items()}


def _describe(settings: dict) -> str:
    if not settings:
        return "settings not recorded"
    cost = settings.get("max_cost_r")
    return f"{settings.get('bar_minutes')}-minute bars, cost filter " + ("off" if cost is None else f"{cost:.2f}R")


@dataclass
class Decision:
    approved: bool
    p_win: Optional[float]
    ev: Optional[float]
    reason: str


class TradeLearner:
    def __init__(self, cfg: LearnerConfig, settings: Optional[dict] = None):
        self.cfg = cfg
        self.features = list(FEATURES)  # what its samples were recorded with
        self.settings = settings or {}   # the bot settings they came from (bar size, cost filter)
        self.samples: list[tuple[dict, float, str]] = []  # (features, R, strategy)
        self.model = None
        self.model_auc: Optional[float] = None
        self.model_ok = False
        self._since_fit = 0

    # ---------- learning ----------
    def add_outcome(self, features: dict, r_multiple: float, strategy: str) -> None:
        self.samples.append((features, float(r_multiple), strategy))
        if len(self.samples) > self.cfg.max_samples:
            self.samples = self.samples[-self.cfg.max_samples:]
        self._since_fit += 1
        # every 10 new outcomes at first; with thousands, every 5% of them (a few sessions' worth)
        every = max(self.cfg.retrain_every, len(self.samples) // 20)
        if len(self.samples) >= self.cfg.min_samples and (self.model is None or self._since_fit >= every):
            self.fit()

    def _xy(self):
        X = np.array([[f[k] for k in FEATURES] for f, _, _ in self.samples])
        y = np.array([1 if r > 0 else 0 for _, r, _ in self.samples])
        return X, y

    def _new_model(self, n: int):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if n < 400:  # small data: simple, heavily regularised model
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                              l2_regularization=1.0, min_samples_leaf=25)

    def fit(self) -> None:
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import TimeSeriesSplit

        self._since_fit = 0
        X, y = self._xy()
        if len(set(y)) < 2:
            self.model, self.model_ok = None, False
            return
        # walk-forward validation: always train on the past, test on the future
        oof_p, oof_y = [], []
        for tr, te in TimeSeriesSplit(n_splits=4).split(X):
            if len(set(y[tr])) < 2:
                continue
            m = self._new_model(len(tr)).fit(X[tr], y[tr])
            oof_p.extend(m.predict_proba(X[te])[:, 1])
            oof_y.extend(y[te])
        self.model_auc = roc_auc_score(oof_y, oof_p) if len(set(oof_y)) == 2 else None
        self.model_ok = self.model_auc is not None and self.model_auc >= self.cfg.min_auc
        self.model = self._new_model(len(X)).fit(X, y)

    # ---------- deciding ----------
    def _strategy_stats(self, strategy: str, rr: float):
        rs = [r for _, r, s in self.samples if s == strategy]
        recent = rs[-self.cfg.gate_lookback:]
        wins = [r for r in rs[-300:] if r > 0]
        losses = [-r for r in rs[-300:] if r <= 0]
        avg_win = float(np.mean(wins)) if len(wins) >= 5 else rr
        avg_loss = float(np.mean(losses)) if len(losses) >= 5 else 1.0
        return recent, avg_win, avg_loss

    def evaluate(self, sig: Signal) -> Decision:
        recent, avg_win, avg_loss = self._strategy_stats(sig.strategy, sig.rr)
        if len(recent) >= self.cfg.gate_min_trades:
            sd = float(np.std(recent, ddof=1)) or 1e-9
            t = float(np.mean(recent)) / (sd / np.sqrt(len(recent)))
            if t < self.cfg.gate_t_stat:
                return Decision(False, None, None,
                                f"benched: last {len(recent)} {sig.strategy} avg {np.mean(recent):+.2f}R (t={t:.1f})")
        if self.model is None:
            return Decision(True, None, None, f"learning ({len(self.samples)}/{self.cfg.min_samples} outcomes)")
        x = np.array([[sig.features[k] for k in FEATURES]])
        p = float(self.model.predict_proba(x)[0, 1])
        ev = p * avg_win - (1 - p) * avg_loss
        if not self.model_ok:
            auc = "n/a" if self.model_auc is None else f"{self.model_auc:.2f}"
            # untrusted model: don't let its numbers influence anything (not even which signal is preferred)
            return Decision(True, None, None, f"model not yet predictive (AUC {auc}, P(win) {p:.2f}) - not filtering")
        ok = ev >= self.cfg.min_ev_r
        return Decision(ok, p, ev, f"P(win)={p:.2f} EV={ev:+.2f}R" + ("" if ok else " below threshold"))

    # ---------- persistence ----------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path, settings: Optional[dict] = None) -> "TradeLearner":
        """`settings`: the bot's current BotConfig.brain_settings(); a brain that learned under
        different ones (e.g. 5-minute bars, now 15) is replaced by a fresh one."""
        with open(path, "rb") as fh:
            brain = pickle.load(fh)
        if getattr(brain, "features", None) != FEATURES:  # saved by an older version of the bot
            print("The saved AI brain was made by an older version of the bot; starting a fresh one "
                  "(run `main.py train` to rebuild it from saved history).")
            return TradeLearner(brain.cfg, settings)
        if settings is not None and getattr(brain, "settings", {}) != settings:
            print(f"The saved AI brain learned with other settings ({_describe(getattr(brain, 'settings', {}))}) "
                  f"than the bot now uses ({_describe(settings)}); starting a fresh one "
                  "(run `main.py train` to rebuild it from saved history).")
            return TradeLearner(brain.cfg, settings)
        return brain

    def status(self) -> str:
        auc = "n/a" if self.model_auc is None else f"{self.model_auc:.3f}"
        state = "ACTIVE (filtering trades)" if self.model_ok else ("trained, not trusted" if self.model else "warming up")
        by = {s: [r for _, r, st in self.samples if st == s] for s in STRATEGY_NAMES}
        lines = [f"AI brain: {len(self.samples)} outcomes learned | walk-forward AUC {auc} | {state}"
                 f" | {_describe(getattr(self, 'settings', {}))}"]
        for s, rs in by.items():
            if rs:
                lines.append(f"  {s:15s} n={len(rs):4d}  win%={np.mean([r > 0 for r in rs]) * 100:5.1f}  "
                             f"avgR={np.mean(rs):+.3f}  last30 avgR={np.mean(rs[-30:]):+.3f}")
        return "\n".join(lines)
