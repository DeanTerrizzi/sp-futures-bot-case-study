"""Indicators. Every column is causal: the value at a bar uses only that bar and earlier ones."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SessionConfig

RTH_OPEN_MINUTE = 930   # 9:30 AM, in minutes after the 6 PM futures open
RTH_LENGTH = 390        # 9:30 AM - 4:00 PM


def is_rth(minute: float) -> bool:
    return 0 <= minute - RTH_OPEN_MINUTE < RTH_LENGTH


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = true_range(df).ewm(alpha=1 / n, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / tr
    mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def prepare(df: pd.DataFrame, session: SessionConfig) -> pd.DataFrame:
    """Add all indicator columns used by strategies and the learner."""
    df = df.copy()
    idx = df.index
    df["ts"] = idx
    # Futures trading day: the session that opens at 6 PM belongs to the next day (Sunday 6 PM -> Monday).
    wall = idx.tz_localize(None) + pd.Timedelta(hours=6)  # 6 PM -> midnight
    df["date"] = wall.date
    df["minute"] = wall.hour * 60 + wall.minute            # minutes since the 6 PM open
    df["rth_minute"] = df["minute"] - RTH_OPEN_MINUTE       # minutes since 9:30 AM (negative overnight)
    g = df.groupby("date", sort=False)

    df["day_open"] = g["open"].transform("first")
    session_move = g["close"].last() - g["open"].first()
    df["prev_session_move"] = df["date"].map(session_move.shift(1))

    # The previous session's stock-market close (last bar before 4 PM), for the gap at the 9:30 open
    rth = (df["rth_minute"] >= 0) & (df["rth_minute"] < RTH_LENGTH)
    rth_close = df["close"].where(rth).groupby(df["date"], sort=False).last()
    df["prev_rth_close"] = df["date"].map(rth_close.shift(1))

    # Session VWAP and volume-weighted standard deviation
    vol = df["volume"].where(df["volume"] > 0, 1.0)
    tp = (df["high"] + df["low"] + df["close"]) / 3
    cv = vol.groupby(df["date"]).cumsum()
    cpv = (tp * vol).groupby(df["date"]).cumsum()
    cpv2 = (tp * tp * vol).groupby(df["date"]).cumsum()
    df["vwap"] = cpv / cv
    df["vwap_std"] = np.sqrt((cpv2 / cv - df["vwap"] ** 2).clip(lower=0))

    # Opening range of the 9:30 AM cash open, only visible once it has finished forming
    in_or = (df["rth_minute"] >= 0) & (df["rth_minute"] < session.opening_range_minutes)
    formed = df["rth_minute"] >= session.opening_range_minutes
    df["or_high"] = df["high"].where(in_or).groupby(df["date"]).transform("max").where(formed)
    df["or_low"] = df["low"].where(in_or).groupby(df["date"]).transform("min").where(formed)

    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["ema50_slope"] = df["ema50"] - df["ema50"].shift(5)
    df["atr"] = atr(df, 14)
    df["rsi"] = rsi(df["close"], 14)
    df["adx"] = adx(df, 14)
    df["vol_ma"] = df["volume"].rolling(20, min_periods=5).mean()
    # used only to force a flat position on half-days / data gaps in backtests
    df["last_bar"] = df["date"] != df["date"].shift(-1)
    return df.iloc[60:] if len(df) > 120 else df  # drop indicator warm-up (5 hours of bars)
