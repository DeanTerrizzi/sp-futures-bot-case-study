"""Market data: Yahoo Finance, your own CSV, or synthetic data for testing."""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "America/New_York"
COLS = ["open", "high", "low", "close", "volume"]


def futures_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep bars inside the CME session: Sunday 6 PM to Friday 5 PM ET, minus the daily 5-6 PM break."""
    idx = df.index
    t = idx.hour * 60 + idx.minute
    wd = idx.day_of_week
    in_break = (t >= 17 * 60) & (t < 18 * 60)
    weekend = (wd == 5) | ((wd == 4) & (t >= 17 * 60)) | ((wd == 6) & (t < 18 * 60))
    return df[~in_break & ~weekend]


def to_bars(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Combine finer candles into `minutes`-minute ones, labelled by their start time (9:30, 9:45, ...).
    Candles already that size or larger are returned as they are."""
    if len(df) < 3:
        return df
    step = pd.Series(df.index).diff().median()
    if step >= pd.Timedelta(minutes=minutes):
        return df
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return df.resample(f"{minutes}min", label="left", closed="left").agg(agg).dropna(subset=["close"])


def _to_5m(df: pd.DataFrame) -> pd.DataFrame:
    return to_bars(df, 5)


def fetch_yahoo(ticker: str = "MES=F", period: str = "60d", interval: str = "5m") -> pd.DataFrame:
    """Yahoo keeps only ~60 days of 5-minute history, and quotes are delayed."""
    import yfinance as yf

    raw = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    if raw.empty:
        raise RuntimeError(f"No data returned from Yahoo for {ticker}")
    df = raw.rename(columns=str.lower)[COLS].copy()
    df.index = df.index.tz_convert(TZ) if df.index.tz else df.index.tz_localize(TZ)
    return futures_hours(df.dropna(subset=["close"]))


def load_csv(path: str) -> pd.DataFrame:
    """CSV with a datetime column (datetime/timestamp/date/time) and open, high, low, close[, volume].
    Naive timestamps are assumed to be US/Eastern. Bars finer than 5m are resampled to 5m."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next((c for c in ("datetime", "timestamp", "date", "time") if c in df.columns), None)
    if tcol is None:
        raise ValueError("CSV needs a datetime/timestamp column")
    if "date" in df.columns and "time" in df.columns and tcol == "date":
        ts = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
    else:
        ts = pd.to_datetime(df[tcol])
    df.index = pd.DatetimeIndex(ts)
    df.index = df.index.tz_convert(TZ) if df.index.tz else df.index.tz_localize(TZ)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[COLS].astype(float).sort_index()
    return futures_hours(_to_5m(df))


def synthetic(days: int = 120, seed: int = 7, start_price: float = 5000.0) -> pd.DataFrame:
    """Random-walk 5m RTH bars with changing trend/volatility regimes. ONLY for testing the plumbing -
    results on this data say nothing about real markets."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=days)
    rows, price = [], start_price
    for d in dates:
        drift = rng.normal(0, 0.00025)
        vol = abs(rng.normal(0.0011, 0.0004)) + 0.0003
        price *= 1 + rng.normal(0, 0.004)  # overnight gap
        for k in range(78):
            ts = pd.Timestamp(d.date()).tz_localize(TZ) + pd.Timedelta(minutes=9 * 60 + 30 + 5 * k)
            u_shape = 1.6 if k < 6 or k > 70 else 1.0
            ret = drift + rng.normal(0, vol * u_shape)
            o = price
            c = o * (1 + ret)
            h = max(o, c) * (1 + abs(rng.normal(0, vol * 0.4)))
            l = min(o, c) * (1 - abs(rng.normal(0, vol * 0.4)))
            q = lambda x: round(x * 4) / 4
            rows.append((ts, q(o), q(h), q(l), q(c), float(rng.integers(2000, 9000) * u_shape)))
            price = c
    return pd.DataFrame(rows, columns=["ts"] + COLS).set_index("ts")
