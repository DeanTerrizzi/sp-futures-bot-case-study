"""Saved candle history. Data feeds only reach back so far, so every fetch is merged into
data/candles/MES_5m.csv and backtests use everything saved - the history (and what the AI
can learn from) grows each time you run the bot."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import COLS, TZ

STORE = Path("data/candles/MES_5m_all_hours.csv")  # the whole futures session (MES_5m.csv: older, 9:30-4 only)
PREFERENCE = {"tastytrade": 0, "csv": 1, "yahoo": 2}  # on overlapping bars keep the best source


def load(path: Path = STORE) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLS + ["source", "contract"], index=pd.DatetimeIndex([], tz=TZ))
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.pop("ts"), utc=True).dt.tz_convert(TZ)
    df.index.name = "ts"
    return df


def merge(new: pd.DataFrame, source: str, contract: str = "", path: Path = STORE) -> pd.DataFrame:
    """Add bars to the store and return the whole saved history (OHLCV columns)."""
    old = load(path)
    new = new[COLS].copy()
    new["source"], new["contract"] = source, contract
    both = pd.concat([old, new]) if len(old) else new
    both.index.name = "ts"
    both["_rank"] = both["source"].map(PREFERENCE).fillna(9)
    both = both.reset_index().sort_values(["ts", "_rank"]).drop_duplicates("ts", keep="first")
    both = both.drop(columns="_rank").set_index("ts").sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    out = both.copy()
    out.index = out.index.tz_convert("UTC")
    out.to_csv(path, index_label="ts")
    return both


def summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "saved history: none"
    days = pd.Series(df.index.date).nunique()
    by = df["source"].value_counts().to_dict() if "source" in df else {}
    return f"saved history: {days} trading days, {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d} {by}"
