"""Years of S&P 500 intraday history for research backtests (stand-ins for MES, which has no free
multi-year intraday history):

  dukascopy - Dukascopy's free minute candles for its US500 index CFD (USA500IDXUSD), back to 2020
              and earlier. It trades nearly the same hours as the futures, so it covers overnight
              too. Its prices are the cash index (no futures basis) and its volume is Dukascopy's own,
              so it's a stand-in: `compare_to_mes` checks how closely it tracks real MES.
  spy       - The SPY bot's minute candles from Alpaca (since Jan 2023), x10 to index points.
              Stock-market hours only (9:30-4), with real exchange volume.

Downloaded day files are cached in data/dukascopy/ (the first download takes a few minutes).
Never used for paper trading - only for backtests.
"""
from __future__ import annotations

import lzma
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import COLS, TZ, _to_5m, futures_hours

DUKA_URL = "https://datafeed.dukascopy.com/datafeed/{inst}/{y:04d}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"
DUKA_INSTRUMENT = "USA500IDXUSD"
DUKA_CACHE = Path("data/dukascopy") / DUKA_INSTRUMENT
DUKA_RECORD = np.dtype([("t", ">i4"), ("open", ">i4"), ("close", ">i4"), ("low", ">i4"), ("high", ">i4"),
                        ("volume", ">f4")])
SPY_HISTORY = Path("../spy-0dte-bot/data/history/alpaca/SPY")


# --- Dukascopy ---


def _duka_day(day: date, retries: int = 5) -> bytes | None:
    """One UTC day of minute candles (compressed), cached. b"" for a day with none; None if the
    server wouldn't give it (it's slow when busy) - it's tried again on the next run."""
    path = DUKA_CACHE / f"{day:%Y}" / f"{day}.bi5"
    if path.exists():
        return path.read_bytes()
    url = DUKA_URL.format(inst=DUKA_INSTRUMENT, y=day.year, m=day.month - 1, d=day.day)  # months from 0
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research backtest)"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                raw = response.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raw = b""
                break
            time.sleep(5 * 2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5 * 2 ** attempt)
    else:
        return None
    if day < datetime.now(timezone.utc).date() - timedelta(days=1):  # only finished days are kept
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def _decode(day: date, raw: bytes) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=COLS)
    rec = np.frombuffer(lzma.decompress(raw), dtype=DUKA_RECORD)
    start = pd.Timestamp(day, tz="UTC")
    df = pd.DataFrame({
        "open": rec["open"] / 1000.0, "high": rec["high"] / 1000.0, "low": rec["low"] / 1000.0,
        "close": rec["close"] / 1000.0, "volume": rec["volume"].astype(float),
    }, index=start + pd.to_timedelta(rec["t"].astype(np.int64), unit="s"))
    return df[df["volume"] > 0]  # minutes with no ticks (market closed) carry the last price, flat


PAUSE = 1.0        # seconds between downloads: one at a time, politely (a burst got this connection throttled)
GIVE_UP_AFTER = 5  # failed days in a row: the server isn't answering - stop and say so


def download(days: list[date], log=print) -> dict[date, bytes | None]:
    """Cached days straight away; the rest one at a time. Stops early if the server stops answering
    (what's cached so far is kept, and the next run carries on from there)."""
    got: dict[date, bytes | None] = {}
    missing = [d for d in days if not (DUKA_CACHE / f"{d:%Y}" / f"{d}.bi5").exists()]
    if missing:
        log(f"Downloading {len(missing):,} days of Dukascopy US500 minute candles, one at a time "
            f"(cached for next time)...")
    in_a_row = 0
    for k, d in enumerate(days, 1):
        cached = (DUKA_CACHE / f"{d:%Y}" / f"{d}.bi5").exists()
        got[d] = raw = _duka_day(d, retries=2)
        if not cached:
            in_a_row = in_a_row + 1 if raw is None else 0
            if in_a_row >= GIVE_UP_AFTER:
                log(f"  Dukascopy's server isn't answering ({in_a_row} days in a row failed). Stopped at {d}; "
                    "try again later - the days already downloaded are kept.")
                break
            time.sleep(PAUSE)
        if missing and k % 100 == 0:
            log(f"  {k:,}/{len(days):,} days ({d})")
    return got


def dukascopy(since: date, until: date | None = None, log=print) -> pd.DataFrame:
    """5-minute bars in the futures session hours, New York time, since `since`."""
    until = until or datetime.now(timezone.utc).date()
    days = [since + timedelta(days=k) for k in range((until - since).days + 1)]
    days = [d for d in days if d.weekday() != 5]  # nothing trades on a Saturday (UTC)
    raws = download(days, log)
    frames = [_decode(d, r) for d, r in raws.items() if r]
    if not frames:
        raise SystemExit("No Dukascopy data downloaded yet (server not answering) - try again later.")
    df = pd.concat(frames).sort_index()
    df.index = df.index.tz_convert(TZ)
    df = futures_hours(_to_5m(df[~df.index.duplicated()]))
    return df[df["volume"] > 0]


# --- SPY (from the SPY bot's saved Alpaca history) ---


def spy_x10(folder: Path = SPY_HISTORY) -> pd.DataFrame:
    """SPY minute candles x10 (about the S&P 500 index), 9:30 AM-4:00 PM ET, as 5-minute bars."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No SPY minute files in {folder}")
    df = pd.concat(pd.read_csv(f, usecols=["start", *COLS]) for f in files)
    df.index = pd.to_datetime(df.pop("start"), utc=True).dt.tz_convert(TZ)
    df = df[~df.index.duplicated()].sort_index()
    df[["open", "high", "low", "close"]] *= 10
    df = _to_5m(df)
    minutes = df.index.hour * 60 + df.index.minute
    return df[(minutes >= 9 * 60 + 30) & (minutes < 16 * 60)]


# --- how good a stand-in is it? ---


def compare_to_mes(proxy: pd.DataFrame, mes: pd.DataFrame) -> str:
    """How closely a stand-in's 5-minute moves track real MES over the bars both have."""
    both = proxy[["close"]].rename(columns={"close": "close_proxy"}).join(
        mes[["close"]].rename(columns={"close": "close_mes"}), how="inner")
    if len(both) < 100:
        return "not enough overlap with saved MES bars to compare"
    r = both.pct_change().dropna()
    r = r[(r.abs() < 0.02).all(axis=1)]  # drop contract-roll jumps
    corr = r["close_proxy"].corr(r["close_mes"])
    hl = (proxy["high"] - proxy["low"]).reindex(both.index).mean() / (mes["high"] - mes["low"]).reindex(both.index).mean()
    days = pd.Series(both.index.date).nunique()
    return (f"{len(both):,} shared 5-min bars over {days} days: correlation of 5-min moves {corr:.3f}, "
            f"bar ranges {hl:.0%} of MES's")
