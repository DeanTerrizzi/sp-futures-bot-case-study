"""tastytrade market data for MES (read only - nothing here places orders).

Same connection as the SPY 0DTE bot: the `tastytrade` SDK with OAuth credentials from `.env`
(TT_SECRET + TT_REFRESH, created on my.tastytrade.com > Manage > My Profile > API > OAuth Applications).
Candles come from tastytrade's DXLink streamer, real time, for the front-month MES contract.
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from .data import COLS, TZ, futures_hours

ENV_FILE = Path(".env")


def load_env(path: Path = ENV_FILE) -> None:
    """Read KEY=value lines into the environment, without overriding what is already set."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def has_credentials() -> bool:
    load_env()
    return bool(os.environ.get("TT_SECRET") and os.environ.get("TT_REFRESH"))


def _quiet_sdk() -> None:
    logging.getLogger("tastytrade").setLevel(logging.WARNING)  # it logs every message otherwise


async def front_month(session, product: str = "MES"):
    """The most traded month (tastytrade's `active_month`), which rolls about a week before expiry."""
    from tastytrade.instruments import Future

    found = await Future.get(session, product_codes=[product])
    found = found if isinstance(found, list) else [found]
    live = [f for f in found if f.expiration_date >= date.today()]
    if not live:
        raise RuntimeError(f"tastytrade returned no live {product} contracts")
    return next((f for f in live if f.active_month), None) or min(live, key=lambda f: f.expiration_date)


def candle_row(c) -> tuple | None:
    """A DXLink candle as (start time, open, high, low, close, volume); None if prices aren't usable."""
    try:
        prices = [float(c.open), float(c.high), float(c.low), float(c.close)]
        vol = float(c.volume) if c.volume is not None else 0.0
    except (TypeError, ValueError):
        return None
    if any(math.isnan(p) or p <= 0 for p in prices):
        return None
    start = pd.Timestamp(c.time, unit="ms", tz="UTC").tz_convert(TZ)
    return (start, *prices, 0.0 if math.isnan(vol) else vol)


def rows_to_frame(rows: dict) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz=TZ))
    df = pd.DataFrame(sorted(rows.values()), columns=["ts"] + COLS).set_index("ts")
    return futures_hours(df)


async def _fetch(product: str, interval: str, since: datetime, quiet: float, limit: float):
    from tastytrade import DXLinkStreamer, Session
    from tastytrade.dxfeed import Candle

    load_env()
    _quiet_sdk()
    rows: dict = {}
    async with Session() as session, DXLinkStreamer(session) as streamer:
        front = await front_month(session, product)
        # all hours are requested; regular hours are cut out by the clock afterwards
        await streamer.subscribe_candle([front.streamer_symbol], interval, start_time=since,
                                        extended_trading_hours=True)
        loop = asyncio.get_running_loop()
        heard = [loop.time()]

        async def listen():
            async for c in streamer.listen(Candle):
                if (row := candle_row(c)) is not None:
                    if row[0] not in rows:
                        heard[0] = loop.time()
                    rows[row[0]] = row

        task = asyncio.create_task(listen())
        began = loop.time()
        # history arrives in bursts; it's done after `quiet` seconds with no new candle
        while loop.time() - heard[0] < quiet and loop.time() - began < limit:
            await asyncio.sleep(0.5)
        task.cancel()
    return front.symbol, rows


def fetch_history(product: str = "MES", days: int = 60, interval: str = "5m",
                  quiet: float = 8.0, limit: float = 240.0) -> tuple[str, pd.DataFrame]:
    """Closed RTH candles of the front-month contract, as far back as tastytrade's feed gives them."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    contract, rows = asyncio.run(_fetch(product, interval, since, quiet, limit))
    df = rows_to_frame(rows)
    now = pd.Timestamp.now(tz=TZ)
    return contract, df[df.index + pd.Timedelta(interval.replace("m", "min")) <= now]  # drop the forming bar


MAX_FAILURES = 8  # failed connects in a row (not network outages) before giving up, so the service can alert
OFFLINE_ALERT = 300.0   # seconds without internet before sending an alert (once per outage)
OFFLINE_LOG_EVERY = 300.0
MAX_RETRY_WAIT = 60.0


def _is_network(e: BaseException) -> bool:
    """No internet, DNS down, timeouts, a dropped websocket: wait it out. Anything else (a login problem,
    say) counts toward MAX_FAILURES."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    name = type(e).__name__
    return isinstance(e, (OSError, TimeoutError)) or any(
        k in name for k in ("Timeout", "Network", "Connect", "WebSocket", "Disconnect"))


def _why(e: BaseException) -> str:
    """The real error, unwrapped from the SDK's "unhandled errors in a TaskGroup" wrapper."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


async def stream_bars(on_bars: Callable[[pd.DataFrame, str], None], product: str = "MES",
                      interval_minutes: int = 5, warmup_days: int = 7, grace_seconds: float = 10.0,
                      stop_at: datetime | None = None, log: Callable[[str], None] = print,
                      poll_seconds: float = 3.0, retry_seconds: float = 15.0,
                      alert: Callable[[str], None] | None = None) -> None:
    """Stream live candles until `stop_at` (or forever). Every `poll_seconds` calls
    on_bars(closed bars so far, contract). Reconnects after errors, and re-checks the
    front month each new day (contract roll). Internet outages are waited out, however long (with
    one `alert` after OFFLINE_ALERT seconds, and another when it's back); other errors raise after
    MAX_FAILURES in a row."""
    from tastytrade import DXLinkStreamer, Session
    from tastytrade.dxfeed import Candle

    load_env()
    _quiet_sdk()
    bar = pd.Timedelta(minutes=interval_minutes)
    failures = 0
    offline_since: float | None = None  # monotonic time the current outage began
    offline_tries, offline_logged, offline_alerted = 0, 0.0, False

    def over() -> bool:
        return stop_at is not None and datetime.now(timezone.utc) >= stop_at

    while not over():
        try:
            async with Session() as session, DXLinkStreamer(session) as streamer:
                front = await front_month(session, product)
                since = datetime.now(timezone.utc) - timedelta(days=warmup_days)
                await streamer.subscribe_candle([front.streamer_symbol], f"{interval_minutes}m",
                                                start_time=since, extended_trading_hours=True)
                log(f"Connected to tastytrade: streaming {front.symbol} {interval_minutes}m candles (real time)")
                failures = 0
                if offline_since is not None:
                    down = (time.monotonic() - offline_since) / 60
                    log(f"Back online after {down:.0f} min without a connection")
                    if offline_alerted and alert:
                        alert(f"Back online after {down:.0f} min. Missed candles are caught up (exits only).")
                    offline_since, offline_tries, offline_alerted = None, 0, False
                rows: dict = {}

                async def listen():
                    async for c in streamer.listen(Candle):
                        if (row := candle_row(c)) is not None:
                            rows[row[0]] = row  # the forming candle is re-sent as it changes

                task = asyncio.create_task(listen())
                try:
                    day = date.today()
                    while True:
                        await asyncio.sleep(poll_seconds)
                        if task.done():
                            raise task.exception() or RuntimeError("candle stream ended")
                        now = pd.Timestamp.now(tz=TZ)
                        closed = {k: v for k, v in rows.items()
                                  if k + bar + pd.Timedelta(seconds=grace_seconds) <= now}
                        on_bars(rows_to_frame(closed), front.symbol)
                        if over():
                            return
                        if date.today() != day:
                            latest = await front_month(session, product)
                            if latest.symbol != front.symbol:
                                log(f"Contract roll: {front.symbol} -> {latest.symbol}; reconnecting")
                                break
                            day = date.today()
                finally:
                    # always stop this connection's listener, also when the connection fails -
                    # otherwise it's left waiting forever ("Task was destroyed but it is pending!")
                    task.cancel()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # network drop, token problem, etc. - wait and reconnect
            if _is_network(e):
                now = time.monotonic()
                if offline_since is None:
                    offline_since, offline_logged = now, now
                    log(f"{datetime.now():%H:%M:%S} tastytrade connection problem: {_why(e)}. "
                        "Retrying until it's back")
                elif now - offline_logged >= OFFLINE_LOG_EVERY:
                    offline_logged = now
                    log(f"{datetime.now():%H:%M:%S} still no connection after {(now - offline_since) / 60:.0f} min "
                        f"({_why(e)}); still retrying")
                if not offline_alerted and now - offline_since >= OFFLINE_ALERT and alert:
                    offline_alerted = True
                    alert(f"No connection to tastytrade for {(now - offline_since) / 60:.0f} min "
                          "(internet down?). The bot keeps retrying.")
                wait = min(retry_seconds * 2 ** min(offline_tries, 2), MAX_RETRY_WAIT)
                offline_tries += 1
            else:
                failures += 1
                if failures >= MAX_FAILURES:
                    raise RuntimeError(f"couldn't reach tastytrade {failures} times in a row: {_why(e)}")
                log(f"{datetime.now():%H:%M:%S} tastytrade connection problem: {_why(e)}. "
                    f"Retrying in {retry_seconds:.0f}s")
                wait = retry_seconds
            await asyncio.sleep(wait)


SESSION_FILE = Path("data/hours/futures_session.json")


async def _futures_session(soon: timedelta):
    from tastytrade import Session
    from tastytrade.market_sessions import ExchangeType, get_market_sessions

    load_env()
    _quiet_sdk()
    async with Session() as session:
        [current] = await get_market_sessions(session, [ExchangeType.CME])
    now = datetime.now(timezone.utc)
    for s in (current, current.next_session):
        if s is None or s.open_at is None or s.close_at is None:
            continue
        if s.close_at > now and s.open_at <= now + soon:
            return s.open_at.astimezone(ZoneInfo(TZ)), s.close_at.astimezone(ZoneInfo(TZ))
    return None


def futures_session(soon: timedelta = timedelta(minutes=30)):
    """The CME session that is open now, or opens within `soon`: (open, close) in New York time,
    from tastytrade. None if there isn't one (weekend, holiday, or the 5-6 PM break). Early closes
    (e.g. 1 PM on Thanksgiving) come from tastytrade's calendar. Saved for `service status`."""
    import json

    hours = asyncio.run(_futures_session(soon))
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    SESSION_FILE.write_text(json.dumps(None if hours is None else
                                       {"open": hours[0].isoformat(), "close": hours[1].isoformat()}))
    return hours


async def _check(product: str) -> str:
    from tastytrade import Session

    load_env()
    _quiet_sdk()
    async with Session() as session:
        f = await front_month(session, product)
    return f"tastytrade login OK. Front-month {product}: {f.symbol} (expires {f.expiration_date}, stream {f.streamer_symbol})"


def check(product: str = "MES") -> str:
    return asyncio.run(_check(product))
