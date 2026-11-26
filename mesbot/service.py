"""Runs the MES paper trader by itself, the same way the SPY bot's service does, but on the
futures market's clock.

The CME futures session runs from 6 PM ET to 5 PM ET the next day, Sunday evening to Friday,
with a one-hour break at 5 PM. Each session is one trading day ("session day": the session
that opens Sunday 6 PM is Monday's).

macOS (launchd) starts `run` every minute, and right after the Mac wakes or you log in:
  * From 5:50 PM (10 minutes early, to connect and warm up) until the 5 PM close: runs the paper
    trader (`main.py paper --daily`) for that session. It restarts it if it crashes (waiting longer
    each time) and keeps the Mac from idle-sleeping while it runs. Holidays and early closes come
    from tastytrade's calendar.
  * In the 5 PM break, once a session: saves the day's candles from tastytrade, retrains the AI on
    all saved history (`main.py train`), and sends you the session's summary.
Only one copy ever runs (a lock file); the other starts just exit.

    .venv/bin/python -m mesbot.service install     # set it up (again, after changing code)
    .venv/bin/python -m mesbot.service status      # is it running? today's trades, last log lines
    .venv/bin/python -m mesbot.service stop        # stop for this session (starts again at the next one)
    .venv/bin/python -m mesbot.service uninstall   # never start by itself again

Logs: data/logs/YYYY-MM-DD.log (by session day)
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import plistlib
import signal
import subprocess
import sys
import time as clock
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .notify import notify
from .paper import EXIT_DONE, EXIT_MARKET_CLOSED, EXIT_SETUP

ET = ZoneInfo("America/New_York")
LABEL = "com.mesbot.daily"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
OPEN = time(18, 0)    # the futures session opens at 6 PM ET (Sunday-Thursday)
CLOSE = time(17, 0)   # and closes at 5 PM ET the next day
LEAD = timedelta(minutes=10)
START = time(17, 50)  # start the trader 10 minutes before the open
EVENING_LIMIT = 2400  # seconds the evening run may take (it has until the next session starts)
CRASH_ALERT_AFTER = 3


def in_session(now: datetime) -> bool:
    """Whether the trader should be running: 5:50 PM to 5 PM, Sunday evening to Friday."""
    local = now.astimezone(ET)
    wd, t = local.weekday(), local.time()
    if wd == 5:  # Saturday
        return False
    if wd == 6:  # Sunday: from the evening
        return t >= START
    if wd == 4 and t >= CLOSE:  # Friday after the close
        return False
    return not (CLOSE <= t < START)  # the daily break


def session_day(now: datetime) -> date:
    """The trading day a moment belongs to: from 5:50 PM on, it's the next day's session."""
    return (now.astimezone(ET).replace(tzinfo=None) + timedelta(hours=6) + LEAD).date()


def last_session_day(now: datetime) -> date:
    """Outside the trader's hours: the session that ended most recently."""
    local = now.astimezone(ET)
    day = local.date() if local.time() >= CLOSE else local.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def next_session_day(now: datetime) -> date:
    """The session running now, or the next one to start."""
    t = now
    while not in_session(t) and t - now < timedelta(days=7):
        t += timedelta(minutes=10)
    return session_day(t)


def retry_delay(failures: int) -> int:
    """Seconds to wait before restarting after the given number of crashes in a row."""
    return min(30 * 2 ** (failures - 1), 300)


def project_python(project: Path) -> str:
    venv = project / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


class Supervisor:
    def __init__(self, project: Path, now=lambda: datetime.now(ET), keep_awake: bool = True):
        self.project = project
        self.logs = project / "data" / "logs"
        self.now = now
        self.keep_awake = keep_awake and sys.platform == "darwin"
        self.child: subprocess.Popen | None = None
        self.stopping = False

    # --- bookkeeping ---
    def day(self) -> date:
        """The session the service is working on: the one running now, else the one that just ended."""
        now = self.now()
        return session_day(now) if in_session(now) else last_session_day(now)

    def marker(self, kind: str, day: date | None = None) -> Path:
        return self.logs / f".{kind}-{day or self.day()}"

    def log(self, message: str) -> None:
        self.logs.mkdir(parents=True, exist_ok=True)
        with open(self.logs / f"{self.day()}.log", "a") as f:
            f.write(f"{self.now():%a %H:%M:%S}  [service] {message}\n")

    def alert_once(self, kind: str, message: str) -> None:
        """At most one notification per session per kind, so a stuck bot doesn't spam you."""
        marker = self.marker(f"alerted-{kind}")
        if not marker.exists():
            marker.touch()
            notify("MES bot needs attention", f"{message} Run: .venv/bin/python -m mesbot.service status")

    def day_over(self, day: date | None = None) -> bool:
        return any(self.marker(k, day).exists() for k in ("closed", "stopped", "no-session"))

    def evening_due(self) -> bool:
        day = self.day()
        if self.marker("evening", day).exists() or self.marker("no-session", day).exists():
            return False
        if in_session(self.now()):
            return self.marker("closed", day).exists()  # an early close (e.g. 1 PM on Thanksgiving)
        return True  # the session is over

    # --- running ---
    def run(self) -> int:
        self.logs.mkdir(parents=True, exist_ok=True)
        with open(self.logs / "service.lock", "a+") as lock:  # held while running
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0  # already running
            lock.seek(0)
            lock.truncate()
            lock.write(str(os.getpid()))
            lock.flush()
            from .tasty import load_env
            load_env(self.project / ".env")  # NTFY_TOPIC, for notifications to your phone

            signal.signal(signal.SIGTERM, self._on_stop)
            if in_session(self.now()) and not self.day_over():
                self.trade()
            if not self.stopping and self.evening_due():
                self.evening()
        return 0

    def trade(self) -> None:
        awake = None
        if self.keep_awake:  # keep the Mac from idle-sleeping while this runs
            awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        failures = 0
        try:
            while not self.stopping and in_session(self.now()) and not self.day_over():
                started = self.day()
                self.log(f"starting the paper trader for the {started:%a %b %d} session")
                code = self._child(["main.py", "paper", "--daily"])
                if self.stopping:
                    break
                if code == EXIT_DONE:
                    self.log(f"the paper trader finished the {started:%a %b %d} session")
                    self.marker("closed", started).touch()
                    # (if the Mac slept into a later session, the loop goes on with that one)
                elif code == EXIT_MARKET_CLOSED:
                    self.log("no futures session right now (holiday or early close)")
                    self.marker("no-session", started).touch()
                elif code == EXIT_SETUP:
                    self.log("tastytrade isn't set up - not trading this session")
                    self.alert_once("setup", "tastytrade isn't set up for the MES bot (copy .env, see README).")
                    self.marker("stopped", started).touch()
                else:
                    failures += 1
                    wait = retry_delay(failures)
                    self.log(f"the paper trader stopped unexpectedly (exit code {code}); restarting in {wait}s")
                    if failures >= CRASH_ALERT_AFTER:
                        self.alert_once("crash", f"The MES paper trader has crashed {failures} times this session.")
                    self._sleep(wait)
        finally:
            if awake:
                awake.terminate()

    def evening(self) -> None:
        day = self.day()
        self.marker("evening", day).touch()  # once a session, even if it fails (it's told, not retried)
        if not (self.project / ".env").exists():
            self.log("evening: skipped - tastytrade isn't set up (.env missing)")
            return
        self.log("evening: saving the session's candles from tastytrade and retraining the AI")
        code = self._child(["main.py", "train", "--days", "10"], timeout=EVENING_LIMIT)
        if code != 0 and not self.stopping:
            self.log(f"the evening run failed (exit code {code})")
            self.alert_once("evening", "The MES bot's evening run (saving candles, retraining) failed.")
        summary = day_summary(self.project, day)
        self.log(summary)
        notify(f"MES bot: {day:%a %b %d} session", summary)

    def _child(self, args: list[str], timeout: float | None = None) -> int:
        env = os.environ | {"PYTHONUNBUFFERED": "1"}
        with open(self.logs / f"{self.day()}.log", "a") as out:
            self.child = subprocess.Popen([project_python(self.project), *args], cwd=self.project,
                                          stdout=out, stderr=subprocess.STDOUT, env=env)
            try:
                code = self.child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                code = self.child.wait()
                self.log(f"stopped {' '.join(args)}: it took longer than {timeout:.0f}s")
        self.child = None
        return code

    def _sleep(self, seconds: int) -> None:
        end = clock.monotonic() + seconds
        while not self.stopping and clock.monotonic() < end:
            clock.sleep(1)

    def _on_stop(self, signum, frame) -> None:
        self.stopping = True
        if self.child and self.child.poll() is None:
            self.child.terminate()  # the trader saves its data and exits cleanly


# --- reports ---


def day_summary(project: Path, day: date) -> str:
    """The paper trades of one session day (6 PM the evening before to 5 PM)."""
    import pandas as pd

    from .journal import Journal

    trades = pd.DataFrame()
    db = project / "data" / "journal.db"
    if db.exists():
        j = Journal(db).load("paper")
        if len(j):
            exits = pd.to_datetime(j["exit_time"].astype(str), utc=True, errors="coerce")
            days = exits.map(lambda t: session_day(t.to_pydatetime()) if pd.notna(t) else None)
            trades = j[(j["taken"] == 1) & (days == day)]
    pnl = float(trades["pnl"].sum()) if len(trades) else 0.0
    text = f"{len(trades)} paper trade{'s' if len(trades) != 1 else ''}, ${pnl:+,.2f}."
    state = project / "data" / "paper_state.json"
    if state.exists():
        text += f" Paper account ${json.loads(state.read_text())['equity']:,.2f}."
    brain = project / "models" / "brain.pkl"
    if brain.exists():
        from .learner import TradeLearner
        text += " " + TradeLearner.load(brain).status().splitlines()[0].replace("AI brain: ", "AI: ")
    try:
        from .config import BotConfig
        from .forward import one_line
        line = one_line(BotConfig(), db)
        if line:
            text += " " + line
    except Exception:  # noqa: BLE001 - the summary must never fail over the scorecard
        pass
    return text


def _running_pid(logs: Path) -> int | None:
    path = logs / "service.lock"
    if not path.exists():
        return None
    with open(path) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            text = path.read_text().strip()
            return int(text) if text.isdigit() else None
        fcntl.flock(f, fcntl.LOCK_UN)
        return None


def plist(project: Path) -> dict:
    logs = project / "data" / "logs"
    return {
        "Label": LABEL,
        "ProgramArguments": [project_python(project), "-m", "mesbot.service", "run"],
        "WorkingDirectory": str(project),
        "RunAtLoad": True,  # at login, including right after the Mac starts up
        # Every minute. A calendar schedule also fires as soon as the Mac wakes from sleep.
        "StartCalendarInterval": {},
        "StandardOutPath": str(logs / "service.log"),
        "StandardErrorPath": str(logs / "service.log"),
        "ProcessType": "Interactive",  # don't let macOS throttle it in the background
    }


def _unload(domain: str) -> None:
    subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], capture_output=True)
    for _ in range(30):  # the trader may take a few seconds to save and exit
        if subprocess.run(["launchctl", "print", f"{domain}/{LABEL}"], capture_output=True).returncode != 0:
            return
        clock.sleep(1)


def install(project: Path) -> None:
    if not (project / "main.py").exists():
        sys.exit("Run this from the S&PfuturesBot folder.")
    if sys.platform != "darwin":
        sys.exit("The automatic service is set up for macOS (launchd).")
    (project / "data" / "logs").mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    with open(PLIST, "wb") as f:
        plistlib.dump(plist(project), f)
    domain = f"gui/{os.getuid()}"
    _unload(domain)
    subprocess.run(["launchctl", "bootstrap", domain, str(PLIST)], check=True)
    print("Installed. Whenever this Mac is on, awake and you're logged in, the MES paper trader runs")
    print("through every futures session - Sunday 6 PM to Friday 5 PM ET - and restarts if it crashes.")
    print("In the 5-6 PM break it saves the day's candles, retrains the AI and sends you a summary.")
    print("Overnight trading needs the Mac awake all night: plugged in, lid open.")
    if not (project / ".env").exists():
        print("\n!! .env is missing, so it can't reach tastytrade yet. Copy it from the SPY bot:")
        print("     cp ../spy-0dte-bot/.env .env")
    print(f"\nWatch it live with:  tail -f data/logs/{next_session_day(datetime.now(ET))}.log")


def uninstall() -> None:
    _unload(f"gui/{os.getuid()}")
    PLIST.unlink(missing_ok=True)
    print("Removed. It will no longer start by itself.")


def stop(project: Path) -> None:
    sup = Supervisor(project)
    sup.logs.mkdir(parents=True, exist_ok=True)
    sup.marker("stopped").touch()
    pid = _running_pid(sup.logs)
    if pid:
        os.kill(pid, signal.SIGTERM)
        print("Stopped. It will start again automatically at the next session (5:50 PM ET).")
    else:
        print("It wasn't running. It won't start again until the next session.")


def status(project: Path) -> None:
    logs = project / "data" / "logs"
    now = datetime.now(ET)
    sup = Supervisor(project)
    day = sup.day()
    print(f"Installed:  {'yes' if PLIST.exists() else 'no (run: .venv/bin/python -m mesbot.service install)'}")
    print(f"Running:    {'yes' if _running_pid(logs) else 'no'}")
    print(f"tastytrade: {'.env found' if (project / '.env').exists() else 'NOT SET UP - copy .env (see README)'}")
    print(f"Now:        {now:%a %H:%M} ET - " + (f"futures session ({day:%a %b %d})" if in_session(now)
                                                  else "between sessions (opens 6 PM ET Sunday-Thursday)"))
    hours = project / "data" / "hours" / "futures_session.json"
    if hours.exists() and (h := json.loads(hours.read_text())):
        print(f"Last session hours from tastytrade: {datetime.fromisoformat(h['open']):%a %H:%M} to "
              f"{datetime.fromisoformat(h['close']):%a %H:%M} ET")
    for kind, text in (("closed", "This session is finished."), ("stopped", "Stopped for this session."),
                       ("no-session", "No session (holiday)."), ("evening", "Evening run done.")):
        if sup.marker(kind, day).exists():
            print(text)
    print(f"Session {day:%a %b %d}: " + day_summary(project, day))
    log = logs / f"{day}.log"
    if log.exists():
        print(f"\nLast lines of {log.relative_to(project)}:")
        print("".join(log.read_text().splitlines(keepends=True)[-12:]), end="")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MES paper trader automatically.")
    parser.add_argument("command", choices=["install", "uninstall", "status", "stop", "run"])
    args = parser.parse_args()
    project = Path.cwd()
    if args.command == "run":
        sys.exit(Supervisor(project).run())
    {"install": lambda: install(project), "uninstall": uninstall,
     "status": lambda: status(project), "stop": lambda: stop(project)}[args.command]()


if __name__ == "__main__":
    main()
