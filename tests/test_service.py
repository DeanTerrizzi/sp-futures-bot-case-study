"""The automatic service's decisions on the futures clock, tested without launchd, tastytrade or waiting."""
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from mesbot import service
from mesbot.config import BotConfig
from mesbot.paper import EXIT_DONE, EXIT_MARKET_CLOSED, EXIT_SETUP, _apply_hours, usual_session

ET = ZoneInfo("America/New_York")


def at(text):  # Nov 2026: Sun 22, Mon 23 ... Thu 26 (Thanksgiving), Fri 27, Sat 28
    return datetime.fromisoformat(text).replace(tzinfo=ET)


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class FakeSupervisor(service.Supervisor):
    """Child processes replaced by a script of (exit code, the time it returns at)."""

    def __init__(self, project, clock, script):
        super().__init__(project, now=clock, keep_awake=False)
        self.script, self.calls, self.clock = list(script), [], clock

    def _child(self, args, timeout=None):
        self.calls.append(args[1])
        code, until = self.script.pop(0)
        if until:
            self.clock.t = at(until)
        return code

    def _sleep(self, seconds):
        self.clock.t += timedelta(seconds=seconds)


class TestSchedule(unittest.TestCase):
    def test_trader_hours_follow_the_futures_week(self):
        yes = ["2026-11-22 17:50", "2026-11-22 23:00", "2026-11-23 03:00", "2026-11-23 16:59",
               "2026-11-23 17:50", "2026-11-27 16:59"]
        no = ["2026-11-21 12:00", "2026-11-22 17:49", "2026-11-23 17:00", "2026-11-23 17:49",
              "2026-11-27 17:00", "2026-11-27 22:00"]
        self.assertEqual([t for t in yes if not service.in_session(at(t))], [])
        self.assertEqual([t for t in no if service.in_session(at(t))], [])

    def test_session_days(self):
        self.assertEqual(service.session_day(at("2026-11-22 17:50")), date(2026, 11, 23))  # Sun eve = Mon
        self.assertEqual(service.session_day(at("2026-11-23 16:59")), date(2026, 11, 23))
        self.assertEqual(service.session_day(at("2026-11-23 17:50")), date(2026, 11, 24))
        self.assertEqual(service.last_session_day(at("2026-11-23 17:20")), date(2026, 11, 23))
        self.assertEqual(service.last_session_day(at("2026-11-28 10:00")), date(2026, 11, 27))  # Sat
        self.assertEqual(service.last_session_day(at("2026-11-22 12:00")), date(2026, 11, 20))  # Sun noon

    def test_next_session_day(self):
        self.assertEqual(service.next_session_day(at("2026-11-22 05:40")), date(2026, 11, 23))  # Sun morning
        self.assertEqual(service.next_session_day(at("2026-11-23 17:20")), date(2026, 11, 24))  # the break
        self.assertEqual(service.next_session_day(at("2026-11-24 03:00")), date(2026, 11, 24))
        self.assertEqual(service.next_session_day(at("2026-11-27 20:00")), date(2026, 11, 30))  # Fri night

    def test_usual_session_when_tastytrade_cant_be_asked(self):
        o, c = usual_session(at("2026-11-22 17:50"))
        self.assertEqual((o, c), (at("2026-11-22 18:00"), at("2026-11-23 17:00")))
        self.assertEqual(usual_session(at("2026-11-27 10:00"))[0], at("2026-11-26 18:00"))
        self.assertIsNone(usual_session(at("2026-11-23 17:10")))   # the break
        self.assertIsNone(usual_session(at("2026-11-28 12:00")))   # Saturday

    def test_session_close_sets_flatten_and_last_entry(self):
        cfg = BotConfig()
        _apply_hours(cfg, at("2026-11-22 18:00"), at("2026-11-23 17:00"))
        self.assertEqual((cfg.session.last_entry_minute, cfg.session.flatten_minute), (1350, 1375))
        cfg = BotConfig()
        _apply_hours(cfg, at("2026-11-25 18:00"), at("2026-11-26 13:00"))  # Thanksgiving: 1 PM close
        self.assertEqual((cfg.session.last_entry_minute, cfg.session.flatten_minute), (1110, 1135))

    def test_retry_waits_longer_each_time_up_to_5_minutes(self):
        self.assertEqual([service.retry_delay(n) for n in (1, 2, 3, 4, 5, 9)], [30, 60, 120, 240, 300, 300])


class TestSupervisor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name)
        (self.project / ".env").write_text("TT_SECRET=x\nTT_REFRESH=y\n")
        self.sent = []
        patcher = mock.patch.object(service, "notify", lambda title, msg: self.sent.append((title, msg)))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def sup(self, start, script):
        return FakeSupervisor(self.project, Clock(at(start)), script)

    def test_a_session_runs_overnight_then_the_evening_run_in_the_break(self):
        s = self.sup("2026-11-22 17:50", [(EXIT_DONE, "2026-11-23 17:03"), (0, "2026-11-23 17:05")])
        s.run()
        self.assertEqual(s.calls, ["paper", "train"])
        self.assertTrue(s.marker("closed", date(2026, 11, 23)).exists())
        self.assertEqual(self.sent[-1][0], "MES bot: Mon Nov 23 session")
        s.clock.t = at("2026-11-23 17:06")
        s.run()  # launchd's next start, still in the break: nothing more to do
        self.assertEqual(s.calls, ["paper", "train"])
        s.script = [(EXIT_DONE, "2026-11-24 17:03"), (0, None)]
        s.clock.t = at("2026-11-23 17:50")
        s.run()  # the next session (Tuesday's)
        self.assertEqual(s.calls, ["paper", "train", "paper", "train"])

    def test_crashes_are_restarted_and_alerted_once(self):
        s = self.sup("2026-11-23 02:00", [(1, None)] * 4 + [(EXIT_DONE, "2026-11-23 17:03"), (0, None)])
        s.run()
        self.assertEqual(s.calls.count("paper"), 5)
        alerts = [m for m in self.sent if "attention" in m[0]]
        self.assertEqual(len(alerts), 1)
        self.assertIn("crashed 3 times", alerts[0][1])

    def test_thanksgiving_early_close_then_the_friday_session(self):
        s = self.sup("2026-11-25 17:50", [(EXIT_DONE, "2026-11-26 13:03"), (0, None)])
        s.run()  # Thursday's session ends at 1 PM: evening right away
        self.assertEqual(s.calls, ["paper", "train"])
        s.clock.t = at("2026-11-26 15:00")
        s.run()  # mid-afternoon Thursday: nothing until the next session
        self.assertEqual(s.calls, ["paper", "train"])
        s.script = [(EXIT_DONE, "2026-11-27 13:18"), (0, None)]
        s.clock.t = at("2026-11-26 17:50")
        s.run()
        self.assertEqual(s.calls, ["paper", "train", "paper", "train"])

    def test_no_session_means_no_trading_and_no_evening(self):
        s = self.sup("2026-12-24 17:50", [(EXIT_MARKET_CLOSED, None)])  # Christmas session
        s.run()
        s.clock.t = at("2026-12-24 18:30")
        s.run()
        self.assertEqual(s.calls, ["paper"])
        self.assertTrue(s.marker("no-session", date(2026, 12, 25)).exists())

    def test_missing_tastytrade_setup_alerts_and_stops_for_the_session(self):
        s = self.sup("2026-11-23 02:00", [(EXIT_SETUP, None)])
        s.run()
        s.run()
        self.assertEqual(s.calls, ["paper"])
        self.assertIn("isn't set up", self.sent[0][1])

    def test_slept_through_a_close_goes_on_with_the_next_session(self):
        # Monday's trader returns Tuesday 10:00 (Mac asleep across Monday's close): trade Tuesday's too
        s = self.sup("2026-11-22 17:50", [(EXIT_DONE, "2026-11-24 10:00"), (EXIT_DONE, "2026-11-24 17:03"),
                                          (0, None)])
        s.run()
        self.assertEqual(s.calls, ["paper", "paper", "train"])
        self.assertTrue(s.marker("closed", date(2026, 11, 23)).exists())
        self.assertTrue(s.marker("closed", date(2026, 11, 24)).exists())

    def test_weekend_runs_fridays_evening_if_missed_then_nothing(self):
        s = self.sup("2026-11-28 10:00", [(0, None)])  # Saturday; Mac slept through Friday's close
        s.run()
        s.run()
        self.assertEqual(s.calls, ["train"])
        self.assertTrue(s.marker("evening", date(2026, 11, 27)).exists())

    def test_launchd_job_runs_every_minute_with_the_projects_python(self):
        (self.project / ".venv" / "bin").mkdir(parents=True)
        (self.project / ".venv" / "bin" / "python").touch()
        p = service.plist(self.project)
        self.assertEqual(p["ProgramArguments"], [str(self.project / ".venv/bin/python"), "-m", "mesbot.service", "run"])
        self.assertEqual(p["StartCalendarInterval"], {})
        self.assertTrue(p["RunAtLoad"])


if __name__ == "__main__":
    unittest.main()
