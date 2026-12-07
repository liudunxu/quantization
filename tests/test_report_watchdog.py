"""Daily-report watchdog scheduling + report staleness marker."""

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.predict import _next_watchdog_run

CST = timezone(timedelta(hours=8))


def cst(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=CST)


class TestNextWatchdogRun(unittest.TestCase):
    def test_before_cutoff_same_day(self):
        # Monday 06:00 -> Monday 06:40
        self.assertEqual(_next_watchdog_run(cst(2026, 12, 7, 6, 0)), cst(2026, 12, 7, 6, 40))

    def test_after_cutoff_next_day(self):
        # Monday 07:00 -> Tuesday 06:40
        self.assertEqual(_next_watchdog_run(cst(2026, 12, 7, 7, 0)), cst(2026, 12, 8, 6, 40))

    def test_friday_after_cutoff_skips_weekend(self):
        # Friday 07:00 -> Monday 06:40
        self.assertEqual(_next_watchdog_run(cst(2026, 12, 4, 7, 0)), cst(2026, 12, 7, 6, 40))

    def test_saturday_lands_monday(self):
        self.assertEqual(_next_watchdog_run(cst(2026, 12, 5, 10, 0)), cst(2026, 12, 7, 6, 40))

    def test_sunday_lands_monday(self):
        self.assertEqual(_next_watchdog_run(cst(2026, 12, 6, 6, 0)), cst(2026, 12, 7, 6, 40))


if __name__ == "__main__":
    unittest.main()
