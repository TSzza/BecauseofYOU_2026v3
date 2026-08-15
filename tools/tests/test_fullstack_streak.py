from __future__ import annotations

import unittest

from tools.fullstack_streak import update_streak


class FullstackStreakTest(unittest.TestCase):
    def make_report(self) -> dict:
        return {
            "attempts": 0, "total_passed": 0, "total_failed": 0,
            "consecutive_passed": 0, "runs": [],
        }

    def test_failure_resets_previous_successes(self) -> None:
        report = self.make_report()
        update_streak(report, {"run": 1, "status": "passed"})
        update_streak(report, {"run": 2, "status": "passed"})
        update_streak(report, {"run": 3, "status": "failed"})
        self.assertEqual(report["attempts"], 3)
        self.assertEqual(report["total_passed"], 2)
        self.assertEqual(report["total_failed"], 1)
        self.assertEqual(report["consecutive_passed"], 0)

    def test_only_adjacent_successes_build_streak(self) -> None:
        report = self.make_report()
        for number, status in enumerate(("passed", "failed", "passed", "passed"), 1):
            update_streak(report, {"run": number, "status": status})
        self.assertEqual(report["consecutive_passed"], 2)
        self.assertEqual([row["consecutive_passed"] for row in report["runs"]], [1, 0, 1, 2])


if __name__ == "__main__":
    unittest.main()
