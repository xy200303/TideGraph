"""Reject incomplete or mislabeled measurements without starting a server."""

import copy
import json
from pathlib import Path
import sys
import unittest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "suites"))

from sbm_flight_memory import verify  # noqa: E402


class FlightMeasurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = BENCHMARKS_DIR / "results" / "sbm-flight-memory-debug-windows.json"
        cls.data = json.loads(path.read_text(encoding="utf-8"))

    def test_report(self):
        self.assertEqual(verify(self.data), 12)

    def test_reject_inconsistent_results(self):
        for path, value in (
            (("snapshot_id",), "ab" * 32),
            (("mode",), "collect"),
            (("checked_pairs",), 0),
            (("pages",), 1),
            (("traffic", "tx_bytes"), 0),
            (("traffic", "messages_received"), 1),
            (("execution", "plan", "memory_watermark_pct"), 100),
            (("execution", "plan", "kernel"), "other"),
            (("execution", "plan", "peak_bytes"), 0),
            (("after", "client", "peak_bytes"), 1),
            (("after", "server", "rss_bytes"), 0),
            (("execution", "solve_us"), 0),
        ):
            with self.subTest(path=path):
                wrong = copy.deepcopy(self.data)
                row = wrong["runs"][5]
                for key in path[:-1]:
                    row = row[key]
                row[path[-1]] = value
                with self.assertRaises(ValueError):
                    verify(wrong)


if __name__ == "__main__":
    unittest.main()
