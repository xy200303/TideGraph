"""Validate worker traffic and equivalent relabeling of the synthetic graph."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "suites"))
from flight_skew import NODES, placement, verify  # noqa: E402


class FlightComparison(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(
            (ROOT / "results" / "flight-skew-windows.json").read_text(encoding="utf8")
        )

    def test_permutations_and_paired_runs(self):
        for striped in (False, True):
            self.assertEqual(sorted(placement(striped)), list(range(NODES)))
        verify(self.report)

    def test_missing_control(self):
        self.report["runs"].pop()
        with self.assertRaises(ValueError):
            verify(self.report)

    def test_missing_traffic(self):
        self.report["runs"][0]["workers"][0]["rx_bytes"] = 0
        with self.assertRaises(ValueError):
            verify(self.report)

    def test_changed_semantics(self):
        self.report["runs"][0]["max_abs_error"] = float("nan")
        with self.assertRaises(ValueError):
            verify(self.report)
