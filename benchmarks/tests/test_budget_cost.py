"""Check the archived release comparison and its rejection cases."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "suites"))

from budget_cost import verify  # noqa: E402

RESULTS = BENCHMARKS_DIR / "results"


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(
            (RESULTS / "s2-budget-grouped.json").read_text(encoding="utf-8")
        )

    def test_grouped(self):
        verify(self.report)
        verify(json.loads((RESULTS / "s2-host-probe.json").read_text(encoding="utf-8")))

    def test_invalid_conditions(self):
        for field, value in (
            ("group_slots", 8),
            ("request_bytes", 4095),
            ("debug_assertions", True),
            ("arch", "other"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = deepcopy(self.report)
                data["rounds"][1][field] = value
                verify(data)
        rows = self.report["rounds"][1]["results"]
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            verify(self.report)
        rows.pop()
        with self.assertRaises(ValueError):
            verify(self.report)

    def test_corrupt_timings(self):
        for key, value in (
            ("samples_ns_per_op", [float("nan")] * 31),
            ("samples_ns_per_op", [2.0] * 30),
            ("ops_per_thread", 0),
            ("shared", 1),
            ("median_ns_per_op", 0),
            ("p95_ns_per_op", 0),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                data = deepcopy(self.report)
                data["rounds"][0]["results"][0][key] = value
                verify(data)


if __name__ == "__main__":
    unittest.main()
