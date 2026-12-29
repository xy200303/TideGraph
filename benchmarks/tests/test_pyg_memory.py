"""Exercise the archived CPU handoff checks without importing training packages."""

import json
from pathlib import Path
import sys
import unittest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "suites"))

from pyg_memory import verify  # noqa: E402


class HandoffReport(unittest.TestCase):
    def setUp(self):
        path = BENCHMARKS_DIR / "results" / "s8-pyg-memory-windows.json"
        self.report = json.loads(path.read_text(encoding="utf-8"))
        self.combined = self.report["runs"][2]
        self.phases = {row["phase"]: row for row in self.combined["phases"]}

    def test_archive(self):
        verify(self.report)

    def test_missing_observation(self):
        self.combined["phases"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(self.report)

    def test_double_count(self):
        self.phases["forward"]["app_visible_tensor_bytes"] += self.report["coo_bytes"]
        with self.assertRaisesRegex(ValueError, "payload"):
            verify(self.report)

    def test_early_release(self):
        self.phases["index_held"]["tg_host"] = self.phases["csr"]["tg_host"]
        with self.assertRaisesRegex(ValueError, "lifetime"):
            verify(self.report)

    def test_broken_high_water(self):
        self.phases["updated"]["process_peak_bytes"] = 0
        with self.assertRaisesRegex(ValueError, "high water"):
            verify(self.report)

    def test_reference_mismatch(self):
        self.combined["loss"] += 1.0
        with self.assertRaisesRegex(ValueError, "reference"):
            verify(self.report)


if __name__ == "__main__":
    unittest.main()
