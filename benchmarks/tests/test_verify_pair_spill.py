"""Reject plausible but incomplete or miscounted spill evidence."""

import json
import sys
import unittest
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "verify"))

from verify_pair_spill import verify  # noqa: E402


class SpillReportTests(unittest.TestCase):
    def setUp(self):
        report = BENCHMARKS_DIR / "results/s6-pair-spill-windows.json"
        self.rows = json.loads(report.read_text(encoding="utf-8"))

    def test_missing_run_or_changed_order(self):
        with self.assertRaises(ValueError):
            verify(self.rows[:-1])
        self.rows[1], self.rows[2] = self.rows[2], self.rows[1]
        with self.assertRaises(ValueError):
            verify(self.rows)

    def test_wrong_counts_in_largest_union(self):
        for key in (
            "verified_rows",
            "pair_bucket_peak_entries",
            "entries",
            "pair_sort_bytes",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = self.rows.copy()
                rows[3] = {**rows[3], key: rows[3][key] - 1}
                verify(rows)

    def test_whole_bucket_allocation_or_over_budget(self):
        for key in (
            "reserved_peak_bytes",
            "peak_heap_bytes",
            "largest_allocation_bytes",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = self.rows.copy()
                limit = rows[3]["usable_bytes"]
                rows[3] = {**rows[3], "peak_heap_bytes": limit, key: limit + 1}
                if key == "largest_allocation_bytes":
                    rows[3][key] = rows[3]["nodes"] * rows[3]["top_k"] * 12
                verify(rows)


if __name__ == "__main__":
    unittest.main()
