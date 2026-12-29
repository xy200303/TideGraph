"""Validate the committed sample with an independent row reconstruction."""

import copy
import json
import sys
import unittest
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "suites"))

from delta_compaction import verify  # noqa: E402

REPORT = BENCHMARKS_DIR / "results" / "delta-compaction-debug-windows.json"


class DeltaSamples(unittest.TestCase):
    def test_sample_and_tampering(self):
        report = json.loads(REPORT.read_text(encoding="utf8"))
        self.assertEqual(set(verify(report)), {2, 64})
        for field, value in [
            ("pending", 0), ("batches", 2), ("edit_us", 0), ("compact_us", 0),
            ("peak_increase_bytes", -1), ("sha256", "0" * 64),
        ]:
            with self.subTest(field=field):
                changed = copy.deepcopy(report)
                changed["runs"][1][field] = value
                with self.assertRaises(ValueError):
                    verify(changed)


if __name__ == "__main__":
    unittest.main()
