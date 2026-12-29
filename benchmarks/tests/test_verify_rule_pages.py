"""Reject incomplete external rule measurements and inconsistent budget counters."""
import json
from pathlib import Path
import sys
import unittest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "verify"))

from verify_rule_pages import validate  # noqa: E402


class PageChecks(unittest.TestCase):
    def setUp(self):
        path = BENCHMARKS_DIR / "results" / "s6-rule-pages-windows.json"
        self.report = json.loads(path.read_text(encoding="utf-8"))
        self.first = self.report["runs"][0]

    def test_archive(self):
        validate(self.report)

    def test_missing_index(self):
        self.first["observed"]["index_peak_bytes"] = 0
        with self.assertRaisesRegex(ValueError, "page buffers"):
            validate(self.report)

    def test_missing_target(self):
        self.first["observed"]["target_reads"] -= 1
        with self.assertRaisesRegex(ValueError, "pruning"):
            validate(self.report)

    def test_missing_final_row(self):
        self.first["verified_rows"] -= 1
        with self.assertRaisesRegex(ValueError, "reference"):
            validate(self.report)

    def test_missing_disk_reservation(self):
        self.first["peak_scratch_reserved_bytes"] -= self.first["observed"]["staged_bytes"]
        with self.assertRaisesRegex(ValueError, "disk charge"):
            validate(self.report)

    def test_bad_watermark(self):
        self.first["peak_host_reserved_bytes"] = self.first["host_limit_bytes"]
        with self.assertRaisesRegex(ValueError, "host charge"):
            validate(self.report)

    def test_partial_round(self):
        self.report["runs"].pop()
        with self.assertRaisesRegex(ValueError, "rounds"):
            validate(self.report)


if __name__ == "__main__":
    unittest.main()
