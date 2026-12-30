"""Validate independent process results without importing the native SDK."""
import copy
import json
from pathlib import Path
import sys
import unittest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "suites"))

from bfs_page_memory import verify  # noqa: E402


class BfsPages(unittest.TestCase):
    def test_recompute_pages_and_reject_inconsistent_observations(self):
        path = BENCHMARKS_DIR / "results/bfs-pages-debug-windows.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(verify(report), 12)
        report["runs"][0]["execution"]["plan"]["contract_version"] = 4
        with self.assertRaisesRegex(ValueError, "mixed"):
            verify(report)
        for run in report["runs"]:
            run["execution"]["plan"]["contract_version"] = 4
        self.assertEqual(verify(report), 12)
        for index, field, bad in (
            (0, "execution.plan.edge_page_entries", 1024),
            (1, "execution.plan.edge_page_entries", None),
            (1, "execution.work.pages_read", 1),
            (1, "execution.plan.peak_host_bytes", 1 << 30),
            (2, "execution.plan.storage", "resident"),
            (2, "execution.io.writes", 0),
            (3, "execution.work.edges_scanned", 1),
            (4, "execution.work.chunks_read", 2),
            (4, "peak_increase_bytes", -1),
            (5, "execution.plan.edge_page_entries", 0),
            (5, "execution.output_batches", 0),
            (6, "checked", 0),
        ):
            with self.subTest(field=field, run=index):
                sample = copy.deepcopy(report)
                row = sample["runs"][index]
                *keys, name = field.split(".")
                for key in keys:
                    row = row[key]
                row[name] = bad
                with self.assertRaises(ValueError):
                    verify(sample)
        report["runs"].pop()
        with self.assertRaises(ValueError):
            verify(report)


if __name__ == "__main__":
    unittest.main()
