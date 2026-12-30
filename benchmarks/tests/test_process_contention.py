"""Concurrency comparisons need all four groups and matching BFS results."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "suites"))
from process_contention import verify  # noqa: E402


class ProcessComparison(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(
            (ROOT / "results" / "bfs-contention-windows.json").read_text(
                encoding="utf8"
            )
        )

    def test_complete(self):
        verify(self.report)

    def test_missing_process(self):
        self.report["groups"][1]["workers"].pop()
        with self.assertRaises(ValueError):
            verify(self.report)

    def test_changed_layout_result(self):
        self.report["groups"][-1]["workers"][0]["distances"] = "0" * 64
        with self.assertRaises(ValueError):
            verify(self.report)

    def test_partial_measurement(self):
        self.report["groups"][0]["workers"][0]["warm_ns"].pop()
        with self.assertRaises(ValueError):
            verify(self.report)
