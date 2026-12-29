"""Regression tests for the archived, two-pass Windows Top-K report."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "verify"))

from verify_stream_topk import verify  # noqa: E402

SAMPLE = BENCHMARKS_DIR / "results" / "s6-stream-topk-windows.json"


class StreamTopKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(SAMPLE.read_text(encoding="utf8"))

    def test_archive(self):
        verify(self.report)

    def test_rule_archive(self):
        path = SAMPLE.with_name("s6-rule-stream-windows.json")
        archived = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(archived["format"], 2)
        verify(archived)
        for is_plan, key, value in [
            (False, "compiled_expressions", 123),
            (False, "verified_edges", 31_999_999),
            (False, "full_size_array_allocations", 1),
            (False, "input_candidates", 36_000_000),
            (True, "kernel", "scored_top_k_cpu"),
            (True, "kernel_bytes", 0),
        ]:
            with self.subTest(key=key):
                report = deepcopy(archived)
                sample = report["runs"][1][0]
                self.assertEqual(sample["case"], "rule_bucket")
                target = sample["plan"] if is_plan else sample
                target[key] = value
                with self.assertRaises(ValueError):
                    verify(report)

        downgraded = deepcopy(archived)
        downgraded["format"] = 1
        with self.assertRaises(ValueError):
            verify(downgraded)
        archived["runs"][1].pop(0)
        with self.assertRaises(ValueError):
            verify(archived)

    def test_reject_changed_sample(self):
        for case, key, value in [
            (0, "verified_edges", 31_999_999),
            (0, "full_size_array_allocations", 1),
            (0, "peak_scratch_reserved_bytes", 1),
            (0, "peak_reserved_bytes", 1 << 28),
            (1, "usable_bytes", 128 << 20),
            (1, "watermark_pct", 81),
            (1, "peak_rss_bytes", None),
            (1, "build_ms", float("nan")),
            (2, "peak_live_heap_bytes", 128 << 20),
            (2, "arch", "changed"),
        ]:
            with self.subTest(key=key):
                report = deepcopy(self.report)
                report["runs"][0][case][key] = value
                with self.assertRaises(ValueError):
                    verify(report)

    def test_reject_inconsistent_plan(self):
        for case, key, value in [
            (0, "kernel", "other"),
            (0, "checkpoint_estimate_bytes", 1),
            (0, "heap_bytes", 0),
            (0, "tile_nodes", 1),
            (1, "input_bytes", 0),
            (1, "metadata_bytes", 0),
            (2, "writer_bytes", 1),
            (2, "kernel_bytes", 0),
        ]:
            with self.subTest(key=key):
                report = deepcopy(self.report)
                report["runs"][0][case]["plan"][key] = value
                with self.assertRaises(ValueError):
                    verify(report)

    def test_reject_incomplete_experiment(self):
        for key, value in [
            ("rayon_threads", 8),
            ("executable_sha256", "00"),
            ("runs", self.report["runs"][:1]),
            ("runs", self.report["runs"][:1] * 2),
        ]:
            with self.subTest(key=key):
                report = deepcopy(self.report)
                report[key] = value
                with self.assertRaises(ValueError):
                    verify(report)


if __name__ == "__main__":
    unittest.main()
