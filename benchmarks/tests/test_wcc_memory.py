"""Recompute WCC expectations from the fixture shape, without importing the SDK."""

import copy
import json
from pathlib import Path
import sys
import unittest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "suites"))

from wcc_memory import NODES, verify  # noqa: E402


def read_report(suffix):
    path = BENCHMARKS_DIR / "results" / f"wcc-memory{suffix}-debug-windows.json"
    return json.loads(path.read_text(encoding="utf-8"))


class WccMeasurements(unittest.TestCase):
    def test_one_frame_hub_reuse(self):
        baseline = read_report("")
        cached = read_report("-hub-reuse")
        for sample in (baseline, cached):
            self.assertEqual(verify(sample, archived=True), 6)
        for i in (2, 3):
            before = baseline["runs"][i]["execution"]
            after = cached["runs"][i]["execution"]
            self.assertEqual(before["work"], after["work"])
            self.assertEqual(before["plan"]["peak_host_bytes"], after["plan"]["peak_host_bytes"])
            self.assertEqual(before["io"]["writes"], after["io"]["writes"])
            self.assertGreater(before["io"]["reads"], after["io"]["reads"])
            self.assertEqual(after["io"]["reads"], 2 * ((NODES + 1023) // 1024))

    def test_live_runs_require_page_evidence(self):
        with self.assertRaises(ValueError):
            verify(read_report(""))
        sample = read_report("-pages")
        self.assertEqual(verify(sample), 6)
        sample["runs"][0]["execution"]["work"]["pages_read"] -= 1
        with self.assertRaises(ValueError):
            verify(sample)

    def test_bad_observations(self):
        source = read_report("")
        for field, value in (
            ("kernel", "wcc_cpu_rayon"),
            ("labels_checked", NODES - 1),
            ("peak_increase_bytes", -1),
            ("execution.output_batches", 1024),
            ("execution.work.components", 1),
            ("execution.work.chunks_read", 256),
            ("execution.plan.memory_watermark_pct", 100),
            ("execution.plan.peak_host_bytes", 0),
            ("execution.plan.read_ahead", True),
            ("execution.plan.storage", "resident"),
            ("execution.io.read_bytes", 0),
            ("execution.io.written_bytes", 0),
            ("execution.io.reads", 1),
            ("execution.io.writes", 1),
            ("execution.io.peak_frames", 2),
        ):
            with self.subTest(field=field):
                sample = copy.deepcopy(source)
                obj = sample["runs"][2]
                *keys, name = field.split(".")
                for key in keys:
                    obj = obj[key]
                obj[name] = value
                with self.assertRaises(ValueError):
                    verify(sample, archived=True)
        source["runs"].pop()
        with self.assertRaises(ValueError):
            verify(source, archived=True)


if __name__ == "__main__":
    unittest.main()
