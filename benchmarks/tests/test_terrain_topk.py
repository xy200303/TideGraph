"""Offline checks for the measured Covertype runs and the independent oracle."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "suites"))

from terrain_topk import check_row, check_samples, checked_source, validate  # noqa: E402


class TerrainChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = BENCHMARKS_DIR / "results" / "s6-terrain-windows.json"
        cls.archive = json.loads(path.read_text(encoding="utf8"))

    def test_archive(self):
        validate(self.archive)

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "covtype.data.gz"
            bad.write_bytes(b"\x1f\x8b")
            with self.assertRaisesRegex(ValueError, "unexpected Covertype source"):
                checked_source(bad)
        for key in ("source_sha256", "rows_sha256", "source"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "different data"):
                validate(dict(self.archive, **{key: "other"}))

    def test_measurement(self):
        for index, key, value in (
            (0, "oracle_rows", 0),
            (1, "max_abs_error", 0.01),
            (0, "verified_rows", 131088),
            (0, "written_tiles", 64),
            (0, "verified_edges", 0),
            (1, "result_sha256", "00" * 32),
            (0, "full_materializations", 1),
            (0, "checkpoint_hits", 1),
            (0, "replayed_bytes", 0),
            (1, "threshold", 0.2),
            (0, "input_peak_bytes", 0),
            (1, "kernel_peak_bytes", 0),
            (0, "kernel_peak_bytes", 1),
            (1, "output_peak_bytes", 65536),
            (1, "heap_peak_bytes", 0),
            (0, "peak_working_set_bytes", None),
            (0, "host_reserved_peak_bytes", 0),
            (1, "scratch_reserved_peak_bytes", 0),
        ):
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                report = copy.deepcopy(self.archive)
                report["runs"][index][key] = value
                validate(report)

    def test_duplicate_or_missing_round(self):
        runs = self.archive["runs"]
        for subset in (runs[1:], runs[:2] * 2):
            with self.assertRaisesRegex(ValueError, "rounds"):
                validate(dict(self.archive, runs=subset))

    def test_reported_error_is_verified_when_replaying(self):
        run = {"case": "cosine", "threshold": .8, "max_abs_error": 0.,
               "samples": [{"source": 0, "targets": [1], "scores": [.9000001]}]}
        with (patch("terrain_topk.ROWS", 2), patch("terrain_topk.anchors", return_value=[0]),
              patch("terrain_topk.references", return_value=[(0, [1., .9])])):
            with self.assertRaisesRegex(ValueError, "incorrect recorded error"):
                check_samples(None, [run])

    def test_jaccard_tie(self):
        scores = [1., .5, .5, .6]
        correct = {"source": 0, "targets": [1, 3], "scores": [.5, .6]}
        self.assertEqual(check_row("jaccard", correct, scores, .5, k=2), 0.)
        with self.assertRaisesRegex(ValueError, "tie breaking"):
            check_row("jaccard", dict(correct, targets=[2, 3]), scores, .5, k=2)

    def test_invalid_neighbor(self):
        scores = [1., .8, .9, .99]
        for targets, weights in (([0], [1.]), ([1, 1], [.8, .8]), ([1, 2], [.8, .9]),
                                 ([3], [.99]), ([2, 3], [.9, .98])):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                check_row("cosine", {"source": 0, "targets": targets, "scores": weights},
                          scores, .8, k=2)


if __name__ == "__main__":
    unittest.main()
