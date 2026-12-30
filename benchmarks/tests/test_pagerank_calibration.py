"""A calibrated threshold must not depend on holdout labels or graph reuse."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "suites"))

from pagerank_calibration import evaluate  # noqa: E402


def row(n, cpu, gpu):
    cost = {"cpu": cpu, "wgpu": gpu}
    return {"input_sha256": str(n), "edges": n, "p50_ns": cost, "p95_ns": cost}


class CalibrationTest(unittest.TestCase):
    def test_holdout_can_reject_but_cannot_choose_cut(self):
        train = [row(2, 1, 5), row(5, 4, 2)]
        win = evaluate(train, [row(6, 8, 1)], 10)
        loss = evaluate(train, [row(6, 1, 8)], 10)
        self.assertEqual((win["candidate"], loss["candidate"]), (5, 5))
        self.assertTrue(win["review_candidate"])
        self.assertFalse(loss["review_candidate"])
        with self.assertRaises(ValueError):
            evaluate(train, train, 10)

    def test_no_crossover_does_not_propose_a_policy(self):
        report = evaluate([row(2, 1, 4), row(5, 1, 4)], [row(3, 1, 3)], 1)
        self.assertFalse(report["review_candidate"])

    def test_archive(self):
        data = json.loads(
            (ROOT / "results/pagerank-calibration-local.json").read_text()
        )
        self.assertEqual(data["version"], 1)
        self.assertFalse(data["applied"])
        self.assertEqual(len(data["train"]), 4)
        self.assertEqual(len(data["holdout"]), 4)
        for case in data["train"] + data["holdout"]:
            self.assertLessEqual(case["max_l1_error"], 1e-5)
            for engine in ("cpu", "wgpu"):
                times = sorted(case["samples_ns"][engine])
                self.assertEqual(len(times), 31)
                self.assertGreater(times[0], 0)
                self.assertEqual(
                    (times[15], times[29]),
                    (case["p50_ns"][engine], case["p95_ns"][engine]),
                )
        result = data["validation_sum"]
        self.assertEqual(
            evaluate(data["train"], data["holdout"], result["baseline"]), result
        )
