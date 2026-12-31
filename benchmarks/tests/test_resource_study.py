"""Invariants for the public-network and scale measurements."""

import copy
import hashlib
import json
from pathlib import Path
from unittest import TestCase

import numpy as np
from scipy.sparse import csr_matrix, csgraph

from benchmarks.figures.resource_panels import (
    check_resources,
    p50,
    rows,
    REAL,
    SCALE,
    LIBS,
)
from benchmarks.suites.resource_study.inputs import synthetic
from benchmarks.suites.resource_study.worker import normalize

ROOT = Path(__file__).resolve().parents[2] / "docs" / "benchmarks" / "0.6.0"


class TestResourceChecks(TestCase):
    def test_scale_components_and_simple_rows(self):
        ptr, idx, _ = synthetic(2048)
        self.assertTrue(np.all(np.diff(ptr) == 20))
        adj = idx.reshape(-1, 20)
        self.assertTrue(np.all(np.diff(adj, axis=1) > 0))
        self.assertFalse(np.any(adj == np.arange(2048)[:, None]))
        csr = csr_matrix((np.ones(len(idx)), idx, ptr), shape=(2048, 2048))
        self.assertEqual(csgraph.connected_components(csr, connection="weak")[0], 1)
        self.assertEqual(csgraph.connected_components(csr, connection="strong")[0], 4)
        self.assertEqual(
            len(csgraph.breadth_first_order(csr, 0, return_predecessors=False)), 2048
        )

    def test_labels_are_permutation_invariant(self):
        a = normalize("WCC", [3, 3, 0, 0], 4)
        self.assertEqual(a, normalize("SCC", [0, 0, 1, 1], 4))
        self.assertNotEqual(a, normalize("WCC", [0, 1, 1, 0], 4))
        self.assertEqual(
            a["sha256"], hashlib.sha256(np.array([0, 0, 2, 2], dtype="<i4")).hexdigest()
        )

    def test_distances_are_exact(self):
        self.assertEqual(
            normalize("BFS", [0, 1, np.inf], 3), normalize("BFS", [0, 1, 2**32 - 1], 3)
        )
        for bad in ([0, 2.2], [0, np.nan], [0, -1], [0]):
            with self.assertRaises(ValueError):
                normalize("SSSP", bad, 2)

    def test_rustworkx_differences_preserve_pairing_and_sign(self):
        cases = json.loads((ROOT / "resources.json").read_text(encoding="utf8"))[
            "cases"
        ]
        paired = {v[0]: v[1:] for kind, v in rows(cases) if kind == "rx"}
        self.assertEqual(set(paired), {"Degree", "K-core", "Cuts", "Bridges", "MSF"})
        for op, row in paired.items():
            expected = []
            for case in REAL[:2]:
                ms = cases[case]["extra"]["tasks"][op]["ms"]
                deltas = sorted(
                    a - b for a, b in zip(ms["rustworkx"], ms["TG"], strict=True)
                )
                expected.extend([deltas[0], deltas[2], deltas[-1]])
            self.assertEqual(row, expected)

    def test_benchmark_observations(self):
        ref = json.loads((ROOT / "python.json").read_text(encoding="utf8"))
        cases = check_resources(ROOT, ref["revision"], ref["native_sha256"])
        self.assertEqual(list(cases)[:2], list(REAL[:2]))
        for k in REAL + SCALE:
            for lib in LIBS:
                case = cases[k]
                vals = case["runs"][lib]["tasks"]["BFS"]["samples"]
                warm = copy.deepcopy(case)
                warm["runs"][lib]["tasks"]["BFS"]["warmup"]["ms"] = 1e12
                self.assertEqual(
                    p50(warm, lib, "BFS"), sorted(t["ms"] for t in vals)[1]
                )
        for k in SCALE:
            checks = cases[k]["runs"]["TG"]["tasks"]
            self.assertEqual(
                checks["BFS"]["check"]["count"], cases[k]["input"]["nodes"]
            )
            self.assertEqual(checks["WCC"]["check"]["count"], 1)
            self.assertEqual(checks["SCC"]["check"]["count"], 4)
