"""Validate the archived v2 measurements independently of TideGraph."""
import json
import struct
import sys
import unittest
from hashlib import sha256
from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "verify"))

from verify_samples import check, check_bfs_cache, check_mst, check_pagerank, check_sbm  # noqa: E402


RESULTS = BENCHMARKS_DIR / "results"
RUNS = ("s4-mst-cpu", "s4-mst-repeat-cpu")


def draws():
    state = 0x5EED0042
    while True:
        state = (state * 6364136223846793005 + 1) % (1 << 64)
        yield state >> 32


def generate(nodes, chain):
    random = draws()
    if nodes == 16384:
        tree = [(0, 1, 1)]
        for v in range(2, nodes):
            edge = tree[next(random) % len(tree)]
            u = edge[next(random) % 2]
            tree.append((u, v, next(random) % 64))
        yield from tree
        for _ in range(4 * nodes):
            yield next(random) % nodes, next(random) % nodes, 100 + next(random) % 64
        return
    for u in range(nodes):
        weight = next(random) % 65536 + 1
        yield u, (u + 1) % nodes, 0 if chain and u + 1 < nodes else weight
        for _ in range(31):
            yield u, next(random) % nodes, next(random) % 65536 + 1


def cases():
    return json.loads((RESULTS / RUNS[0] / "samples.json").read_text(encoding="utf-8"))["cases"]


class SbmSamples(unittest.TestCase):
    def test_reference_and_tampering(self):
        path = RESULTS / "t6-sbm-cpu"
        self.assertEqual(check(path), 186)
        cases = json.loads((path / "samples.json").read_text(encoding="utf-8"))["cases"]
        fit = cases[0]["execution"]
        fit["execution"]["chunks_read"] += 1
        with self.assertRaisesRegex(ValueError, "execution"):
            check_sbm(cases)
        fit["execution"]["chunks_read"] -= 1
        fit["pairs"][0]["probability"] = 0
        with self.assertRaisesRegex(ValueError, "estimates"):
            check_sbm(cases)
        with self.assertRaisesRegex(ValueError, "missing"):
            check_sbm(cases[1:])


class PageRankSamples(unittest.TestCase):
    def test_process_high_water_and_cache_policy(self):
        for name in ("s4-pagerank-rss-cpu.json", "s4-pagerank-rss-repeat-cpu.json"):
            with self.subTest(name=name):
                self.check_peak_sample(json.loads((RESULTS / name).read_text(encoding="utf-8")))

    def check_peak_sample(self, data):
        n = data["nodes"]
        self.assertEqual((n, data["edges"], data["chunk_nodes"]), (524288, 524288, 4096))
        runs = data["runs"]
        self.assertEqual(len(runs), 15)
        for case, layout, reads in [
            ("single_window", "resident", 512), ("limited", "resident", 512),
            ("reuse", "resident", 128), ("scores", "paged_scores", 512), ("both", "paged", 512),
        ]:
            cases = [r for r in runs if r["case"] == case]
            self.assertEqual(len(cases), 3)
            for row in cases:
                self.assertEqual(row["peak_after_bytes"] - row["peak_before_bytes"],
                                 row["peak_increase_bytes"])
                self.assertGreaterEqual(row["peak_increase_bytes"], 0)
                result = row["execution"]
                plan, work = result["plan"], result["work"]
                self.assertEqual((plan["storage"], plan["memory_watermark_pct"]), (layout, 80))
                self.assertLessEqual(plan["peak_host_bytes"], plan["available_host_bytes"])
                self.assertEqual(result["output_batches"], n // 1024)
                self.assertEqual(work["chunks_read"], reads)
                self.assertEqual(work["chunk_cache_hits"], 512 - reads)
                self.assertEqual(bool(plan["chunk_cache_limit_bytes"]), case == "reuse")
                self.assertLessEqual(work["chunk_cache_peak_bytes"], plan["chunk_cache_limit_bytes"])
                self.assertEqual(work["edges_scanned"], 4 * n)
                self.assertEqual((work["iterations"], work["score_sum"], work["converged"]),
                                 (4, 1.0, False))
                self.assertEqual(result["io"]["written_bytes"], 16 * n if case in ("scores", "both") else 0)
                self.assertEqual(work["accumulator_io"]["written_bytes"], 16 * n if case == "both" else 0)

    def test_scores_residuals_and_paging(self):
        binaries = set()
        for folder in ("s4-pagerank-cpu", "s4-pagerank-repeat-cpu"):
            path = RESULTS / folder
            self.assertEqual(check(path), 186)
            data = json.loads((path / "samples.json").read_text(encoding="utf-8"))
            self.assertFalse(data["debug_assertions"])
            binaries.add(data["executable_sha256"])
            pages = [r["execution"]["work"]["accumulator_io"] for r in data["cases"]
                     if r["strategy"] == "paged"]
            self.assertEqual([p["writes"] for p in pages], [16, 512])
            self.assertEqual([p["reads"] for p in pages], [16, 512])
        self.assertEqual(len(binaries), 1)

    def test_rank_v2_window_counters(self):
        hashes = set()
        for name in ("s4-pagerank-v2-cpu", "s4-pagerank-v2-repeat-cpu"):
            folder = RESULTS / name
            self.assertEqual(check(folder), 186)
            data = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
            self.assertFalse(data["debug_assertions"])
            hashes.add(data["executable_sha256"])
            cases = data["cases"]
            obs = cases[0]["execution"]
            self.assertEqual(obs["plan"]["contract_version"], 2)
            for section, key, value in [("plan", "contract_version", 1), ("plan", "edge_page_entries", 32),
                                        ("work", "weights_read_ahead", 1), ("work", "edge_pages_read", 0)]:
                previous = obs[section][key]
                obs[section][key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check_pagerank(cases)
                obs[section][key] = previous
        self.assertEqual(len(hashes), 1)

    def test_reject_false_reports(self):
        path = RESULTS / "s4-pagerank-cpu" / "samples.json"
        for section, field, value in [("work", "converged", True), ("work", "iterations", 3),
                                      ("work", "residual_l1", 0.0), ("work", "dangling_mass", 0.0),
                                      ("io", "read_bytes", 0), ("plan", "scratch_bytes", 0)]:
            cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
            cases[-1]["execution"][section][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_pagerank(cases)


class WorkspaceContracts(unittest.TestCase):
    def test_workspace_contracts_keep_page_checks_and_reject_mixed_versions(self):
        # Workspace ownership changed without changing these serialized counters.
        for folder, version, check_run, counter in (
            ("s4-bfs-cache-v3-cpu", 4, check_bfs_cache, "pages_read"),
            ("s4-pagerank-v2-cpu", 3, check_pagerank, "edge_pages_read"),
        ):
            with self.subTest(folder=folder):
                cases = json.loads((RESULTS / folder / "samples.json").read_text(encoding="utf-8"))["cases"]
                for case in cases:
                    case["execution"]["plan"]["contract_version"] = version
                check_run(cases)
                first = cases[0]["execution"]
                first["plan"]["contract_version"] = version - 1
                with self.assertRaisesRegex(ValueError, "mixed"):
                    check_run(cases)
                first["plan"]["contract_version"] = version
                first["work"][counter] = 0
                with self.assertRaises(ValueError):
                    check_run(cases)


class BfsSamples(unittest.TestCase):
    def test_recompute_and_detect_route_drift(self):
        path = RESULTS / "s4-bfs-cache-cpu"
        self.assertEqual(check(path), 372)
        self.assertEqual(check(RESULTS / "s4-bfs-cache-repeat-cpu"), 372)
        for section, key, value in [("plan", "contract_version", 2),
                                    ("work", "chunks_read", 5), ("work", "chunk_cache_hits", 6),
                                    ("plan", "backend", "other"), ("work", "chunk_cache_peak_bytes", -1)]:
            records = json.loads((path / "samples.json").read_text(encoding="utf-8"))["cases"]
            records[0]["execution"][section][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                check_bfs_cache(records)
        with self.assertRaises(ValueError):
            check_bfs_cache(records[1:])

    def test_byte_weighted_lru_runs(self):
        for folder in ("s2-lru-windows", "s2-lru-repeat-windows"):
            run = RESULTS / folder
            self.assertEqual(check(run), 372)
            cases = json.loads((run / "samples.json").read_text(encoding="utf-8"))["cases"]
            row = next(r for r in cases if r["strategy"] == "ipc_lru")
            row["strategy"] = "ipc_foyer"
            with self.assertRaises(ValueError):
                check_bfs_cache(cases)

    def test_ordered_bfs_v3_observations(self):
        hashes = set()
        for folder in ("s4-bfs-cache-v3-cpu", "s4-bfs-cache-v3-repeat-cpu"):
            run = RESULTS / folder
            self.assertEqual(check(run), 372)
            raw = json.loads((run / "samples.json").read_text(encoding="utf-8"))
            hashes.add(raw["executable_sha256"])
            self.assertFalse(raw["debug_assertions"])
            cases = raw["cases"]
            self.assertEqual({r["execution"]["plan"]["contract_version"] for r in cases}, {3})
            for section, field, bad in (("plan", "edge_page_entries", 128),
                                        ("work", "pages_read", 0), ("work", "edges_scanned", 128)):
                record = cases[0]["execution"][section]
                original = record[field]
                record[field] = bad
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check_bfs_cache(cases)
                record[field] = original
        self.assertEqual(len(hashes), 1)

    def test_cancellable_bfs_runs(self):
        binaries = set()
        for folder in ("s4-bfs-cache-v2-cpu", "s4-bfs-cache-v2-repeat-cpu"):
            run = RESULTS / folder
            self.assertEqual(check(run), 372)
            raw = json.loads((run / "samples.json").read_text(encoding="utf-8"))
            self.assertFalse(raw["debug_assertions"])
            self.assertEqual({r["execution"]["plan"]["contract_version"] for r in raw["cases"]}, {2})
            binaries.add(raw["executable_sha256"])
        self.assertEqual(len(binaries), 1)

    def test_fresh_process_memory_samples(self):
        raw = json.loads((RESULTS / "s4-bfs-cache-windows.json").read_text(encoding="utf-8"))
        for limit, expected in [(0, 512), (1 << 20, 512), (16 << 20, 128), (None, 256)]:
            runs = [r for r in raw["runs"] if r["cap_bytes"] == limit]
            self.assertEqual(len(runs), 3)
            for run in runs:
                self.assertEqual(run["reads"], expected)
                self.assertEqual(run["hits"] + run["reads"], 512)
                self.assertEqual(run["peak_increase_bytes"],
                                 run["peak_after_bytes"] - run["peak_before_bytes"])
                if limit is not None:
                    self.assertLessEqual(run["decoded_peak_bytes"], limit)


class MstSamples(unittest.TestCase):
    def test_recompute_summaries(self):
        for run in RUNS:
            self.assertEqual(check(RESULTS / run), 372)

    def test_reproduce_inputs(self):
        for name, expected in {r["case_id"]: r["input_sha256"] for r in cases()}.items():
            digest = sha256()
            nodes = int(name.split("_")[-1])
            for u, v, weight in generate(nodes, name.startswith("light_chain")):
                digest.update(struct.pack("<IIf", u, v, weight))
            self.assertEqual(digest.hexdigest(), expected)

    def test_detect_route_or_memory_drift(self):
        for field, value in (("kernel", "other"), ("chunks_read", 42), ("passes", 0),
                             ("conversion_bytes", -1), ("workspace_bytes", 1)):
            records = cases()
            records[0]["execution"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_mst(records)
        with self.assertRaises(ValueError):
            check_mst(cases()[1:])


if __name__ == "__main__":
    unittest.main()
