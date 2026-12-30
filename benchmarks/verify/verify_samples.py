"""Recompute tg-bench sample counts and nearest-rank summaries without running TG."""
import argparse
import csv
import json
import math
import struct
from hashlib import sha256
from pathlib import Path


def check_mst(records: list[dict]) -> None:
    """Recompute v2 routing, decoded-array peaks and input identity across variants."""
    expected = {"attachment_16384": (16384, 81919, 163833),
                "random_65536": (65536, 2097152, 2097152),
                "light_chain_65536": (65536, 2097152, 2097152)}
    variants = {"resident_kruskal", "resident_boruvka", "ipc_kruskal", "ipc_boruvka"}
    if {(r["case_id"], r["strategy"]) for r in records} != {
            (case, variant) for case in expected for variant in variants}:
        raise ValueError("missing MST comparison")
    # Independent regeneration with little-endian <IIf> records lives in
    # test_verify_samples.py. Changes to these fixtures need a new case version.
    hashes = {
        "attachment_16384": "08f61b1c97c3097b55f8630a06f24b1082f7f412f6e0813d0bc8bbc88d4aa6eb",
        "random_65536": "5f0bc7c5297f8946845c6df879e13d54ba626dbbfb00061ac05927068cb4b974",
        "light_chain_65536": "f3bfbb0efe95b7a57fa16ab32ddda5f6e17baa473d9cd34f5f5c9d57ac9ce632",
    }
    for record in records:
        case = record["case_id"]
        nodes, edges, entries = expected[case]
        obs = record["execution"]
        if (record["case_version"] != 2 or obs["backend"] != "cpu"
                or record["edges"] != edges or obs["entries"] != entries
                or hashes[case] != record["input_sha256"]):
            raise ValueError(f"MST input or backend differs for {case}")
        source, algorithm = record["strategy"].split("_")
        disk = source == "ipc"
        kruskal = algorithm == "kruskal"
        kernel = "mst_kruskal_cpu_rayon" if kruskal else (
            "mst_boruvka_ooc_stream" if disk else "mst_boruvka_cpu")
        access = ("materialize" if kruskal else "chunks") if disk else "resident"
        passes = obs["passes"]
        chunks = nodes // 4096 if disk else 0
        if (obs["kernel"] != kernel or obs["access"] != access or obs["algorithm"] != algorithm
                or passes < 1 or (kruskal and passes != 1) or obs["chunks_read"] != passes * chunks):
            raise ValueError(f"inconsistent MST route for {case}")
        # Two 4096-row chunks. The attachment fixture's maximum degree makes
        # the conservative window cover all entries. The directed rows have degree 32.
        window_entries = entries if nodes == 16384 else 8192 * 32
        window = 8 * (8192 + 2 + window_entries) if disk else 0
        conversion = 12 * nodes + 8 + 8 * entries if disk and kruskal else 0
        workspace = 5 * nodes + (12 * entries if kruskal else 16 * nodes)
        output = (nodes - 1) * 12
        solve = workspace + output
        peak = conversion + max(solve, window) if conversion else solve + window
        if (obs["conversion_bytes"] != conversion or obs["window_bytes"] != window
                or obs["workspace_bytes"] != workspace or obs["output_bytes"] != output
                or obs["peak_bytes"] != peak):
            raise ValueError(f"inconsistent MST memory for {case}")


def check_bfs_cache(records: list[dict]) -> None:
    contracts = {r["execution"]["plan"].get("contract_version") for r in records}
    if contracts not in ({1}, {2}, {3}, {4}):
        raise ValueError("unknown or mixed BFS execution contracts")
    # Preserve the identity of archived Foyer measurements. Do not allow
    # different cache implementations in the same comparison.
    cache = "lru" if any(r["strategy"].endswith("_lru") for r in records) else "foyer"
    variants = {f"{source}_{mode}" for source in ("ipc", "graphar")
                for mode in ("window", cache, "auto")}
    if len(records) != 12 or {(r["case_id"], r["strategy"]) for r in records} != {
            (case, variant) for case in ("ordered", "revisit") for variant in variants}:
        raise ValueError("missing BFS comparison")
    for r in records:
        revisit = r["case_id"] == "revisit"
        auto = r["strategy"].endswith("_auto")
        cached = r["strategy"].endswith("_" + cache) or (auto and revisit)
        path = [block * 512 + row for block in range(16) for row in range(8)]
        if revisit:
            path = [block * 512 + row for row in range(8) for block in range(16)]
        digest = sha256(b"".join(struct.pack("<IIf", u, v, 1) for u, v in zip(path, path[1:])))
        obs = r["execution"]
        plan, work = obs["plan"], obs["work"]
        hits = (96 if auto else 112) if cached and revisit else 0
        requests = 128 if revisit else 16
        if contracts in ({3}, {4}) and (
                "edge_page_entries" not in plan or plan["edge_page_entries"] is not None
                or work.get("pages_read") != requests - hits or work.get("edges_scanned") != 127):
            raise ValueError("inconsistent BFS input page counts")
        if (r["case_version"] != 2 or r["edges"] != 127
                or r["input_sha256"] != digest.hexdigest()
                or plan["backend"] != "cpu" or plan["storage"] != "resident"
                or plan["kernel"] != "bfs_ordered_ooc_on_demand"
                or plan["chunk_cache_on_backtrack"] != auto
                or plan["nodes"] != 8192 or obs["output_batches"] != 8
                or work["levels"] != 128 or work["visited_nodes"] != 128
                or work["chunks_read"] != requests - hits or work["chunk_cache_hits"] != hits
                or not 0 <= work["chunk_cache_peak_bytes"] <= plan["chunk_cache_limit_bytes"]
                or (work["chunk_cache_peak_bytes"] > 0) != cached
                or plan["peak_host_bytes"] != plan["minimum_host_bytes"] + plan["chunk_cache_limit_bytes"]
                or obs["io"]["writes"] != 0):
            raise ValueError("inconsistent BFS input, plan or block reads")


def check_pagerank(records: list[dict]) -> None:
    """Rebuild the inputs and each of the four score vectors without TG."""
    contracts = {r["execution"]["plan"].get("contract_version") for r in records}
    if contracts not in ({1}, {2}, {3}):
        raise ValueError("unknown or mixed PageRank execution contracts")
    variants = {
        "resident": ("pagerank_flat_ooc_stream", 0, 0),
        "paged_scores": ("pagerank_scores_ooc_stream", 1, 0),
        "paged": ("pagerank_paged_ooc_stream", 1, 1),
    }
    expected = {(case, layout) for case in ("ordered", "striped") for layout in variants}
    if len(records) != len(expected) or {(r["case_id"], r["strategy"]) for r in records} != expected:
        raise ValueError("missing or duplicate PageRank layout")

    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    nodes = 8193
    for case in ("ordered", "striped"):
        pairs = list(range(4096))
        if case == "striped":
            pairs = [page * 1024 + group * 32 + local
                     for group in range(32) for page in range(4) for local in range(32)]
        digest = sha256(b"".join(struct.pack("<IIf", u, pairs[(u - 1) // 2], 1.0)
                                 for u in range(1, nodes))).hexdigest()
        score = [f32(1 / nodes)] * nodes
        for _ in range(4):
            dangling = score[0]
            base = (0.125 + 0.875 * dangling) / nodes
            result = [f32(base)] * nodes
            for k, dest in enumerate(pairs):
                result[dest] = f32(base + 0.875 * (score[2 * k + 1] + score[2 * k + 2]))
            residual = f32(sum(abs(x - y) for x, y in zip(score, result)))
            score = result

        for record in (r for r in records if r["case_id"] == case):
            obs = record["execution"]
            plan, work = obs["plan"], obs["work"]
            layout = record["strategy"]
            kernel, scores_paged, acc_paged = variants[layout]
            scratch = 9 * (4096 * scores_paged + 8192 * acc_paged)
            # Archived v1 measurements predate the split-row counters.
            if contracts in ({2}, {3}) and (
                    "edge_page_entries" not in plan or plan["edge_page_entries"] is not None
                    or work.get("edge_pages_read") != 68 or work.get("weights_read_ahead") != 0):
                raise ValueError("unexpected split rows on whole-chunk PageRank fixture")
            if (record["case_version"] != 2 or record["edges"] != 8192
                    or record["input_sha256"] != digest
                    or plan["kernel"] != kernel or plan["backend"] != "cpu" or plan["storage"] != layout
                    or plan["params"] != {"max_iters": 4, "alpha": 0.875, "tol_l1": 0.0}
                    or plan["score_frames"] != scores_paged or plan["accumulator_frames"] != acc_paged
                    or plan["nodes"] != nodes or plan["window_bytes"] != 8200
                    or plan["score_bytes"] != nodes * 4 or plan["accumulator_bytes"] != nodes * 8
                    or plan["peak_host_bytes"] > plan["available_host_bytes"]
                    or plan["peak_host_bytes"] != plan["minimum_host_bytes"]
                    or plan["scratch_bytes"] != scratch or plan["chunk_cache_limit_bytes"] != 0
                    or obs["output_batches"] != 9 or work["iterations"] != 4 or work["converged"]
                    or work["edges_scanned"] != 32768 or work["chunks_read"] != 68
                    or work["chunk_cache_hits"] != 0 or work["chunk_cache_peak_bytes"] != 0
                    or f32(work["residual_l1"]) != residual
                    or not math.isclose(work["score_sum"], sum(score), abs_tol=1e-10)
                    or not math.isclose(work["dangling_mass"], dangling, abs_tol=1e-12)):
                raise ValueError("inconsistent PageRank input, route or round result")
            for io, frames, width in [(obs["io"], scores_paged, 4096),
                                      (work["accumulator_io"], acc_paged, 8192)]:
                if (io["peak_frames"] != frames or io["read_bytes"] != io["reads"] * width
                        or io["written_bytes"] != io["writes"] * width
                        or (min(io["reads"], io["writes"]) > 0) != bool(frames)
                        or (not frames and (io["reads"] or io["writes"]))):
                    raise ValueError("inconsistent PageRank scratch I/O")


def check_sbm(records: list[dict]) -> None:
    """Rebuild each fixture and its full matrix from the input edges."""
    keys = {(case, path) for case in ("six", "hub") for path in ("resident", "ipc", "graphar")}
    if len(records) != len(keys) or {(r["case_id"], r["strategy"]) for r in records} != keys:
        raise ValueError("missing or duplicate SBM case")
    for case, groups, chunk_nodes in [("six", 2, 2), ("hub", 8, 1024)]:
        if case == "six":
            edges = [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (3, 4)]
            labels = [0, 0, 0, 1, 1, 1]
        else:
            edges = []
            labels = [i % groups for i in range(16384)]
            for v in range(1, len(labels)):
                parent = (v & (v - 1)) // 2
                edges.append((parent, v))
                if parent:
                    edges.append((0, v))
        n = len(labels)
        sizes = [labels.count(g) for g in range(groups)]
        degrees = [0] * n
        counts = [[0] * groups for _ in sizes]
        digest = sha256()
        for u, v in edges:
            digest.update(struct.pack("<IIf", u, v, 1))
            degrees[u] += 1
            degrees[v] += 1
            a, b = sorted((labels[u], labels[v]))
            counts[a][b] += 1
        digest.update(struct.pack(f"<{n + 1}I", *labels, groups))
        pairs = []
        for b in range(groups):
            for a in range(b + 1):
                total = math.comb(sizes[a], 2) if a == b else sizes[a] * sizes[b]
                pairs.append(dict(left=a, right=b, possible_dyads=total,
                                  observed_edges=counts[a][b], reason=None,
                                  probability=counts[a][b] / total))
        for r in records:
            if r["case_id"] != case:
                continue
            disk = r["strategy"] != "resident"
            fit = r["execution"]
            obs = fit["execution"]
            plan = obs["plan"]
            if (r["case_version"] != 2 or r["input_sha256"] != digest.hexdigest()
                    or r["edges"] != len(edges) or fit["observed_edges"] != len(edges)
                    or fit["group_sizes"] != sizes or fit["possible_dyads"] != math.comb(n, 2)
                    or fit["pairs"] != pairs):
                raise ValueError("incorrect SBM input or estimates")
            if (plan["model"] != "sbm" or plan["op"] != "sbm_fit"
                    or plan["method"] != "analytic_mle" or plan["contract_version"] != 1
                    or plan["nodes"] != n or plan["groups"] != groups
                    or plan["logical_edges"] != len(edges) or plan["backend"] != "cpu"
                    or plan["kernel"] != ("sbm_analytic_ooc_stream" if disk else "sbm_analytic_cpu")
                    or plan["access"] != ("chunks" if disk else "resident")
                    or obs["chunks_read"] != (math.ceil(n / chunk_nodes) if disk else 0)
                    or obs["solve_us"] < 0 or plan["memory_watermark_pct"] != 80
                    or plan["workspace_bytes"] != 4 * max(degrees)
                    or (plan["window_bytes"] > 0) != disk or plan["output_bytes"] <= 0
                    or plan["peak_bytes"] != sum(plan[k] for k in (
                        "workspace_bytes", "window_bytes", "output_bytes"))):
                raise ValueError("inconsistent SBM execution")


def check(folder: Path) -> int:
    data = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream))
    if data["schema_version"] != 1 or not data["verified"]:
        raise ValueError("unverified or unsupported sample format")
    if not summary or len(summary) != len(data["cases"]):
        raise ValueError("expected a summary for every case")
    count = data["samples_per_case"]
    if count <= 0:
        raise ValueError("sample count must be positive")
    seen = set()
    for row, record in zip(summary, data["cases"], strict=True):
        key = (record["case_id"], record["strategy"])
        if key in seen or key != (row["distribution"], row["strategy"]):
            raise ValueError(f"duplicate or mismatched case {key}")
        seen.add(key)
        samples = sorted(record["samples_ms"])
        if len(samples) != count or any(not math.isfinite(v) or v < 0 for v in samples):
            raise ValueError(f"invalid timings for {key}")
        if record["edges"] != int(row["edges"]):
            raise ValueError(f"edge count mismatch for {key}")
        for percentile in (50, 95):
            field = f"p{percentile}_ms"
            value = samples[math.ceil(percentile * count / 100) - 1]
            if record[field] != value or row[field] != f"{value:.3f}":
                raise ValueError(f"{key} inconsistent {field}")
    if data["operator"] == "mst" and any(r["case_version"] >= 2 for r in data["cases"]):
        check_mst(data["cases"])
    if data["operator"] == "pagerank":
        check_pagerank(data["cases"])
    if data["operator"] == "bfs_cache":
        check_bfs_cache(data["cases"])
    if data["operator"] == "sbm":
        check_sbm(data["cases"])
    return len(seen) * count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    for directory in parser.parse_args().results:
        print(f"Verified {check(directory)} samples in {directory}")
