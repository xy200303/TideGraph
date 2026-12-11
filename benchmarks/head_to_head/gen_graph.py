"""Generate one deterministic power-law graph for the TideGraph vs GraphScope comparison.

Writes `edges.csv` (`src,dst`), `nodes.csv` (`node_id`) and `dataset.json` (counts, seed, sha256),
so both benchmarks read byte-identical input and the run is reproducible.

Usage:
    python gen_graph.py --nodes 1000000 --out-dir ./data/1m
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import random


def generate(nodes: int, avg_degree: int, seed: int) -> list[tuple[int, int]]:
    """Preferential-attachment graph with a planted hub fraction, deterministic for a seed."""
    rng = random.Random(seed)
    edges: list[tuple[int, int]] = []
    targets: list[int] = []  # sampled with replacement to favour already-popular targets
    hubs = max(1, nodes // 1000)
    for node in range(1, nodes):
        if node < hubs:
            # Planted super-hubs: every hub connects to a spread of other nodes.
            picks = rng.sample(range(nodes), k=min(avg_degree * 8, nodes))
        elif not targets:
            picks = [0]
        else:
            picks = [targets[rng.randrange(len(targets))] for _ in range(avg_degree)]
        for target in picks:
            if target != node:
                edges.append((node, target))
                targets.append(target)
    return edges


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--avg-degree", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    edges = generate(args.nodes, args.avg_degree, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lines = ["src,dst"]
    lines.extend(f"{src},{dst}" for src, dst in edges)
    payload = "\n".join(lines) + "\n"
    (args.out_dir / "edges.csv").write_text(payload, encoding="utf-8")

    node_lines = ["node_id"]
    node_lines.extend(str(node) for node in range(args.nodes))
    (args.out_dir / "nodes.csv").write_text("\n".join(node_lines) + "\n", encoding="utf-8")

    manifest = {
        "nodes": args.nodes,
        "edges": len(edges),
        "avg_degree": args.avg_degree,
        "seed": args.seed,
        "edges_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }
    (args.out_dir / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
