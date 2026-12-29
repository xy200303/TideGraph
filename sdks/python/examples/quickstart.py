"""Runnable quickstart example for the `tidegraph` Python SDK."""

from __future__ import annotations

import tempfile
from pathlib import Path

import tidegraph as tg


def main() -> None:
    edges = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (2, 0, 1.0),
        (2, 3, 0.4),
        (3, 4, 1.0),
        (4, 5, 1.0),
        (5, 3, 1.0),
    ]
    g = tg.import_edges(edges, directed=False)
    print(f"Loaded graph: nodes={g.num_nodes}, edges={g.num_edges}, density={g.density:.3f}")

    with tg.use_engine("cpu"):
        pr = g.pagerank(alpha=0.85)
        labels, modularity = g.leiden(resolution=1.0)
        tris = g.triangles()
    print(
        f"PageRank sum={sum(pr):.4f}, communities={len(set(labels))}, "
        f"modularity={modularity:.4f}, triangles={tris.total_triangles}"
    )

    feats = tg.encode_features_slice(
        node_names=["item_0", "item_1", "item_2", "item_3"],
        feature_sets=[
            ["tag_rare_1", "tag_rare_2", "tag_common"],
            ["tag_rare_1", "tag_rare_2", "tag_common"],
            ["tag_rare_3", "tag_rare_4", "tag_common"],
            ["tag_rare_3", "tag_rare_4", "tag_common"],
        ],
    )
    sim_g = feats.build_jaccard(top_k=4, threshold_tau=0.35, engine="cpu")
    print(f"Fused Jaccard Top-K graph: nodes={sim_g.num_nodes}, edges={sim_g.num_edges}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        gar_path = str(Path(tmp_dir) / "demo.graphar")
        g.export_graphar(gar_path, chunk_nodes=3)
        disk_g = tg.import_graphar(gar_path, mode="lazy")
        hop1 = disk_g.subgraph(seeds=[0], hops=1)
        print(f"Out-of-core scanned={disk_g.is_disk_scanned}, 1-hop nodes={hop1.num_nodes}")


if __name__ == "__main__":
    main()
