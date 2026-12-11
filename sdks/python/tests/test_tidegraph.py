"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path


def test_version_and_in_memory_analytics(tmp_path: Path) -> None:
    assert tg.__version__ == "0.2.0"

    edges = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (2, 0, 1.0),
        (2, 3, 0.5),
        (3, 4, 1.0),
        (4, 5, 1.0),
        (5, 3, 1.0),
    ]
    g = tg.import_edges(edges, directed=False)
    assert g.num_nodes == 6
    assert g.num_edges == 14
    assert g.has_edge(0, 1)

    with tg.use_engine("cpu"):
        pr = g.pagerank(alpha=0.85)
        assert len(pr) == 6
        assert abs(sum(pr) - 1.0) < 1e-4

        tris = g.triangles()
        assert tris.total_triangles == 2

        labels, modularity = g.leiden(resolution=1.0)
        assert len(labels) == 6
        assert modularity > 0.1

        betw = g.betweenness_centrality()
        assert len(betw) == 6
        assert betw[2] > betw[0]
        assert betw[3] > betw[4]

    # Out-of-core GraphAr export & <1 MB lazy scan_graphar parity
    gar_dir = tmp_path / "toy.graphar"
    g.export_graphar(str(gar_dir), chunk_nodes=3)
    scanned = tg.scan_graphar(str(gar_dir))
    assert scanned.is_disk_scanned
    assert scanned.num_nodes == 6
    sub = scanned.subgraph(seeds=[0], hops=1)
    assert sub.num_nodes == 3


def test_feature_jaccard_and_dense_cosine_knn() -> None:
    feats = tg.encode_features_slice(
        node_names=["n0", "n1", "n2", "n3"],
        feature_sets=[
            ["f_rare_a", "f_rare_b", "f_hub"],
            ["f_rare_a", "f_rare_b", "f_hub"],
            ["f_rare_c", "f_rare_d", "f_hub"],
            ["f_rare_c", "f_rare_d", "f_hub"],
        ],
        weighted_idf=True,
    )
    sim_g = feats.build_jaccard(top_k=4, threshold_tau=0.35, engine="cpu")
    assert sim_g.num_nodes == 4
    assert sim_g.has_edge(0, 1)
    assert sim_g.has_edge(2, 3)

    vecs = tg.load_vectors(
        flat_data=[
            1.0, 0.0, 0.0, 0.0,
            0.98, 0.1, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.98, 0.1,
        ],
        dim=4,
    )
    knn_g = vecs.build_cosine_knn(top_k=2, threshold_tau=0.5, engine="cpu")
    assert knn_g.num_nodes == 4
    assert knn_g.has_edge(0, 1)
    assert knn_g.has_edge(2, 3)


def test_explicit_gpu_never_silently_downgrades() -> None:
    g = tg.import_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=True)
    # `scc` is a CPU-exact iterative algorithm; explicit GPU must fail fast with ValueError
    with pytest.raises(ValueError, match=r"unsupported|unavailable|GPU"):
        g.scc(engine="gpu")
