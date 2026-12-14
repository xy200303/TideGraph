"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path


def test_version_and_in_memory_analytics(tmp_path: Path) -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[.+-].*)?", tg.__version__)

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
    # `scc` is a CPU-exact iterative algorithm; an explicit GPU request must fail fast. Do not
    # silently run it on the CPU.
    with pytest.raises(tg.BackendUnsupportedError, match=r"unsupported|unavailable|GPU"):
        g.scc(engine="gpu")
    with pytest.raises(tg.TideGraphError):
        g.scc(engine="gpu")


def test_error_types_are_specific() -> None:
    with pytest.raises(tg.IoError):
        tg.import_csv("does/not/exist.csv")
    with pytest.raises(tg.InvalidArgumentError):
        # Deliberately outside EngineName; the native parser is what validates it.
        tg.set_engine(cast("tg.EngineName", "not-an-engine"))
    with pytest.raises(tg.TideGraphError):
        tg.import_csv("does/not/exist.csv")


def test_bulk_bytes_input_and_csr_buffers() -> None:
    # Same two triangles as the tuple path, passed as little-endian u32 payloads.
    src = bytes.fromhex("00000000" "01000000" "02000000")
    dst = bytes.fromhex("01000000" "02000000" "00000000")
    g = tg.import_edges_bytes(src, dst, directed=False)
    assert g.num_nodes == 3
    assert g.num_edges == 6
    assert g.has_edge(2, 0)

    indptr, indices, weights = g.csr_buffers()
    assert len(indptr) == (g.num_nodes + 1) * 8
    assert len(indices) == g.num_edges * 4
    assert len(weights) == g.num_edges * 4

    vecs = tg.load_vectors(
        flat_data=bytes.fromhex(
            "0000803f" "00000000" "00000000" "0000803f"
        ),
        dim=2,
    )
    knn = vecs.build_cosine_knn(top_k=1, threshold_tau=0.1, engine="cpu")
    assert knn.num_nodes == 2


def test_named_column_csv_and_out_of_core_scan_csv(tmp_path: Path) -> None:
    nodes_csv = tmp_path / "nodes.csv"
    edges_csv = tmp_path / "edges.csv"
    feats_csv = tmp_path / "features.csv"

    nodes_csv.write_text(
        "title,node_id,year\nDocA,P0,2022\nDocB,P1,2023\nDocC,P2,2024\nIsolated,P3,2025\n",
        encoding="utf-8",
    )
    edges_csv.write_text(
        "tx_id,src_id,rel_type,dst_id,score\n"
        "1,P0,cite,P1,0.9\n"
        "2,P1,cite,P2,0.8\n"
        "3,P2,cite,P0,0.85\n",
        encoding="utf-8",
    )
    feats_csv.write_text(
        "seq,node_id,summary,gene_list\n"
        "0,P0,a,BRCA1;TP53;EGFR\n"
        "1,P1,b,BRCA1;TP53;EGFR\n"
        "2,P2,c,KRAS;ALK;EGFR\n"
        "3,P3,d,KRAS;ALK;EGFR\n",
        encoding="utf-8",
    )

    g_mem = tg.import_csv(
        str(edges_csv),
        directed=False,
        src_col="src_id",
        dst_col="dst_id",
        weight_col="score",
        nodes_csv=str(nodes_csv),
        node_col="node_id",
    )
    g_scan = tg.scan_csv(
        str(edges_csv),
        directed=False,
        src_col="src_id",
        dst_col="dst_id",
        weight_col="score",
        nodes_csv=str(nodes_csv),
        node_col="node_id",
        chunk_nodes=2,
        cache_dir=str(tmp_path / "edge_cache"),
    )

    assert not g_mem.is_disk_scanned
    assert g_scan.is_disk_scanned
    assert g_mem.num_nodes == 4
    assert g_scan.num_nodes == 4
    assert g_mem.num_edges == 6
    assert g_scan.num_edges == 6
    assert g_scan.node_names() == ["P0", "P1", "P2", "P3"]

    pr_mem = g_mem.pagerank(engine="cpu")
    pr_scan = g_scan.pagerank(engine="cpu")
    for a, b in zip(pr_mem, pr_scan, strict=True):
        assert abs(a - b) < 1e-5

    fs_scan = tg.scan_features_csv(
        str(feats_csv),
        item_sep=";",
        node_col="node_id",
        features_col="gene_list",
        tile_nodes=2,
        cache_dir=str(tmp_path / "feat_cache"),
    )
    assert fs_scan.is_disk_scanned
    assert fs_scan.num_nodes == 4
    built = fs_scan.build_jaccard(top_k=2, threshold_tau=0.35, tile_nodes=2, engine="cpu")
    assert built.has_edge(0, 1)
    assert built.has_edge(2, 3)


def test_cross_sdk_parity_fixture() -> None:
    """Canonical two-triangle graph: the Go and C++ suites assert the same numbers.

    nodes 0-1-2 and 3-4-5, bridge 2-3, undirected, unit weights. Kept deliberately small so the
    expected values are exact instead of tolerance-based.
    """
    edges = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (2, 0, 1.0),
        (3, 4, 1.0),
        (4, 5, 1.0),
        (5, 3, 1.0),
        (2, 3, 1.0),
    ]
    g = tg.import_edges(edges, directed=False, num_nodes=6)
    assert g.num_nodes == 6
    assert g.num_edges == 14
    assert g.triangles(engine="cpu").total_triangles == 2
    assert len(set(g.wcc(engine="cpu"))) == 1
    assert len(g.bridges(engine="cpu")) == 1
    assert len(g.articulation_points(engine="cpu")) == 2
    assert abs(sum(g.pagerank(engine="cpu")) - 1.0) < 1e-4
    path = g.astar(0, 5, engine="cpu")
    assert path is not None
    assert path[1] == [0, 2, 3, 5]


def test_pluggable_backend_registry_graphscope_bridge_and_single_process_workers(
    tmp_path: Path,
) -> None:
    edges = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (2, 0, 1.0),
        (2, 3, 0.5),
        (3, 4, 1.0),
        (4, 5, 1.0),
        (5, 3, 1.0),
    ]
    g = tg.import_edges(edges, directed=False, num_nodes=6)
    gar_dir = tmp_path / "std.graphar"
    g.export_graphar(str(gar_dir), chunk_nodes=3)
    assert "property_groups:" in (gar_dir / "node.vertex.yml").read_text(encoding="utf-8")
    assert "property_groups:" in (gar_dir / "node_sim_node.edge.yml").read_text(encoding="utf-8")
    assert (gar_dir / "vertex" / "node" / "id" / "chunk0.parquet").exists()
    g_scan = tg.scan_graphar(str(gar_dir))

    # 1. Built-in backends are introspectable; unattached GraphScope fails fast:
    names = {b.name for b in tg.list_backends()}
    assert {"cpu", "wgpu", "cuda", "graphscope"}.issubset(names)
    with pytest.raises(tg.BackendUnavailableError):
        g.pagerank(engine="graphscope")
    with pytest.raises(tg.BackendUnsupportedError):
        g.scc(engine="graphscope")

    # 2. Attach a GraphScope session double exercising the real `session.g().add_vertices/add_edges`
    #    zero-CSV loader path on BOTH InMemory and DiskScanned GraphAr graphs:
    class FakeGsGraphBuilder:
        def __init__(self, directed: bool) -> None:
            self.directed = directed
            self.vertex_source: object = None
            self.edge_source: object = None

        def add_vertices(self, vertices: object, **_kwargs: object) -> FakeGsGraphBuilder:
            assert not (isinstance(vertices, str) and vertices.endswith(".csv"))
            self.vertex_source = vertices
            return self

        def add_edges(self, edge_data: object, **_kwargs: object) -> FakeGsGraphBuilder:
            assert not (isinstance(edge_data, str) and edge_data.endswith(".csv"))
            self.edge_source = edge_data
            return self

        def project(self, **_kwargs: object) -> dict[str, object]:
            return {
                "num_nodes": 6,
                "vertex_source": self.vertex_source,
                "edge_source": self.edge_source,
            }

    class FakeGsSession:
        def __init__(self) -> None:
            self.g_calls = 0

        def g(self, *, directed: bool = False, oid_type: str = "int64") -> FakeGsGraphBuilder:
            _ = oid_type
            self.g_calls += 1
            return FakeGsGraphBuilder(directed)

    class FakeGsModule:
        @staticmethod
        def pagerank(simple: dict[str, object], delta: float, max_round: int) -> list[float]:
            _ = (delta, max_round)
            n = int(simple["num_nodes"])  # type: ignore[arg-type]
            return [1.0 / n] * n

        @staticmethod
        def wcc(simple: dict[str, object]) -> list[int]:
            n = int(simple["num_nodes"])  # type: ignore[arg-type]
            return [0] * n

    fake_sess = FakeGsSession()
    tg.backends.register_graphscope(fake_sess, gs_module=FakeGsModule())
    try:
        pr_gs = g.pagerank(engine="graphscope")
        wcc_gs = g.wcc(engine="graphscope")
        assert len(pr_gs) == 6
        assert abs(sum(pr_gs) - 1.0) < 1e-6
        assert wcc_gs == [0, 0, 0, 0, 0, 0]
        # BackendCache must reuse the prepared GraphScope handle across multiple operators:
        assert fake_sess.g_calls == 1
        pr_scan_gs = g_scan.pagerank(engine="graphscope")
        assert len(pr_scan_gs) == 6
        assert fake_sess.g_calls == 2
        with pytest.raises(tg.BackendUnsupportedError):
            g.scc(engine="graphscope")
    finally:
        tg.unregister_backend("graphscope")

    # 3. Spawn 2 token-authed single-process TCP workers on InMemory & DiskScanned:
    with tg.start_worker("127.0.0.1:0", engine="cpu", token="py-tok-7") as w0, tg.start_worker(
        "127.0.0.1:0", engine="cpu", token="py-tok-7"
    ) as w1:
        cluster = tg.connect_cluster([w0.addr, w1.addr], name="py_dist", token="py-tok-7")
        cluster.ping_all()
        pr_cpu = g.pagerank(engine="cpu")
        pr_dist = g_scan.pagerank(engine="py_dist")
        for a, b in zip(pr_cpu, pr_dist, strict=True):
            assert abs(a - b) < 1e-5
        assert g_scan.wcc(engine="py_dist") == g.wcc(engine="cpu")
        assert g_scan.bfs(0, engine="py_dist") == g.bfs(0, engine="cpu")
        for a, b in zip(g.sssp(0, engine="cpu"), g_scan.sssp(0, engine="py_dist"), strict=True):
            assert abs(a - b) < 1e-5
        hits_cpu = g.hits(engine="cpu")
        hits_dist = g_scan.hits(engine="py_dist")
        for a, b in zip(hits_cpu[0], hits_dist[0], strict=True):
            assert abs(a - b) < 1e-5
        for a, b in zip(hits_cpu[1], hits_dist[1], strict=True):
            assert abs(a - b) < 1e-5
        assert g_scan.k_core(engine="py_dist") == g.k_core(engine="cpu")
        lpa_cpu = g.lpa(engine="cpu")
        lpa_dist = g_scan.lpa(engine="py_dist")
        assert lpa_cpu[0] == lpa_dist[0]
        assert abs(lpa_cpu[1] - lpa_dist[1]) < 1e-5
        tri_cpu = g.triangles(engine="cpu")
        tri_dist = g_scan.triangles(engine="py_dist")
        assert tri_cpu.total_triangles == tri_dist.total_triangles
        assert tri_cpu.per_node_triangles == tri_dist.per_node_triangles
        cc_cpu = g.clustering_coefficient(engine="cpu")
        cc_dist = g_scan.clustering_coefficient(engine="py_dist")
        for a, b in zip(cc_cpu, cc_dist, strict=True):
            assert abs(a - b) < 1e-5
        assert cluster.stats()["tx_bytes"] > 0

        fs = tg.encode_features_slice(
            ["N0", "N1", "N2", "N3"],
            [["a", "b"], ["a", "b"], ["c", "d"], ["c", "d"]],
            weighted_idf=True,
        )
        g_sim = fs.build_jaccard(top_k=2, threshold_tau=0.4, engine="py_dist")
        assert g_sim.has_edge(0, 1)
        assert g_sim.has_edge(2, 3)

        ippr_cpu = fs.implicit_ppr([0], engine="cpu")
        ippr_dist = fs.implicit_ppr([0], engine="py_dist")
        for a, b in zip(ippr_cpu[0], ippr_dist[0], strict=True):
            assert abs(a - b) < 1e-5
        for a, b in zip(ippr_cpu[1], ippr_dist[1], strict=True):
            assert abs(a - b) < 1e-5

        vs = tg.load_vectors(
            [1.0, 0.0, 0.99, 0.01, 0.0, 1.0, 0.02, 0.98],
            dim=2,
        )
        g_knn_cpu = vs.build_cosine_knn(top_k=2, threshold_tau=0.5, engine="cpu")
        g_knn_dist = vs.build_cosine_knn(top_k=2, threshold_tau=0.5, engine="py_dist")
        assert g_knn_dist.num_edges == g_knn_cpu.num_edges
        assert g_knn_dist.has_edge(0, 1)
        assert g_knn_dist.has_edge(2, 3)
