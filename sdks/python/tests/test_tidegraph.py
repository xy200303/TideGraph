"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

import importlib
import re
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path


def test_parallel_edges_and_multiple_loops() -> None:
    edges = [(0, 1, 1.0), (0, 1, 2.0), (1, 1, 1.0), (1, 1, 2.0)]
    for directed, entries in [(True, 4), (False, 6)]:
        g = tg.import_edges(edges, directed=directed, num_nodes=3)
        assert (g.num_edges, g.logical_num_edges, g.num_self_loops) == (entries, 4, 2)


def test_directed_triangle_results_survive_lazy_source(tmp_path: Path) -> None:
    edges = [
        (4, 0, 3.0),
        (0, 4, 2.0),
        (0, 4, 1.0),
        (0, 2, 4.0),
        (2, 4, 1.0),
        (4, 4, 9.0),
        (4, 1, 1.0),
    ]
    graph = tg.import_edges(edges, directed=True, num_nodes=6)
    path = str(tmp_path / "cross_chunk")
    graph.export_graphar(path, chunk_nodes=2)
    lazy = tg.import_graphar(path, mode="lazy")
    tri = lazy.triangles(engine="cpu")
    assert tri == graph.triangles(engine="cpu")
    assert lazy.clustering_coefficient(engine="cpu") == tri.local_clustering
    del lazy
    assert tri.total_triangles == 1
    assert tri.per_node_triangles == [1, 0, 1, 0, 1, 0]
    for actual, expected in zip(tri.local_clustering, [1, 0, 1, 0, 1 / 3, 0], strict=True):
        assert abs(actual - expected) < 1e-6
    assert abs(tri.average_clustering - 7 / 18) < 1e-12
    assert abs(tri.transitivity - 3 / 5) < 1e-12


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

    # Out-of-core GraphAr export & lazy import_graphar parity
    gar_dir = tmp_path / "toy.graphar"
    g.export_graphar(str(gar_dir), chunk_nodes=3)
    scanned = tg.import_graphar(str(gar_dir), mode="lazy")
    assert scanned.is_disk_scanned
    assert scanned.num_nodes == 6
    sub = scanned.subgraph(seeds=[0], hops=1)
    assert sub.num_nodes == 3


def test_top_k_neighbor_choices_across_builders(tmp_path: Path) -> None:
    vectors = tg.load_vectors([1.0] * 4, dim=1)
    features = tg.encode_features_slice(
        node_names=["a", "b", "c", "d"], feature_sets=[["same"]] * 4, weighted_idf=False
    )
    for build in (vectors.build_cosine_knn, features.build_jaccard, features.build_minhash):
        directed = build(top_k=1, tile_nodes=2, engine="cpu")
        assert directed.is_directed and directed.num_edges == 4
        mutual = build(top_k=1, tile_nodes=2, neighbors="mutual", engine="cpu")
        assert not mutual.is_directed and mutual.logical_num_edges == 1
        assert mutual.has_edge(0, 1) and mutual.has_edge(1, 0)
        union = build(
            top_k=1,
            tile_nodes=2,
            neighbors="union",
            out_dir=str(tmp_path / build.__name__),
            return_disk_scanned=True,
            engine="cpu",
        )
        assert not union.is_directed and union.is_disk_scanned
        assert (union.num_edges, union.logical_num_edges, union.num_self_loops) == (6, 3, 0)
        assert union.has_edge(0, 3) and not mutual.has_edge(0, 3)
    with pytest.raises(tg.InvalidArgumentError, match="neighbors"):
        vectors.native_handle.build_cosine_knn(neighbors="bad")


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
            1.0,
            0.0,
            0.0,
            0.0,
            0.98,
            0.1,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.98,
            0.1,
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
    src = bytes.fromhex("000000000100000002000000")
    dst = bytes.fromhex("010000000200000000000000")
    g = tg.import_edges_bytes(src, dst, directed=False)
    assert g.num_nodes == 3
    assert g.num_edges == 6
    assert g.has_edge(2, 0)

    indptr, indices, weights = g.csr_buffers()
    assert len(indptr) == (g.num_nodes + 1) * 8
    assert len(indices) == g.num_edges * 4
    assert len(weights) == g.num_edges * 4

    vecs = tg.load_vectors(
        flat_data=bytes.fromhex("0000803f00000000000000000000803f"),
        dim=2,
    )
    knn = vecs.build_cosine_knn(top_k=1, threshold_tau=0.1, engine="cpu")
    assert knn.num_nodes == 2


def test_named_column_csv_modes(tmp_path: Path) -> None:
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
    g_scan = tg.import_csv(
        str(edges_csv),
        mode="lazy",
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

    fs_scan = tg.load_features_csv(
        str(feats_csv),
        mode="lazy",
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
    g_scan = tg.import_graphar(str(gar_dir), mode="lazy")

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
    gs = tg.backends.register_graphscope(fake_sess, gs_module=FakeGsModule())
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
        assert gs.registration is not None
        assert tg.unregister_backend(gs.registration)

    # 3. Spawn 2 token-authed single-process TCP workers on InMemory & DiskScanned:
    scratch = tmp_path / "candidate-scratch"
    scratch.mkdir()
    with (
        tg.start_worker(
            "127.0.0.1:0",
            engine="cpu",
            token="py-tok-7",
            shared_root=str(tmp_path),
            output_root=str(tmp_path),
            scratch_dir=str(scratch),
        ) as w0,
        tg.start_worker(
            "127.0.0.1:0",
            engine="cpu",
            token="py-tok-7",
            shared_root=str(tmp_path),
            output_root=str(tmp_path),
            scratch_dir=str(scratch),
        ) as w1,
    ):
        cluster = tg.connect_cluster([w0.addr, w1.addr], name="py_dist", token="py-tok-7")
        cluster.ping_all()
        pr_cpu = g.pagerank(engine="cpu")
        mount = tg.connect_cluster(
            [w0.addr, w1.addr], name="py_shared", token="py-tok-7", shared_root=str(tmp_path)
        )
        via_mount = g_scan.pagerank(engine=mount.name)
        pr_dist = g_scan.pagerank(engine="py_dist")
        assert mount.stats()["release_failures"] == cluster.stats()["release_failures"] == 0
        for worker in (w0, w1):
            counters = worker.stats()
            assert counters["installed_partitions"] == 0
            assert counters["mount_chunks"] == 4
            assert counters["mount_decoded_bytes"] == 2 * (8 * 8 + 8 * g.num_edges)
            assert counters["mount_object_gets"] == counters["mount_object_body_bytes"] == 0
        for actual in (via_mount, pr_dist):
            for a, b in zip(pr_cpu, actual, strict=True):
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
        built = fs.build_jaccard(
            top_k=2,
            threshold_tau=0.4,
            tile_nodes=1,
            out_dir=str(tmp_path / "shared-top-k"),
            work_dir=str(tmp_path),
            return_disk_scanned=True,
            engine=mount.name,
        )
        assert built.is_disk_scanned
        assert built.num_edges == g_sim.num_edges
        assert built.has_edge(0, 1) and built.has_edge(2, 3)
        stats = mount.stats()
        assert stats["top_k_partition_receipts"] == 2
        assert stats["top_k_result_bytes"] == 0
        assert stats["top_k_anchor_tasks"] == 4
        assert stats["top_k_checkpoint_hits"] == 0
        recovered = fs.build_jaccard(
            top_k=2,
            threshold_tau=0.4,
            tile_nodes=1,
            out_dir=str(tmp_path / "recovered-top-k"),
            work_dir=str(tmp_path),
            return_disk_scanned=True,
            engine=mount.name,
        )
        assert recovered.num_edges == built.num_edges
        assert recovered.has_edge(0, 1) and recovered.has_edge(2, 3)
        resumed = mount.stats()
        assert resumed["top_k_anchor_tasks"] == 4
        assert resumed["top_k_checkpoint_hits"] == 4
        assert resumed["top_k_result_bytes"] == 0
        assert stats["top_k_candidate_pages"] == 2
        assert stats["top_k_dictionary_pages"] == 2
        assert stats["top_k_receipt_bytes"] > 0
        assert cluster.stats()["top_k_result_bytes"] > 0
        for worker in (w0, w1):
            counters = worker.stats()
            assert counters["top_k_candidate_hits"] > 0
            assert counters["top_k_candidate_evictions"] == 0
            assert counters["top_k_candidate_reads"] == counters["top_k_candidate_writes"] == 0
            assert (
                counters["top_k_candidate_read_bytes"]
                == counters["top_k_candidate_written_bytes"]
                == 0
            )
        assert not any(scratch.iterdir())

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

        assert tg.unregister_backend(mount.registration)
        assert tg.unregister_backend(cluster.registration)
    with pytest.raises(tg.InvalidArgumentError, match="worker is closed"):
        w0.stats()

    # 4. In-process & TCP GPU worker routing (`worker_engine="gpu"` / `start_worker(engine="gpu")`):
    inproc_cpu = tg.register_inproc_cluster(2, name="py_inproc_cpu", worker_engine="cpu")
    assert inproc_cpu.world_size == 2
    assert g.wcc(engine="py_inproc_cpu") == g.wcc(engine="cpu")

    has_phys_gpu = any(b.tier == "local_gpu" and b.available for b in tg.list_backends())
    inproc_gpu = tg.register_inproc_cluster(2, name="py_inproc_gpu", worker_engine="gpu")
    assert inproc_gpu.world_size == 2
    if has_phys_gpu:
        pr_inproc_gpu = g_scan.pagerank(engine="py_inproc_gpu")
        for a, b in zip(g.pagerank(engine="cpu"), pr_inproc_gpu, strict=True):
            assert abs(a - b) < 1e-4
        tri_inproc_gpu = g_scan.triangles(engine="py_inproc_gpu")
        assert tri_inproc_gpu.total_triangles == g.triangles(engine="cpu").total_triangles
        with (
            tg.start_worker("127.0.0.1:0", engine="gpu") as gw0,
            tg.start_worker("127.0.0.1:0", engine="gpu") as gw1,
        ):
            gcluster = tg.connect_cluster([gw0.addr, gw1.addr], name="py_tcp_gpu")
            gcluster.ping_all()
            pr_tcp_gpu = g_scan.pagerank(engine="py_tcp_gpu")
            for a, b in zip(g.pagerank(engine="cpu"), pr_tcp_gpu, strict=True):
                assert abs(a - b) < 1e-4
            assert g_scan.k_core(engine="py_tcp_gpu") == g.k_core(engine="cpu")
    else:
        with pytest.raises(tg.BackendUnavailableError):
            g.pagerank(engine="py_inproc_gpu")


def test_zero_copy_views_arrow_pycapsule_dynamic_temporal_and_f16_knn() -> None:
    # 1. Dynamic `DeltaOverlay` + Temporal timestamps + Zero-copy `BufferView`:
    g = tg.import_temporal_edges(
        [
            (0, 1, 1.0, 1000),
            (1, 2, 2.0, 2000),
            (2, 0, 1.5, 1500),
        ],
        directed=True,
        num_nodes=4,
    )
    assert g.has_timestamps
    assert g.pending_delta_edges == 0
    assert g.edge_timestamp_ms(1, 2) == 2000

    g.add_temporal_edges([(1, 2, 3.5, 5000), (2, 3, 0.75, 6000)])
    g.remove_edges([(0, 1)])
    assert g.pending_delta_edges > 0
    assert not g.has_edge(0, 1)
    wt_12 = g.edge_weight(1, 2)
    assert wt_12 is not None and abs(wt_12 - 3.5) < 1e-5
    assert g.edge_timestamp_ms(1, 2) == 5000

    g.compact()
    assert g.pending_delta_edges == 0
    assert g.num_edges == 3

    ip_view, idx_view, wt_view = g.csr_views()
    assert ip_view.dtype == "int64"
    assert idx_view.dtype == "uint32"
    assert wt_view.dtype == "float32"
    assert ip_view.shape == [5]
    assert idx_view.shape == [3]
    assert wt_view.shape == [3]

    # Pointer identity & protocol compliance on `BufferView`:
    ip_iface = ip_view.__array_interface__
    assert ip_iface["version"] == 3
    assert ip_iface["data"] == (ip_view.data_ptr, True)
    ip_bytes, idx_bytes, wt_bytes = g.csr_buffers()
    assert ip_view.to_bytes() == ip_bytes
    assert idx_view.to_bytes() == idx_bytes
    assert wt_view.to_bytes() == wt_bytes

    assert ip_view.__dlpack_device__() == (1, 0)
    cap_zero_copy = ip_view.__dlpack__()
    cap_copied = ip_view.__dlpack__(copy=True)
    assert cap_zero_copy is not None
    assert cap_copied is not None
    with pytest.raises(BufferError):
        ip_view.__dlpack__(dl_device=(2, 0))

    schema_cap, array_cap = wt_view.__arrow_c_array__()
    assert schema_cap is not None
    assert array_cap is not None

    ei_view = g.edge_index_view()
    assert ei_view.shape == [2, 3]
    assert ei_view.dtype == "int64"
    ts_view = g.timestamps_view()
    assert ts_view is not None
    assert ts_view.shape == [3]

    sliced = g.filter_time_window(1200, 5500)
    assert sliced.num_edges == 2

    # 2. Arrow ingestion + real `__arrow_c_stream__` / `__arrow_c_array__` PyCapsule round-trip
    #    + multi-column vertex/edge property filtering:
    g_arrow = tg.import_arrow(
        {
            "src": ["D0", "D1", "D2", "D0"],
            "dst": ["D1", "D2", "D0", "D3"],
            "score": [0.9, 0.85, 0.8, 0.15],
            "ts_ms": [100, 200, 300, 400],
            "rel_type": ["binds", "binds", "inhibits", "noise"],
        },
        src_col="src",
        dst_col="dst",
        weight_col="score",
        timestamp_col="ts_ms",
        directed=True,
    )
    assert g_arrow.num_nodes == 4
    assert g_arrow.num_edges == 4
    ep_view = g_arrow.edge_properties()
    assert ep_view is not None
    assert ep_view.num_rows == 4
    assert "rel_type" in ep_view.column_names

    # Attach vertex properties, then round-trip `ArrowRecordBatchView` via BOTH `__arrow_c_stream__`
    # AND `__arrow_c_array__` PyCapsule protocols onto a second graph with zero external packages:
    g_arrow.set_node_properties(
        {
            "role": ["drug", "target", "pathway", "noise"],
            "confidence": [0.95, 0.90, 0.88, 0.12],
            "validated": [True, True, True, False],
        }
    )
    np_view = g_arrow.node_properties()
    assert np_view is not None
    assert np_view.num_rows == 4

    class ArrayOnlyAdapter:
        def __init__(self, inner: tg.ArrowRecordBatchView) -> None:
            self._inner = inner

        def __arrow_c_array__(self, requested_schema: object = None) -> tuple[object, object]:
            return self._inner.__arrow_c_array__(requested_schema)

    g_copy = tg.import_edges([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], directed=True, num_nodes=4)
    # Exercises `__arrow_c_stream__` consumer path:
    g_copy.set_node_properties(np_view)
    # Exercises `__arrow_c_array__` consumer path:
    g_copy.set_node_properties(ArrayOnlyAdapter(np_view))
    assert g_copy.node_properties() is not None

    mask_sub = tg.encode_roaring([0, 1, 2])
    sub_n = g_arrow.filter_time_window(100, 350).filter_nodes_roaring(mask_sub)
    assert sub_n.num_nodes == 3
    assert sub_n.num_edges == 3

    # 3. `f16` mixed-precision Cosine KNN + pure zero-compute Cosmograph HTML visualization:
    vs = tg.load_vectors(
        [1.0, 0.0, 0.0, 0.98, 0.02, 0.0, 0.0, 1.0, 0.0, 0.0, 0.98, 0.02],
        dim=3,
    )
    g_f16 = vs.build_cosine_knn(top_k=1, threshold_tau=0.5, precision="f16", engine="cpu")
    assert g_f16.has_edge(0, 1)
    assert g_f16.has_edge(2, 3)

    # Pure zero-compute HTML export: no hidden community or layout algorithm runs automatically
    raw_html = g_arrow.to_html(title="Raw Graph View", dark_mode=True)
    assert "@cosmos.gl/graph@3.6.2" in raw_html
    assert '"has_communities":false' in raw_html
    assert '"has_coords":false' in raw_html
    assert "Raw Graph View" in raw_html
    assert 'data-theme="dark"' in raw_html

    # Explicit caller-computed layout & communities passed into export:
    labels, _ = g_arrow.leiden(resolution=1.0, engine="cpu")
    xs, ys = g_arrow.layout_forceatlas2(iterations=30, communities=labels)
    assert len(xs) == 4
    assert len(ys) == 4
    comm_html = g_arrow.to_html(
        title="Drug Target Communities",
        coords=(xs, ys),
        communities=labels,
        dark_mode=True,
    )
    assert "@cosmos.gl/graph@3.6.2" in comm_html
    assert '"has_communities":true' in comm_html
    assert '"has_coords":true' in comm_html

    # 4. Optional ecosystem zero-copy check if NumPy is installed in the test runner:
    np: Any | None = None
    try:
        np = importlib.import_module("numpy")
    except ModuleNotFoundError:
        np = None
    if np is not None:
        arr_ip: Any = np.asarray(ip_view)
        assert arr_ip.__array_interface__["data"][0] == ip_view.data_ptr
        if hasattr(np, "from_dlpack"):
            dl_wt: Any = np.from_dlpack(wt_view)
            assert dl_wt.__array_interface__["data"][0] == wt_view.data_ptr


def test_programmable_edge_kernel_implicit_graph_and_propagate_semirings(tmp_path: Any) -> None:
    from math import exp

    decay_rate = 0.05

    @tg.edge_kernel
    def causal_multimodal_edge(u: Any, v: Any) -> float | None:
        if u.region != v.region or v.ts_ms < u.ts_ms:
            return tg.no_edge()
        sim = 0.6 * tg.cosine(u, v) + 0.4 * tg.jaccard(u, v)
        dt_sec = (v.ts_ms - u.ts_ms) / 1000.0
        w = sim * exp(-decay_rate * dt_sec)
        return tg.edge(weight=w, raw_sim=sim, dt_sec=dt_sec)

    nodes = {
        "region": ["APAC", "APAC", "APAC", "EMEA", "EMEA", "EMEA"],
        "ts_ms": [1_735_000_000_000 + i * 1_000 for i in range(6)],
        "risk": [0.9, 0.2, 0.1, 0.8, 0.3, 0.1],
    }
    vecs = tg.load_vectors(
        [
            1.0,
            0.0,
            0.95,
            0.05,
            0.85,
            0.15,
            0.0,
            1.0,
            0.08,
            0.92,
            0.20,
            0.80,
        ],
        dim=2,
    )
    feats = tg.encode_features_slice(
        [f"N{i}" for i in range(6)],
        [
            ["IP_A", "DEV_1"],
            ["IP_A", "DEV_1", "CARD_9"],
            ["IP_A", "CARD_9"],
            ["IP_B", "DEV_2"],
            ["IP_B", "DEV_2"],
            ["IP_B"],
        ],
    )

    g_cpu = tg.build_edges(
        causal_multimodal_edge,
        nodes=nodes,
        vectors=vecs,
        sparse_features=feats,
        top_k=3,
        threshold_tau=0.1,
        engine="cpu",
    )
    assert g_cpu.num_nodes == 6
    assert g_cpu.num_edges > 0
    # Causal + region check: no EMEA -> APAC cross-region or backward-in-time edges!
    for u_id in range(6):
        nbrs, _ = g_cpu.neighbors(u_id)
        for v_id in nbrs:
            assert v_id > u_id
            assert (u_id < 3) == (v_id < 3)

    ep = g_cpu.edge_properties()
    assert ep is not None
    assert set(ep.column_names) == {"raw_sim", "dt_sec"}
    assert ep.num_rows == g_cpu.num_edges

    # Bucket blocking gives exact parity when kernel guards on `u.region == v.region`:
    g_bucket = tg.build_edges(
        causal_multimodal_edge,
        nodes=nodes,
        vectors=vecs,
        sparse_features=feats,
        top_k=3,
        threshold_tau=0.1,
        blocking=tg.block_bucket("region"),
        engine="cpu",
    )
    assert g_cpu.csr_arrays() == g_bucket.csr_arrays()

    # Two-stage `Graph.map_edges` refinement:
    @tg.edge_kernel
    def boost_recent(u: Any, v: Any, e: Any) -> float | None:
        if e.dt_sec > 1.5:
            return None
        return e.weight * (1.0 + 0.5 * u.risk)

    g_mapped = g_cpu.map_edges(boost_recent, nodes=nodes, engine="cpu")
    with pytest.raises((tg.BackendUnavailableError, tg.BackendUnsupportedError)):
        g_cpu.map_edges(boost_recent, nodes=nodes, engine="gpu")
    assert 0 < g_mapped.num_edges <= g_cpu.num_edges

    # Zero-edge `ImplicitGraph` exact parity vs explicit N*(N-1) directed graph:
    q_fac = [0.8, 0.2, 0.6, 0.4, 0.3, 0.7, 0.1, 0.9]
    k_fac = [0.7, 0.3, 0.5, 0.5, 0.4, 0.6, 0.2, 0.8]
    ig = tg.ImplicitGraph(q_fac, dim=2, key_factors=k_fac, feature_map="identity")
    explicit_edges: list[tuple[int, int, float]] = []
    for u in range(4):
        for v in range(4):
            if u != v:
                w = q_fac[2 * u] * k_fac[2 * v] + q_fac[2 * u + 1] * k_fac[2 * v + 1]
                explicit_edges.append((u, v, w))
    g_exp = tg.import_edges(explicit_edges, directed=True, num_nodes=4)
    pr_ig = ig.pagerank(alpha=0.85, max_iters=60, tol_l1=1e-7)
    pr_ex = g_exp.pagerank(alpha=0.85, max_iters=60, tol_l1=1e-7, engine="cpu")
    for a, b in zip(pr_ig, pr_ex, strict=True):
        assert abs(a - b) < 1e-5
    assert ig.materialize_topk(top_k=2).num_edges == 8

    # Programmable `Graph.propagate` (Noisy-OR Contagion) across CPU, OOC, Distributed, and GPU:
    @tg.message_kernel
    def contagion_msg(u: Any, v: Any, e: Any) -> float:
        return u.state * tg.clamp(e.weight, 0.0, 1.0) * (0.5 + 0.5 * v.risk)

    @tg.update_kernel
    def contagion_upd(v: Any, agg: float) -> float:
        return max(v.init, agg)

    init_risk = [0.9, 0.0, 0.0, 0.8, 0.0, 0.0]
    res_cpu = g_cpu.propagate(
        init_risk,
        message=contagion_msg,
        reduce="noisy_or",
        update=contagion_upd,
        nodes=nodes,
        max_iters=10,
        engine="cpu",
    )
    assert len(res_cpu.states) == 6
    assert res_cpu.states[1] > 0.0 and res_cpu.states[2] > 0.0

    gar_dir = str(tmp_path / "prop_ooc.graphar")
    g_cpu.export_graphar(gar_dir, chunk_nodes=2)
    restored = tg.import_graphar(gar_dir)
    saved = restored.edge_properties()
    assert saved is not None
    assert saved.column_names == ep.column_names
    assert saved.num_rows == ep.num_rows
    assert restored.csr_arrays() == g_cpu.csr_arrays()
    g_ooc = tg.import_graphar(gar_dir, mode="lazy")
    res_ooc = g_ooc.propagate(
        init_risk,
        message=contagion_msg,
        reduce="noisy_or",
        update=contagion_upd,
        nodes=nodes,
        max_iters=10,
        engine="cpu",
    )
    for a, b in zip(res_cpu.states, res_ooc.states, strict=True):
        assert abs(a - b) < 1e-5

    w1 = tg.start_worker("127.0.0.1:0", engine="cpu")
    w2 = tg.start_worker("127.0.0.1:0", engine="cpu")
    propagation_cluster = None
    try:
        propagation_cluster = tg.connect_cluster([w1.addr, w2.addr], name="py_prop_dist")
        cluster = propagation_cluster
        g_dist = tg.build_edges(
            causal_multimodal_edge,
            nodes=nodes,
            vectors=vecs,
            sparse_features=feats,
            top_k=3,
            threshold_tau=0.1,
            engine=cluster.name,
        )
        assert g_cpu.csr_arrays() == g_dist.csr_arrays()

        res_dist = g_cpu.propagate(
            init_risk,
            message=contagion_msg,
            reduce="noisy_or",
            update=contagion_upd,
            nodes=nodes,
            max_iters=10,
            engine=cluster.name,
        )
        for a, b in zip(res_cpu.states, res_dist.states, strict=True):
            assert abs(a - b) < 1e-5
    finally:
        if propagation_cluster is not None:
            assert tg.unregister_backend(propagation_cluster.registration)
        w1.shutdown()
        w2.shutdown()

    gpu_avail = any(b.name == "wgpu" and b.available for b in tg.list_backends())
    if gpu_avail:
        g_gpu = tg.build_edges(
            causal_multimodal_edge,
            nodes=nodes,
            vectors=vecs,
            sparse_features=feats,
            top_k=3,
            threshold_tau=0.1,
            engine="gpu",
        )
        ip_c, idx_c, w_c = g_cpu.csr_arrays()
        ip_g, idx_g, w_g = g_gpu.csr_arrays()
        assert ip_c == ip_g and idx_c == idx_g
        for a, b in zip(w_c, w_g, strict=True):
            assert abs(a - b) < 1e-5
        res_gpu = g_cpu.propagate(
            init_risk,
            message=contagion_msg,
            reduce="noisy_or",
            update=contagion_upd,
            nodes=nodes,
            max_iters=10,
            engine="gpu",
        )
        for a, b in zip(res_cpu.states, res_gpu.states, strict=True):
            assert abs(a - b) < 1e-4


def test_delta_zero_copy_subgraph_compact_to_ipc_and_postgres_api(tmp_path: Any) -> None:
    import pytest

    g = tg.import_edges([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], directed=True, num_nodes=4)
    g.set_auto_compact_threshold(100_000)
    g.add_edges([(2, 4, 2.5), (4, 5, 1.5)])
    g.remove_edges([(2, 3)])
    pending = g.pending_delta_edges
    assert pending > 0

    sub = g.subgraph([1], hops=2)
    assert g.pending_delta_edges == pending
    assert sub.num_nodes == 3  # {1, 2, 4} since (2, 3) was tombstoned!

    ipc_prefix = str(tmp_path / "delta_snap")
    g.compact_to_ipc(ipc_prefix)
    assert g.pending_delta_edges == pending
    reloaded = tg.import_ipc(ipc_prefix)
    assert reloaded.num_nodes == 6
    assert reloaded.has_edge(2, 4)
    assert not reloaded.has_edge(2, 3)

    with pytest.raises(tg.InvalidArgumentError):
        tg.import_pg("host=127.0.0.1", " ; ")
    with pytest.raises(tg.InvalidArgumentError):
        g.export_pg("host=127.0.0.1", "edges; DROP TABLE users")
    if not tg.has_postgres_backend():
        with pytest.raises(tg.BackendUnavailableError):
            tg.load_vectors_pg("host=127.0.0.1", "SELECT id, emb FROM docs")


def test_roaring_bitmap_masks_and_redb_meta_store(tmp_path: Any) -> None:
    # Two triangles (0-1-2) and (3-4-5) joined by bridge (2-3):
    g = tg.import_edges(
        [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (0, 2, 1.0),
            (2, 3, 1.0),
            (3, 4, 1.0),
            (4, 5, 1.0),
            (3, 5, 1.0),
        ],
        directed=False,
        num_nodes=6,
    )
    mask = tg.encode_roaring([0, 1, 2])
    assert isinstance(mask, bytes) and len(mask) > 0
    assert tg.decode_roaring(mask) == [0, 1, 2]

    sub = g.filter_nodes_roaring(mask)
    assert sub.num_nodes == 3 and sub.num_edges == 6

    khop = g.subgraph_roaring([2], mask, hops=2)
    assert khop.num_nodes == 3  # bridge 2-3 excluded by mask!

    hops = g.bfs_roaring(0, mask)
    assert hops[:3] == [0, 1, 1]
    assert hops[3] == 0xFFFFFFFF

    pr = g.pagerank_roaring(mask)
    assert pr[3] == 0.0 and abs(sum(pr[:3]) - 1.0) < 1e-4

    ppr = g.ppr_roaring([0], mask)
    assert ppr[3] == 0.0 and ppr[0] > ppr[1]

    labels, _mod = g.leiden_roaring(mask)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == 0xFFFFFFFF

    assert tg.has_redb_backend()
    db_file = str(tmp_path / "local_meta.redb")
    store = tg.MetaStore.open(db_file)
    ids = store.intern_nodes(["u:alice", "u:bob", "u:alice", "u:carol"])
    assert ids == [0, 1, 0, 2]
    assert store.num_nodes == 3
    assert store.lookup_id("u:bob") == 1
    assert store.lookup_key(2) == "u:carol"

    store.set_watermark("kg", 41, snapshot_path="snap_41")
    wm = store.get_watermark("kg")
    assert wm is not None and wm.last_seq_id == 41 and wm.snapshot_path == "snap_41"

    sp_ids = store.intern_space_nodes("tenant1:kg", ["svc:a", "svc:b", "svc:a", "svc:c"])
    assert sp_ids == [0, 1, 0, 2]
    assert store.resolve_space_nodes("tenant1:kg", [2, 999, 0]) == ["svc:c", "", "svc:a"]


def test_typed_provenance_context_and_causal_subgraphs() -> None:
    assert isinstance(tg.has_object_store_backend(), bool)
    g = tg.import_typed_edges(
        [
            (0, 1, 2.0, 1, 9001),
            (1, 2, 2.0, 2, 9002),
            (3, 2, 2.0, 2, 9003),
        ],
        directed=True,
        num_nodes=4,
        node_types=[1, 2, 3, 1],
    )
    assert g.node_type(2) == 3
    g.add_typed_edges([(2, 0, 1.0, 3, 9004)])
    g.set_node_types([(2, 5)])
    ctx = g.context_subgraph([(0, 1.0), (3, 1.0)], max_nodes=8, max_edges=8)
    node_ids = {n.node_id for n in ctx.nodes}
    assert {0, 1, 2, 3}.issubset(node_ids)
    seq_ids = {e.edge_seq_id for e in ctx.edges}
    assert 9001 in seq_ids and 9003 in seq_ids
    assert ctx.subgraph.num_nodes == len(ctx.nodes)

    gt = tg.import_temporal_edges(
        [
            (0, 1, 1.0, 100),
            (1, 2, 1.0, 250),
            (1, 3, 1.0, 50),
        ],
        directed=True,
        num_nodes=4,
    )
    causal = gt.causal_subgraph([0], order="strictly_increasing")
    c_ids = {n.node_id for n in causal.nodes}
    assert c_ids == {0, 1, 2}
    assert causal.subgraph.has_timestamps
    assert [e.timestamp_ms for e in causal.subgraph.causal_subgraph([0]).edges] == [100, 250]


def test_subgraph_dispatch_and_lazy_replay(tmp_path: Path) -> None:
    graph = tg.import_temporal_edges(
        [(0, 1, 1.0, 12), (0, 1, 2.0, 10), (1, 2, 1.0, 25)], directed=True
    )
    prefix = str(tmp_path / "observations")
    graph.export_ipc(prefix)
    for source in (graph, tg.import_ipc(prefix, mode="lazy", chunk_nodes=1)):
        with tg.use_engine("gpu"):
            with pytest.raises((tg.BackendUnavailableError, tg.BackendUnsupportedError)):
                source.context_subgraph([2])
            with pytest.raises((tg.BackendUnavailableError, tg.BackendUnsupportedError)):
                source.causal_subgraph([0])
            with pytest.raises((tg.BackendUnavailableError, tg.BackendUnsupportedError)):
                source.context_subgraph([2], engine="distributed")
            context = source.context_subgraph([2], engine="cpu")
            assert {n.node_id for n in context.nodes} == {0, 1, 2}
            causal = source.causal_subgraph([0], engine="cpu")
            assert causal.subgraph.has_timestamps
        replay = causal.subgraph.causal_subgraph([0], engine="cpu")
        assert [e.timestamp_ms for e in replay.edges] == [10, 12, 25]


def test_nine_advanced_native_csr_algorithms() -> None:
    # Diamond graph {0-1, 1-2, 2-3, 0-2, 1-3}
    g = tg.import_edges(
        [
            (0, 1, 1.0),
            (1, 2, 2.0),
            (2, 3, 1.5),
            (0, 2, 2.5),
            (1, 3, 3.0),
        ],
        directed=False,
        num_nodes=4,
    )

    bf = g.bellman_ford(0)
    assert not bf.has_negative_cycle
    assert abs(bf.distances[3] - 4.0) < 1e-5

    paths = g.k_shortest_paths(0, 3, k=3)
    assert len(paths) == 3
    assert abs(paths[0][0] - 4.0) < 1e-5
    assert paths[0][1][0] == 0 and paths[0][1][-1] == 3

    cyc = g.find_cycle()
    assert cyc is not None and len(cyc) >= 3

    mf = g.max_flow(0, 3)
    assert abs(mf.max_flow - 3.5) < 1e-4
    assert mf.source_partition[0] is True and mf.source_partition[3] is False

    kt = g.k_truss()
    assert kt.max_truss == 3 and len(kt.edges) == 5

    col = g.greedy_coloring()
    assert col.num_colors == 3 and len(col.colors) == 4

    lp = g.link_prediction([(0, 3)], metric="common_neighbors")
    assert lp == [2.0]

    mwm = g.max_weight_matching(max_cardinality=True)
    assert len(mwm.pairs) == 2 and abs(mwm.total_weight - 5.5) < 1e-4

    st = g.steiner_tree([0, 2, 3])
    assert len(st) == 2


def test_ergm_fit_and_simulate_statistical_network_inference() -> None:
    # Two homophilous triangles {0,1,2} (type 0) and {3,4,5} (type 1) connected by bridge (2,3)
    g = tg.import_typed_edges(
        [
            (0, 1, 1.0, 1, 1),
            (1, 2, 1.0, 1, 2),
            (0, 2, 1.0, 1, 3),
            (2, 3, 1.0, 1, 4),
            (3, 4, 1.0, 1, 5),
            (4, 5, 1.0, 1, 6),
            (3, 5, 1.0, 1, 7),
        ],
        directed=False,
        num_nodes=6,
        node_types=[0, 0, 0, 1, 1, 1],
    )

    with pytest.raises(tg.InvalidArgumentError):
        g.ergm_fit(["edges"], method=cast("Any", "auto"), engine="gpu")
    with pytest.raises(tg.InvalidArgumentError):
        g.ergm_fit(["edges"], method="mple", neg_sample_ratio=-1)

    mple = g.ergm_fit(
        ["edges", "gwesp:0.5", "nodematch"],
        method="mple",
        l2_penalty=1e-3,
    )
    assert mple.method_used == "exact_mple"
    assert mple.is_approximate is True
    assert mple.converged is True
    assert mple.evaluated_dyads == 15
    assert len(mple.estimates) == 3
    assert abs(mple.estimates[0].observed_stat - 7.0) < 1e-9
    assert abs(mple.estimates[2].observed_stat - 6.0) < 1e-9  # 6 of 7 edges are intra-type

    mcmle = g.ergm_fit(
        ["edges", "gwesp:0.5", "nodematch"],
        method="mcmc_mle",
        mcmc_phases=4,
        mcmc_burn_in=800,
        mcmc_samples=800,
        mcmc_interval=16,
        mcmc_chains=4,
        l2_penalty=1e-2,
        seed=42,
    )
    assert mcmle.method_used == "mcmc_mle"
    assert len(mcmle.estimates) == 3
    assert mcmle.estimates[0].mcmc_t_ratio is not None
    assert mcmle.estimates[0].mcmc_lag1_autocorr is not None
    assert mcmle.estimates[0].mcmc_ess is not None
    assert "ERGM Fit (mcmc_mle)" in mcmle.summary_text()

    # One-line R-style `g.ergm_gof(fit)` and `g.ergm_simulate(fit)` directly from ErgmFitOutput
    gof = g.ergm_gof(mcmle, nsim=32, burn_in=600, interval=32, mcmc_chains=4, seed=123)
    assert gof.nsim == 32
    assert gof.num_nodes == 6
    assert len(gof.bins) >= 8
    assert "ERGM Goodness-of-Fit" in gof.summary_text()

    sim_from_fit = g.ergm_simulate(mcmle, burn_in=600, seed=77)
    assert sim_from_fit.num_nodes == 6

    sim_g = g.ergm_simulate(
        ["edges", "gwesp:0.5", "nodematch"],
        theta=[-1.0, 0.4, 0.8],
        burn_in=600,
        seed=99,
    )
    assert sim_g.num_nodes == 6
    assert not sim_g.is_directed

    with pytest.raises(tg.BackendUnsupportedError):
        g.ergm_fit(["edges"], method="mple", engine="gpu")
    with pytest.raises(tg.BackendUnsupportedError):
        g.ergm_gof(mcmle, engine="gpu")





def test_csv_import_budget_and_read_only_probe(tmp_path: Path) -> None:
    path = tmp_path / "edges.csv"
    cache = tmp_path / "nothing-written"
    path.write_text("from,to,weight,tick\na,b,1,-42\nb,a,2,0\na,a,3,7\n", encoding="utf-8")
    report = tg.preflight_import(
        str(path), timestamp_col="tick", cache_dir=str(cache), target_op="mst", algorithm="kruskal"
    )
    assert report["import_verdict"] == "fits"
    assert report["recommendation"] == "full"
    assert report["source_stats"]["entries"] == 5
    assert report["source_stats"]["self_loops"] == 1
    assert report["execution_verdict"] == "fits"
    assert report["target_op"] == {"operator": "mst", "algorithm": "kruskal"}
    assert report["resident_cpu_kernel"] == "mst_kruskal_cpu_rayon"
    partial = tg.preflight_import(str(path), max_probe_rows=1)
    assert partial["recommendation"] is None
    assert partial["source_stats"]["stop"] == "rows"
    assert partial["execution_verdict"] is None
    with pytest.raises(tg.BudgetExceededError) as host:
        tg.import_csv(str(path), mode="full", host_limit_bytes=1)
    assert host.value.worker
    assert host.value.resource == "host" and host.value.resource_id is None
    assert host.value.requested_bytes > 0
    assert host.value.available_bytes == 0
    with pytest.raises(tg.BudgetExceededError) as disk:
        tg.import_csv(str(path), mode="lazy", cache_dir=str(cache), scratch_limit_bytes=0)
    assert disk.value.resource == "scratch" and disk.value.resource_id == 0
    assert disk.value.requested_bytes > 0 and disk.value.available_bytes == 0
    with pytest.raises(tg.InvalidArgumentError):
        tg.import_csv(str(path), mode=cast("Any", "scan"))
    assert not cache.exists()
    assert not hasattr(tg, "scan_csv")
    for mode in ("auto", "full", "lazy"):
        g = tg.import_csv(
            str(path), timestamp_col="tick", mode=cast("Any", mode), cache_dir=str(cache)
        )
        assert g.is_disk_scanned == (mode == "lazy")
        assert (g.logical_num_edges, g.num_edges, g.num_self_loops) == (3, 5, 1)


def test_preflight_targets_are_logical_and_do_not_select_a_loader(tmp_path: Path) -> None:
    path = tmp_path / "chain.csv"
    path.write_text("src,dst,weight\na,b,1\nb,c,1\n", encoding="utf-8")
    plain = tg.preflight_import(str(path))
    assert plain["target_op"] is None and plain["resident_cpu_kernel"] is None
    for op in ("bfs_batches", "pagerank_batches", "wcc_batches"):
        report = tg.preflight_import(str(path), target_op=cast("Any", op))
        assert report["target_op"] == {"operator": op}
        assert report["execution_verdict"] == "fits"
        assert report["recommendation"] == plain["recommendation"]
        assert report["resident_cpu_kernel"]
        limited = tg.preflight_import(str(path), target_op=cast("Any", op), max_probe_rows=1)
        assert limited["execution_verdict"] == "uncertain"
        assert limited["execution_peak_bytes"]["upper_bytes"] is None
    for target, algorithm in (
        ("mst_kruskal_cpu", None), ("mst", "auto"), ("bfs_batches", "boruvka"),
        (None, "kruskal"), ("unknown", None),
    ):
        with pytest.raises(tg.InvalidArgumentError):
            tg.preflight_import(
                str(path), target_op=cast("Any", target), algorithm=cast("Any", algorithm)
            )


def test_mst_algorithm_is_independent_of_import_mode(tmp_path: Path) -> None:
    path = tmp_path / "mst.csv"
    path.write_text("src,dst,weight\n0,1,4\n1,0,1\n0,2,2\n1,2,2\n", encoding="utf-8")
    for mode in ("auto", "full", "lazy"):
        g = tg.import_csv(
            str(path), directed=True, mode=cast("Any", mode), cache_dir=str(tmp_path / "cache")
        )
        with tg.use_engine("cpu"):
            plan = g.explain_mst()
            assert plan["engine_source"] == "scope"
            assert plan["contract_version"] == 2
            report = tg.preflight_import(str(path), directed=True, target_op="mst")
            assert report["target_op"]["algorithm"] == plan["algorithm"]
            assert report["execution_verdict"] == "fits"
            assert plan["algorithm"] == "boruvka"
            assert plan["requested_algorithm"] is None
            assert plan["conversion"] is None
            assert plan["access"] == ("chunks" if mode == "lazy" else "resident")
            assert g.mst() == [(0, 1, 1.0), (0, 2, 2.0)]
            kruskal = g.explain_mst(algorithm="kruskal", engine="auto")
            assert kruskal["engine_source"] == "call"
            assert kruskal["kernel"] == "mst_kruskal_cpu_rayon"
            assert kruskal["requested_algorithm"] == "kruskal"
            if mode == "lazy":
                assert kruskal["conversion"]["required_bytes"] > 0
                assert kruskal["conversion"]["rejection"] is None
            else:
                assert kruskal["conversion"] is None
            methods: tuple[Literal["kruskal"], Literal["boruvka"]] = ("kruskal", "boruvka")
            for method in methods:
                forest, run = g.mst_with_report(algorithm=method)
                assert forest == [(0, 1, 1.0), (0, 2, 2.0)]
                assert run["actual_algorithm"] == run["plan"]["requested_algorithm"] == method
                assert run["actual_kernel"] == run["plan"]["kernel"]
                assert run["work"] == {
                    "kernel_calls": 1,
                    "cpu_kernel_calls": 1,
                    "full_coo_exports": 0,
                    "full_transposes": 0,
                    "full_csc_builds": 0,
                    "full_materializations": int(method == "kruskal" and mode == "lazy"),
                    "backend_cache_writes": 0,
                    "gpu_upload_bytes": 0,
                }
            assert g.mst(algorithm="kruskal") == g.mst(algorithm="boruvka")
            with pytest.raises(tg.InvalidArgumentError):
                g.mst(algorithm=cast("Any", "auto"))
            with pytest.raises(tg.BackendUnsupportedError):
                g.mst(algorithm="boruvka", engine="gpu")


def test_catalog_modes_and_probe(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text("src,dst,weight,tick\na,b,1,-42\nb,a,2,0\na,a,3,7\n", encoding="utf-8")
    graph = tg.import_csv(str(path), timestamp_col="tick")
    for kind in ("graphar", "ipc"):
        prefix = str(tmp_path / kind)
        if kind == "graphar":
            graph.export_graphar(prefix, chunk_nodes=1)
            load = tg.import_graphar
        else:
            graph.export_ipc(prefix)
            load = tg.import_ipc
        report = tg.preflight_import(prefix, format=cast("Any", kind), probe="complete")
        assert report["source_stats"]["entries"] == 5
        assert report["source_stats"]["directed"] is False
        assert report["source_stats"]["temporal"]
        assert report["recommendation"] == "full"
        peak = report["peak_host_bytes"]["upper_bytes"]
        assert report["budget"]["memory_watermark_pct"] == 80
        capacity = (peak * 5 + 3) // 4
        assert load(prefix, host_limit_bytes=peak).is_disk_scanned
        assert not load(prefix, host_limit_bytes=capacity).is_disk_scanned
        assert load(prefix, host_limit_bytes=capacity - 1).is_disk_scanned
        with pytest.raises(tg.TideGraphRuntimeError):
            load(prefix, mode="full", host_limit_bytes=capacity - 1)
        with pytest.raises(tg.TideGraphRuntimeError):
            load(prefix, mode="lazy", host_limit_bytes=0)
        with pytest.raises(tg.InvalidArgumentError):
            load(prefix, mode=cast("Any", "scan"))
        assert load(prefix, mode="lazy").logical_num_edges == 3
    assert tg.preflight_import(prefix, format="ipc", probe="metadata")["recommendation"] is None
    with pytest.raises(ValueError):
        tg.preflight_import(prefix, format="ipc", timestamp_col="tick")
    for removed in ("scan_graphar", "scan_ipc", "import_ipc_mmap"):
        assert not hasattr(tg, removed)


def test_pg_preflight_is_offline_and_redacted(tmp_path: Path) -> None:
    secret = "password=must_not_leak invalid_key=offline"
    query = "SELECT 42 AS private_src, 9"
    cache = tmp_path / "cache"
    report = tg.preflight_pg(secret, query, cache_dir=str(cache), target_op="pagerank_batches")
    assert report["execution_verdict"] == "uncertain"
    assert report["target_op"] == {"operator": "pagerank_batches"}
    assert report["recommendation"] is None
    assert report["import_verdict"] == "uncertain"
    assert report["budget"]["memory_watermark_pct"] == 80
    assert "pg_estimate" not in report
    assert "must_not_leak" not in str(report)
    assert "private_src" not in str(report)
    assert not cache.exists()
    assert not hasattr(tg, "scan_pg")
    with pytest.raises(tg.InvalidArgumentError):
        tg.preflight_pg(secret, query, explain_timeout_ms=0)
    with pytest.raises(tg.InvalidArgumentError):
        tg.import_pg(secret, query, mode=cast("Any", "scan"))


def test_cancelled_imports_never_create_a_cache(tmp_path: Path) -> None:
    path = tmp_path / "edges.csv"
    cache = tmp_path / "cache"
    path.write_text("u,v\na,b\n", encoding="utf-8")
    for mode in ("auto", "full", "lazy"):
        token = tg.CancellationToken()
        token.cancel()
        with pytest.raises(InterruptedError, match="cancelled"):
            tg.import_csv(str(path), mode=mode, cache_dir=str(cache), cancellation=token)
        with pytest.raises(InterruptedError, match="cancelled"):
            tg.import_pg("", "SELECT 1, 2", mode=mode, cache_dir=str(cache), cancellation=token)
    assert not cache.exists()


def test_csv_column_roles_and_missing_fields(tmp_path: Path) -> None:
    path = tmp_path / "edges.csv"
    cache = tmp_path / "cache"
    for text, weight, error in [
        ("u,v,w,w\n1,2,3,4\n", "w", "ambiguous"),
        ("u,v,w\n1,2,3\n", "u", "distinct"),
        ("u,v,w\n1,2\n", "w", "missing weight_col"),
    ]:
        path.write_text(text, encoding="utf8")
        with pytest.raises(tg.InvalidArgumentError, match=error):
            tg.preflight_import(str(path), probe="complete", weight_col=weight)
        for mode in ("auto", "full", "lazy"):
            with pytest.raises(tg.InvalidArgumentError, match=error):
                tg.import_csv(str(path), weight_col=weight, mode=mode, cache_dir=str(cache))
    path.write_text("v,u\n1\n", encoding="utf8")
    for mode in ("auto", "full", "lazy"):
        with pytest.raises(tg.InvalidArgumentError, match="source vertex"):
            tg.import_csv(str(path), src_col="u", dst_col="v", mode=mode, cache_dir=str(cache))
    nodes = tmp_path / "nodes.csv"
    nodes.write_text("name,id\nAlice,\n", encoding="utf8")
    path.write_text("v,u\n1,2\n", encoding="utf8")
    with pytest.raises(tg.InvalidArgumentError, match="empty node_col"):
        tg.import_csv(
            str(path), nodes_csv=str(nodes), node_col="id", mode="lazy", cache_dir=str(cache)
        )
    path.write_text('u,v,w\n"two\nlines",2,3\n', encoding="utf8")
    with pytest.raises(tg.InvalidArgumentError, match="line breaks in node labels"):
        tg.import_csv(str(path), mode="lazy", cache_dir=str(cache))
    assert not cache.exists()
    path.write_text("u,v,w\n1,2,\n", encoding="utf8")
    for mode in ("auto", "full", "lazy"):
        graph = tg.import_csv(str(path), weight_col="w", mode=mode, cache_dir=str(cache))
        assert graph.edge_weight(0, 1) == 1


def test_stream_rule_rows(tmp_path: Path) -> None:
    spec = '{"ir_version":1,"weight_expr":{"op":"const","val":1},"top_k":1,"tile_nodes":2}'
    work = tmp_path / "commits"
    with pytest.raises(tg.InvalidArgumentError, match="out_dir"):
        tg.build_edges(spec, num_nodes=3, engine="cpu", work_dir=work)
    assert not work.exists()
    for output in ("a", "b"):
        graph = tg.build_edges(
            spec, num_nodes=3, engine="cpu", out_dir=tmp_path / output, work_dir=work
        )
        assert graph.is_disk_scanned
        assert (graph.num_nodes, graph.num_edges) == (3, 3)
        for src, dst in enumerate((1, 0, 0)):
            assert graph.has_edge(src, dst)
            assert graph.edge_weight(src, dst) == 1.0


def test_versioned_rule_pipeline() -> None:
    graph = tg.build_edges(
        '{"ir_version":1,"weight_expr":{"op":"const","val":1},"top_k":1,"tile_nodes":2}',
        num_nodes=3,
        engine="cpu",
    )
    mapped = graph.map_edges(
        '{"ir_version":1,"weight_expr":{"op":"binary","func":"mul",'
        '"lhs":{"op":"edge_weight"},"rhs":{"op":"const","val":2}}}',
        engine="cpu",
    )
    result = mapped.propagate(
        [1.0, 2.0, 3.0],
        message={
            "op": "binary",
            "func": "mul",
            "lhs": {"op": "current_state", "side": "u"},
            "rhs": {"op": "edge_weight"},
        },
        max_iters=1,
        engine="cpu",
    )
    assert result.states == [10.0, 2.0, 0.0]
    with pytest.raises(tg.InvalidArgumentError, match="ir_version"):
        tg.build_edges('{"weight_expr":{"op":"const","val":1}}', num_nodes=3, engine="cpu")


def test_registration_owns_exactly_one_projection_generation() -> None:
    class Projector:
        supported_ops = ("degree_centrality",)

        def __init__(self, value: float) -> None:
            self.value = value
            self.projections = 0

        def prepare_graph(self, data: dict[str, Any]) -> list[float]:
            self.projections += 1
            return [self.value] * int(data["num_nodes"])

        def degree_centrality(self, graph: list[float], _weighted: bool) -> list[float]:
            return graph

    name = "test_generation"
    graph = tg.import_edges([(0, 1, 1.0)], directed=True, num_nodes=2)
    old, new = Projector(0.25), Projector(0.75)
    first = tg.register_backend(name, old)
    owner = first
    try:
        assert graph.degree_centrality(engine=name) == [0.25, 0.25]
        assert graph.degree_centrality(engine=name) == [0.25, 0.25]
        assert old.projections == 1
        with pytest.raises(tg.InvalidArgumentError, match="conflict"):
            tg.register_backend(name.upper(), new)
        owner = tg.register_backend(name, new, replace=first)
        assert owner.generation > first.generation
        assert next(b for b in tg.list_backends() if b.name == name).generation == owner.generation
        assert not tg.unregister_backend(first)
        with pytest.raises(tg.InvalidArgumentError, match="conflict"):
            tg.register_backend(name, old, replace=first)
        assert graph.degree_centrality(engine=name) == [0.75, 0.75]
        assert new.projections == 1
    finally:
        assert tg.unregister_backend(owner)
    assert not tg.unregister_backend(owner)
    assert all(b.name != name for b in tg.list_backends())
    with pytest.raises(tg.InvalidArgumentError, match="reserved"):
        tg.register_backend("GPU", old)


def test_parquet_feature_modes_and_missing_values(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = str(tmp_path / "sparse.parquet")
    names = ["n0", "n1", "n2", "n3", "n4"]
    tags = [["a", "b", "a", None], None, ["a", "b"], [], ["a|b", "a"]]
    table = pa.table({"tags": tags, "ignored": list(range(5)), "id": names})
    pq.write_table(table, path, row_group_size=2, compression="NONE")
    full = tg.load_features_parquet(path, "id", "tags", mode="full")
    lazy = tg.load_features_parquet(
        path, "id", "tags", mode="lazy", tile_nodes=2, cache_dir=str(tmp_path / "cache")
    )
    assert not full.is_disk_scanned and lazy.is_disk_scanned
    assert full.node_names() == lazy.node_names() == names
    assert full.num_features == lazy.num_features == 3
    for features in (full, lazy):
        built = features.build_jaccard(top_k=2, threshold_tau=0.8, tile_nodes=2, engine="cpu")
        assert built.has_edge(0, 2) and not built.has_edge(0, 4)
    with pytest.raises(tg.TideGraphRuntimeError, match="cannot reserve"):
        tg.load_features_parquet(path, "id", "tags", mode="full", host_limit_bytes=0)
    with pytest.raises(tg.InvalidArgumentError):
        tg.load_features_parquet(path, "ignored", "tags", mode="lazy")
    pq.write_table(pa.table({"id": ["n0", None], "tags": tags[:2]}), path, compression="NONE")
    with pytest.raises(tg.InvalidArgumentError, match="missing node ID"):
        tg.load_features_parquet(path, mode="lazy", cache_dir=str(tmp_path / "cache"))
