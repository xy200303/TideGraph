"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path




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


def test_plugin_columns_without_a_length_hint() -> None:
    # PyO3 grows its Rust buffer while reading a sequence without __len__.
    class Three:
        def __getitem__(self, index: int) -> int:
            return (0, 1, 2)[index]

    class Columns:
        supported_ops = ("bfs", "wcc", "sssp", "pagerank", "hits")

        def bfs(self, *_args: object) -> Three:
            return Three()

        wcc = sssp = pagerank = bfs

        def hits(self, *_args: object) -> tuple[Three, Three]:
            return Three(), Three()

    name = "test_spare_slots"
    owner = tg.register_backend(name, Columns())
    try:
        graph = tg.import_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=True)
        expected = [0, 1, 2]
        assert graph.bfs(0, engine=name) == expected
        assert graph.wcc(engine=name) == expected
        assert graph.sssp(0, engine=name) == expected
        assert graph.pagerank(engine=name) == expected
        assert graph.hits(engine=name) == (expected, expected)
    finally:
        assert tg.unregister_backend(owner)


def test_plugin_communities_compact_sparse_labels_in_first_seen_order() -> None:
    class Communities:
        supported_ops = ("louvain", "lpa")

        def louvain(self, _graph: object, _resolution: float) -> tuple[list[int], float]:
            return [900, 7, 900, 42], 0.25

        def lpa(self, _graph: object, _max_iters: int) -> list[int]:
            return [8, 8, 3, 8]

    graph = tg.import_edges([(0, 1, 1.0), (2, 3, 1.0)], directed=False, num_nodes=4)
    name = "test_community_labels"
    owner = tg.register_backend(name, Communities())
    try:
        assert graph.louvain(engine=name) == ([0, 1, 0, 2], 0.25)
        assert graph.lpa(engine=name) == ([0, 0, 1, 0], 2)
    finally:
        assert tg.unregister_backend(owner)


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
