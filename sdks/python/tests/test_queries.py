"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path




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
