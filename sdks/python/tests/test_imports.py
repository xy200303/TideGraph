"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, cast

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path




def test_parallel_edges_and_multiple_loops() -> None:
    edges = [(0, 1, 1.0), (0, 1, 2.0), (1, 1, 1.0), (1, 1, 2.0)]
    for directed, entries in [(True, 4), (False, 6)]:
        g = tg.import_edges(edges, directed=directed, num_nodes=3)
        assert (g.num_edges, g.logical_num_edges, g.num_self_loops) == (entries, 4, 2)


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
