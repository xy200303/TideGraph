"""End-to-end smoke tests for prebuilt `tidegraph` Python wheels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path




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
        # WGPU scores edges. Projecting extra attributes requires its own registered kernel.
        full_rule = causal_multimodal_edge.to_spec_dict(top_k=3, threshold_tau=0.1)
        with pytest.raises(tg.BackendUnsupportedError, match="computed edge attribute"):
            tg.build_edges(
                full_rule, nodes=nodes, vectors=vecs, sparse_features=feats, engine="wgpu"
            )
        automatic = tg.build_edges(
            full_rule, nodes=nodes, vectors=vecs, sparse_features=feats, engine="auto"
        )
        automatic_attrs = automatic.edge_properties()
        assert automatic_attrs is not None
        assert automatic_attrs.column_names == ep.column_names
        assert automatic_attrs.num_rows == ep.num_rows
        mapped = automatic.map_edges(boost_recent, nodes=nodes, engine="cpu")
        assert mapped.csr_arrays() == g_mapped.csr_arrays()
        g_gpu = tg.build_edges(
            {**full_rule, "edge_attrs": []},
            nodes=nodes,
            vectors=vecs,
            sparse_features=feats,
            engine="wgpu",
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
