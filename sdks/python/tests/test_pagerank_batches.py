from pathlib import Path

import pytest

import tidegraph as tg


def test_rank_state_pages_and_callback_lifetime(tmp_path: Path) -> None:
    n = 8193
    edges = [(0, 2048, 1.0), (2048, 8192, 2.0), (8192, 2048, 3.0), (0, 0, 1.0)]
    graph = tg.import_edges(edges, directed=True, num_nodes=n)
    prefix = tmp_path / "rank"
    graph.export_ipc(str(prefix))
    disk = tg.import_ipc(str(prefix), mode="lazy", chunk_nodes=128)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    baseline = graph.pagerank(max_iters=4, tol_l1=0.0, engine="cpu")
    plan = disk.explain_pagerank_batches(engine="cpu")
    window = plan["window_bytes"]
    batches: list[list[float]] = []

    def receive(first: int, values: list[float]) -> None:
        assert first == len(batches) * 1024
        batches.append(values)

    for layout, space in [("resident", n * 12), ("paged_scores", n * 8 + 13000), ("paged", 38000)]:
        cap = ((window + space) * 5 + 3) // 4
        plan = disk.explain_pagerank_batches(host_limit_bytes=cap, scratch_dir=scratch)
        assert plan["storage"] == layout
        assert plan["peak_host_bytes"] <= cap * 8 // 10
        batches.clear()

        report = disk.pagerank_batches(
            receive,
            max_iters=4,
            tol_l1=0.0,
            host_limit_bytes=cap,
            scratch_dir=scratch,
            engine="cpu",
        )
        assert report["plan"]["storage"] == layout
        assert report["output_batches"] == 9 and len(batches[-1]) == 1
        actual = [s for batch in batches for s in batch]
        for value, expected in zip(actual, baseline, strict=True):
            assert abs(value - expected) < 1e-7
        assert report["work"]["iterations"] == 4
        assert not report["work"]["converged"]
        assert (report["io"]["writes"] > 0) == (layout != "resident")
        assert (report["work"]["accumulator_io"]["writes"] > 0) == (layout == "paged")
        assert not list(scratch.iterdir())

    token = tg.CancellationToken()

    def cancel(first: int, values: list[float]) -> None:
        assert first == 0
        token.cancel()

    with pytest.raises(InterruptedError):
        disk.pagerank_batches(
            cancel, cancellation=token, host_limit_bytes=50000, scratch_dir=scratch
        )
    assert not list(scratch.iterdir())

    def fail(first: int, values: list[float]) -> None:
        raise LookupError("stop rank")

    with pytest.raises(LookupError, match="stop rank"):
        disk.pagerank_batches(fail, host_limit_bytes=50000, scratch_dir=scratch)
    assert not list(scratch.iterdir())
    with pytest.raises(tg.TideGraphError):
        disk.pagerank_batches(fail, host_limit_bytes=50000, scratch_limit_bytes=0)
    with pytest.raises(tg.TideGraphError):
        graph.pagerank_batches(fail, host_limit_bytes=50000)
    with pytest.raises(tg.InvalidArgumentError):
        disk.pagerank_batches(fail, max_iters=0)


def test_weighted_split_row_without_scratch(tmp_path: Path) -> None:
    edges = [(0, 1, 1.0)] * 1023 + [(0, 2, 1023.0)]
    graph = tg.import_edges(edges, directed=True, num_nodes=4)
    prefix = str(tmp_path / "weighted")
    graph.export_ipc(prefix)
    disk = tg.import_ipc(prefix, mode="lazy", chunk_nodes=4)
    scores: list[float] = []
    report = disk.pagerank_batches(
        lambda _, values: scores.extend(values), alpha=0.5, max_iters=1, engine="cpu",
        host_limit_bytes=800, scratch_limit_bytes=0,
    )
    plan, work = report["plan"], report["work"]
    assert plan["contract_version"] == 3
    assert plan["edge_page_entries"] == 32 and plan["scratch_bytes"] == 0
    assert work["edge_pages_read"] == 32 and work["weights_read_ahead"] == 992
    assert work["edges_scanned"] == 1024 and work["chunks_read"] == 1
    assert scores == [0.21875, 0.28125, 0.28125, 0.21875]


def test_weighted_dangling_node_and_round_barrier() -> None:
    graph = tg.import_edges([(0, 1, 1.0), (0, 1, 2.0), (0, 2, 1.0)], directed=True, num_nodes=4)
    scores: list[float] = []
    r = graph.pagerank_batches(
        lambda _, values: scores.extend(values), alpha=0.5, tol_l1=0, max_iters=1
    )
    assert scores == [0.21875, 0.3125, 0.25, 0.21875]
    assert r["work"]["dangling_mass"] == 0.75
    assert r["work"]["residual_l1"] == 0.125
    assert r["work"]["score_sum"] == 1.0
    assert not r["work"]["converged"]


def test_ppr_duplicate_seeds_and_large_weights(tmp_path: Path) -> None:
    weight = float.fromhex("0x1.fffffep+127")
    graph = tg.import_edges(
        [(0, 1, weight), (0, 2, weight), (1, 0, 1.0), (3, 2, 0.0)], directed=True, num_nodes=4
    )
    prefix = str(tmp_path / "seeded")
    graph.export_ipc(prefix)
    disk = tg.import_ipc(prefix, mode="lazy", chunk_nodes=1)
    for source in (graph, disk):
        rank = source.ppr([0, 3, 1, 0], alpha=0.5, max_iters=1, tol_l1=0, engine="cpu")
        assert rank == [0.4375, 0.28125, 0.125, 0.15625]
        with pytest.raises(tg.InvalidArgumentError):
            source.ppr([4], engine="cpu")
        with pytest.raises(tg.InvalidArgumentError):
            source.ppr([0], max_iters=0, engine="cpu")


@pytest.mark.parametrize("lazy", [False, True])
def test_score_views_survive_graph_and_python_owner(tmp_path: Path, lazy: bool) -> None:
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    graph = tg.import_edges([(0, 1, 1.0), (1, 2, 1.0)], directed=True, num_nodes=4)
    if lazy:
        prefix = str(tmp_path / "scores")
        graph.export_ipc(prefix)
        graph = tg.import_ipc(prefix, mode="lazy", chunk_nodes=2)
    ranks = graph.pagerank(engine="cpu")
    personalized = graph.ppr([1], engine="cpu")
    rank_view = graph.pagerank_view(engine="cpu")
    ppr_view = graph.ppr_view([1], engine="cpu")
    del graph
    scores = np.asarray(rank_view)
    column = pa.array(ppr_view)
    assert scores.ctypes.data == rank_view.data_ptr
    assert not scores.flags.writeable
    assert column.buffers()[1].address == ppr_view.data_ptr
    del rank_view, ppr_view
    assert scores.tolist() == ranks
    assert column.to_pylist() == personalized
