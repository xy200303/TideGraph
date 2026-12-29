"""Graph data is prepared by TG. Only the optional external model uses PyTorch."""

from pathlib import Path

import pytest

import tidegraph as tg


def test_static_edge_index(tmp_path: Path) -> None:
    g = tg.import_edges([(2, 1, 1.0), (1, 1, 2.0)], directed=False, num_nodes=4)
    view = g.edge_index_view()
    assert view.shape == [2, g.num_edges]
    assert view.nbytes == 16 * g.num_edges
    with pytest.raises(ValueError, match="one feature row"):
        g.to_pyg_data([[1.0]])
    g.export_ipc(str(tmp_path / "edges"))
    lazy = tg.import_ipc(str(tmp_path / "edges"), mode="lazy", chunk_nodes=2)
    with pytest.raises(tg.InvalidArgumentError):
        lazy.edge_index_view()


def test_pyg_static_training_step() -> None:
    torch = pytest.importorskip("torch")
    nn = pytest.importorskip("torch_geometric.nn")
    g = tg.import_temporal_edges(
        [(2, 1, 3.0, 30), (0, 1, 1.0, 10), (1, 3, 2.0, 20)], directed=True, num_nodes=5
    )
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], requires_grad=True)
    data = g.to_pyg_data(x)
    assert data.num_nodes == 5 and data.x is x
    assert data.edge_weight.data_ptr() == g.csr_views()[2].data_ptr
    times = g.timestamps_view()
    assert times is not None and data.edge_time.data_ptr() == times.data_ptr
    g.remove_edges([(0, 1)])
    g.compact()
    del g, times
    assert data.edge_index.tolist() == [[0, 1, 2], [1, 3, 1]]
    assert data.edge_weight.tolist() == [1.0, 2.0, 3.0]
    assert data.edge_time.tolist() == [10, 20, 30]
    model = nn.GCNConv(1, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.zero_grad()
    output = model(data.x, data.edge_index, data.edge_weight)
    assert list(output.shape) == [5, 2]
    output.sum().backward()
    optimizer.step()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))


def test_disk_sampling_and_cancel(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    g = tg.import_temporal_edges(
        [(2, 1, 3.0, 30), (0, 1, 1.0, 10), (1, 3, 2.0, 10)], directed=True, num_nodes=5
    )
    g.export_ipc(str(tmp_path / "graph"))
    lazy = tg.import_ipc(str(tmp_path / "graph"), mode="lazy", chunk_nodes=2)
    token = tg.CancellationToken()
    sampler = lazy.neighbor_sampler([None], cutoff_ms=20, cancellation=token)
    b = sampler.sample([1, 4, 1])
    assert b.matches_graph(lazy) and not b.matches_graph(g)
    assert np.asarray(b.node_ids).tolist() == [0, 1, 4]
    assert np.asarray(b.seed_positions).tolist() == [1, 2, 1]
    assert np.asarray(b.edge_index).tolist() == [[0], [1]]
    assert np.asarray(b.timestamps_ms).tolist() == [10]
    assert b.chunk_reads == 6
    # Three node IDs, three seed positions, two hop pointers, one edge and timestamp.
    assert b.payload_bytes == (3 + 3 + 2 + 2 + 1) * 8 + 4
    tiny = lazy.neighbor_sampler([None], max_bytes=b.peak_bytes - 1, cutoff_ms=20)
    with pytest.raises(tg.TideGraphRuntimeError):
        tiny.sample([1, 4, 1])
    batches = list(tiny.batches([1, 4, 1], batch_size=3))
    assert len(batches) > 1
    assert [
        i for part in batches
        for i in np.asarray(part.node_ids)[np.asarray(part.seed_positions)].tolist()
    ] == [1, 4, 1]
    token.cancel()
    with pytest.raises(InterruptedError):
        sampler.sample([1])


def test_pyg_batch_handoff() -> None:
    torch = pytest.importorskip("torch")
    nn = pytest.importorskip("torch_geometric.nn")
    g = tg.import_temporal_edges(
        [(2, 1, 3.0, 30), (0, 1, 1.0, 10), (1, 3, 2.0, 10)], directed=True, num_nodes=5
    )
    b = g.neighbor_sampler([None], cutoff_ms=20).sample([1, 4, 1])
    with pytest.raises(ValueError, match="one feature row"):
        b.to_pyg_data([[0.0]])
    x = torch.tensor([[1.0], [2.0], [5.0]], requires_grad=True)
    data = b.to_pyg_data(x)
    assert data.edge_index.data_ptr() == b.edge_index.data_ptr
    assert data.n_id.data_ptr() == b.node_ids.data_ptr
    del g, b
    assert data.n_id[data.seed_positions].tolist() == [1, 4, 1]
    assert data.hop_indptr.tolist() == [0, 1]
    assert data.edge_time.tolist() == [10]
    model = nn.GCNConv(1, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    output = model(data.x, data.edge_index, data.edge_weight)
    output[data.seed_positions].sum().backward()
    optimizer.step()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_hub_uses_bounded_pull_windows(tmp_path: Path) -> None:
    edges = [(i, 0, 1.0, 10) for i in range(1, 4097)]
    g = tg.import_temporal_edges(edges, directed=True, num_nodes=4097)
    g.export_ipc(str(tmp_path / "hub"))
    disk = tg.import_ipc(str(tmp_path / "hub"), mode="lazy", chunk_nodes=256)
    reference = g.neighbor_sampler([8], cutoff_ms=20).sample([0])
    sampler = disk.neighbor_sampler([8], cutoff_ms=20, max_bytes=8192)
    pending = sampler.batches([0, 0, 0, 0], batch_size=1)
    for _ in range(2):
        batch = next(pending)
        assert len(batch.weights) == 8
        assert batch.node_ids.to_bytes() == reference.node_ids.to_bytes()
        assert batch.edge_index.to_bytes() == reference.edge_index.to_bytes()
        assert batch.peak_bytes <= 8192 < 16 * disk.num_edges
        assert batch.chunk_reads == 34
    del pending
    assert sampler.sample([0]).node_ids.to_bytes() == reference.node_ids.to_bytes()


def test_prefetch_order_close_and_cancel(tmp_path: Path) -> None:
    from contextlib import closing

    graph = tg.import_temporal_edges(
        [(2, 1, 3.0, 30), (0, 1, 1.0, 10), (1, 3, 2.0, 10)], directed=True, num_nodes=5
    )
    graph.export_ipc(str(tmp_path / "prefetch"))
    disk = tg.import_ipc(str(tmp_path / "prefetch"), mode="lazy", chunk_nodes=2)
    token = tg.CancellationToken()
    sampler = disk.neighbor_sampler([None], cutoff_ms=20, cancellation=token)
    seeds = [1, 4, 1, 3, 0, 4, 1, 2, 4]
    sync = list(sampler.batches(seeds, 2))
    queued = list(sampler.batches(seeds, 2, prefetch_batches=2, max_inflight_bytes=8192))
    for left, right in zip(sync, queued, strict=True):
        assert left.node_ids.to_bytes() == right.node_ids.to_bytes()
        assert left.seed_positions.to_bytes() == right.seed_positions.to_bytes()
        assert left.edge_index.to_bytes() == right.edge_index.to_bytes()
        assert left.chunk_reads == right.chunk_reads > 0
    with closing(sampler.batches(seeds, 2, prefetch_batches=1, max_inflight_bytes=8192)) as reader:
        first = next(reader)
    assert first.matches_graph(disk)
    assert first.edge_index.to_bytes() == sampler.sample([1, 4]).edge_index.to_bytes()
    with pytest.raises(StopIteration):
        next(reader)
    with pytest.raises(ValueError, match="max_inflight_bytes"):
        next(sampler.batches(seeds, 1, prefetch_batches=2))
    with pytest.raises(ValueError, match="prefetch_batches"):
        next(sampler.batches(seeds, 1, max_inflight_bytes=1000))
    with pytest.raises(tg.TideGraphRuntimeError):
        next(sampler.batches(seeds, 1, prefetch_batches=1, max_inflight_bytes=8))
    active = sampler.batches(seeds, 1, prefetch_batches=2, max_inflight_bytes=8192)
    assert next(active).matches_graph(disk)
    token.cancel()
    with pytest.raises(InterruptedError):
        next(active)


def test_worker_usage_follows_the_last_column_view() -> None:
    graph = tg.import_temporal_edges([(0, 1, 2.0, 10), (1, 2, 3.0, 20)], directed=True)
    before = graph.host_memory_usage()
    batch = graph.edge_index_view()
    alias = batch
    del batch
    current = graph.host_memory_usage()
    assert current["reserved_bytes"] == before["reserved_bytes"] + 32
    assert current["resident_bytes"] == before["resident_bytes"] + 32
    assert current["peak_bytes"] >= current["reserved_bytes"]
    del alias
    assert graph.host_memory_usage()["reserved_bytes"] == before["reserved_bytes"]


def test_excluding_links_before_sampling_and_prefetch(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    edges = [
        (0, 1, 1.0, 3), (0, 1, 2.0, 6), (1, 0, 3.0, 8), (2, 1, 4.0, 7),
        (3, 2, 5.0, 9), (4, 2, 6.0, 10), (4, 1, 7.0, 11),
    ]
    g = tg.import_temporal_edges(edges, directed=True, num_nodes=5)
    g.export_ipc(str(tmp_path / "links"))
    lazy = tg.import_ipc(str(tmp_path / "links"), mode="lazy", chunk_nodes=2)
    for graph in (g, lazy):
        base = graph.neighbor_sampler([None, None], cutoff_ms=10)
        validation = base.excluding_edges([(0, 1)])
        train = validation.excluding_edges(((3, 2),))
        assert np.asarray(base.sample([0]).weights).tolist() == [3.0, 1.0, 2.0, 4.0]
        assert len(train.sample([0]).weights) == 0
        directed = base.excluding_edges([(0, 1)], exclude_reverse=False)
        # Keep 1 -> 0. On the second hop 2 -> 1 is legal, both 0 -> 1 entries are hidden.
        retained = directed.sample([0])
        assert np.asarray(retained.weights).tolist() == [3.0, 4.0]
        assert np.asarray(retained.hop_indptr).tolist() == [0, 1, 2]
        assert np.asarray(retained.edge_index).tolist() == [[1, 2], [0, 1]]
        assert np.asarray(validation.sample([1]).weights).tolist() == [4.0, 5.0, 6.0]
        with pytest.raises(tg.InvalidArgumentError):
            train.excluding_edges([(0, 5)])
        batches = list(train.batches([1, 1], 1, prefetch_batches=1, max_inflight_bytes=1 << 24))
        assert len(batches) == 2
        for batch in batches:
            assert np.asarray(batch.node_ids).tolist() == [1, 2, 4]
            assert np.asarray(batch.weights).tolist() == [4.0, 6.0]
            assert np.asarray(batch.timestamps_ms).tolist() == [7, 10]
