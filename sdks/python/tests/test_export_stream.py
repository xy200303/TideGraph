from pathlib import Path

import pytest

import tidegraph as tg


def test_rechunk_and_project_without_implicit_csr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = str(tmp_path / "source")
    graph = tg.import_temporal_edges(
        [(0, 1, 3.0, 700), (0, 1, 3.0, 701), (2, 2, 1.0, 800)],
        directed=False,
        num_nodes=5,
    )
    graph.export_ipc(source)
    monkeypatch.setenv("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
    disk = tg.import_ipc(source, mode="lazy", chunk_nodes=2)
    snapshot = str(tmp_path / "graphar")
    disk.export_graphar(snapshot, chunk_nodes=1)
    lazy = tg.import_graphar(snapshot, mode="lazy")
    assert lazy.is_disk_scanned
    prefix = str(tmp_path / "copy")
    lazy.export_ipc(prefix)
    output = tmp_path / "out.csv"
    lazy.export_csv(str(output), max_edges=3)
    expected = "source,destination,weight\n0,1,3\n0,1,3\n1,0,3\n"
    assert output.read_text() == expected
    with pytest.raises(tg.InvalidArgumentError, match="already exists"):
        lazy.export_csv(str(output), max_edges=1)
    assert output.read_text() == expected
    with pytest.raises(tg.InvalidArgumentError, match="already exists"):
        lazy.export_ipc(prefix)
    loaded = tg.import_ipc(prefix, mode="full", chunk_nodes=3)
    assert loaded.has_timestamps
    assert not loaded.is_directed
    assert (
        loaded.num_nodes,
        loaded.num_edges,
        loaded.logical_num_edges,
        loaded.num_self_loops,
    ) == (5, 5, 3, 1)
    for node in range(5):
        assert loaded.neighbors(node) == graph.neighbors(node)


@pytest.mark.parametrize("storage", ["full", "ipc", "graphar"])
def test_parallel_edge_identity_and_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: str,
) -> None:
    graph = tg.import_typed_edges(
        [(0, 1, 2.0, 4, 41), (0, 1, 3.0, 5, 42), (0, 0, 1.0, 6, 41)],
        directed=False, num_nodes=5,
    )
    source = str(tmp_path / "base")
    graph.export_ipc(source)
    graph.export_graphar(str(tmp_path / "ar"), chunk_nodes=2)
    monkeypatch.setenv("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
    if storage == "ipc":
        graph = tg.import_ipc(source, mode="lazy", chunk_nodes=2)
    elif storage == "graphar":
        graph = tg.import_graphar(str(tmp_path / "ar"), mode="lazy")
    with pytest.raises(tg.InvalidArgumentError):
        graph.remove_edges_by_id([(0, 1, 41), (1, 0, 41)])
    assert graph.logical_num_edges == 3
    graph.remove_edges_by_id([(1, 0, 41), (0, 0, 41)])
    assert graph.logical_num_edges == 1 and graph.num_self_loops == 0
    assert graph.edge_weight(0, 1) == graph.edge_weight(1, 0) == 3.0
    graph.add_temporal_edges([(1, 4, 9.0, 123)])
    graph.set_node_types([(4, 7)])
    if storage == "full":
        graph.compact()
    else:
        output = str(tmp_path / "out")
        cancelled = tg.CancellationToken()
        cancelled.cancel()
        with pytest.raises(InterruptedError):
            graph.compact_disk(output, cancellation=cancelled)
        assert graph.pending_delta_edges > 0
        graph.compact_disk(output)
        assert graph.is_disk_scanned
        assert tg.import_ipc(source, mode="lazy").logical_num_edges == 3
        assert tg.import_ipc(output, mode="lazy").logical_num_edges == 2
    assert graph.pending_delta_edges == 0
    assert graph.node_type(4) == 7
    assert graph.edge_timestamp_ms(4, 1) == 123
    graph.remove_edges_by_id([(0, 1, 42)])
    assert graph.edge_weight(1, 0) is None


@pytest.mark.parametrize("directed", [False, True])
def test_versions_against_edge_list(
    tmp_path: Path, directed: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check every generation against a plain list of logical occurrences."""
    from random import Random

    rng = Random(761)
    n = 17
    edges = [(0, v, float(k), 2, k) for k, v in enumerate(range(n), 1)]
    edges.extend([(0, 1, 20.0, 3, 20), (1, 0, 21.0, 3, 21), (0, 0, 22.0, 3, 22)])
    base = tg.import_typed_edges(edges, directed=directed, num_nodes=n)
    prefix = str(tmp_path / "source")
    directory = str(tmp_path / "graph")
    base.export_ipc(prefix)
    base.export_graphar(directory, chunk_nodes=4)
    monkeypatch.setenv("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
    graphs = [base, tg.import_ipc(prefix, mode="lazy", chunk_nodes=5),
              tg.import_graphar(directory, mode="lazy")]

    for step in range(24):
        if step % 3 == 0:
            src, dst, _, _, seq = edges.pop(rng.randrange(len(edges)))
            for graph in graphs:
                graph.remove_edges_by_id([(src, dst, seq)])
        else:
            src, dst = rng.randrange(n), rng.randrange(n)
            pairs = {(src, dst)}
            if not directed:
                pairs.add((dst, src))
            edges = [edge for edge in edges if edge[:2] not in pairs]
            if step % 3 == 1:
                edge = (src, dst, float(-step), 4, 100 + step)
                edges.append(edge)
                for graph in graphs:
                    graph.add_typed_edges([edge])
            else:
                for graph in graphs:
                    graph.remove_edges([(src, dst)])
        rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for u, v, w, _, _ in edges:
            rows[u].append((v, w))
            if not directed and u != v:
                rows[v].append((u, w))
        degrees = [len(row) for row in rows]
        for i, graph in enumerate(graphs):
            if step in (7, 15, 23):
                if graph.is_disk_scanned:
                    graph.compact_disk(str(tmp_path / f"generation-{i}-{step}"))
                else:
                    graph.compact()
            assert graph.num_edges == sum(degrees)
            assert graph.logical_num_edges == len(edges)
            assert graph.num_self_loops == sum(u == v for u, v, *_ in edges)
            for u, row in enumerate(rows):
                ids, weights = graph.neighbors(u)
                assert sorted(zip(ids, weights, strict=True)) == sorted(row)
            assert graph.max_degree == max(degrees)
            assert graph.degrees() == degrees
