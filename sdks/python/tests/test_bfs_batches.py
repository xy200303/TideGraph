from pathlib import Path

import pytest

import tidegraph as tg


def test_decoded_block_reuse_and_limits(tmp_path: Path) -> None:
    edges = [(0, 256, 1.0), (256, 1, 1.0), (1, 257, 1.0), (257, 2, 1.0)]
    mem = tg.import_edges(edges, directed=True, num_nodes=519)
    prefix = str(tmp_path / "graph")
    mem.export_ipc(prefix)
    disk = tg.import_ipc(prefix, mode="lazy", chunk_nodes=256)
    result: list[int] = []

    def accept(start: int, batch: list[int]) -> None:
        assert start == len(result)
        result.extend(batch)

    for limit, reads in [(0, 5), (65536, 2), (None, 4)]:
        result.clear()
        report = disk.bfs_batches(0, accept, chunk_cache_limit_bytes=limit, engine="cpu")
        assert result == mem.bfs(0)
        assert report["plan"]["contract_version"] == 3
        assert report["plan"]["edge_page_entries"] is None
        assert report["work"]["edges_scanned"] == 4
        assert report["work"]["pages_read"] == reads
        assert report["work"]["chunks_read"] == reads
        assert report["work"]["chunk_cache_hits"] == 5 - reads
        assert report["work"]["chunk_cache_peak_bytes"] <= report["plan"]["chunk_cache_limit_bytes"]
        assert report["plan"]["chunk_cache_on_backtrack"] == (limit is None)
        assert report["plan"]["storage"] == "resident"
    assert mem.explain_bfs_batches(0)["chunk_cache_limit_bytes"] == 0


def test_hub_with_a_smaller_edge_window(tmp_path: Path) -> None:
    n = 16_391
    graph = tg.import_edges([(0, v, 1.0) for v in range(1, n)], directed=True, num_nodes=n)
    prefix = str(tmp_path / "hub")
    graph.export_ipc(prefix)
    disk = tg.import_ipc(prefix, mode="lazy", chunk_nodes=n)
    out: list[int] = []
    stats = disk.bfs_batches(
        0, lambda _, values: out.extend(values), host_limit_bytes=120_000, engine="cpu"
    )
    assert out == [0] + [1] * (n - 1)
    assert stats["plan"]["storage"] == "resident"
    assert stats["plan"]["edge_page_entries"] == 1024
    assert stats["plan"]["peak_host_bytes"] <= 96_000
    assert stats["work"]["edges_scanned"] == n - 1
    assert stats["work"]["chunks_read"] == 1
    assert stats["work"]["pages_read"] == 17


def test_paged_delivery_and_preserved_callback_exception(tmp_path: Path) -> None:
    graph = tg.import_edges([(0, 2048, 1.0), (2048, 8192, 1.0)], directed=True, num_nodes=8193)
    prefix = str(tmp_path / "graph")
    graph.export_ipc(prefix)
    disk = tg.import_ipc(prefix, mode="lazy", chunk_nodes=128)
    scratch = tmp_path / "pages"
    scratch.mkdir()
    cap = 20000
    plan = disk.explain_bfs_batches(0, host_limit_bytes=cap, scratch_dir=scratch)
    assert plan["storage"] == "paged" and plan["max_frames"] == 1
    assert plan["peak_host_bytes"] <= cap * 8 // 10
    batches: list[list[int]] = []

    def collect(first: int, values: list[int]) -> None:
        assert first == len(batches) * 1024
        batches.append(values)

    stats = disk.bfs_batches(0, collect, host_limit_bytes=cap, scratch_dir=scratch)
    assert stats["io"]["writes"] > 0
    assert stats["output_batches"] == 9
    assert [x for batch in batches for x in batch] == graph.bfs(0)
    assert not list(scratch.iterdir())

    def stop(first: int, values: list[int]) -> None:
        raise LookupError("user cancelled")

    with pytest.raises(LookupError, match="user cancelled"):
        disk.bfs_batches(0, stop, host_limit_bytes=cap, scratch_dir=scratch)
    with pytest.raises(tg.TideGraphError):
        graph.bfs_batches(0, stop, host_limit_bytes=cap, scratch_dir=scratch)
    with pytest.raises(tg.TideGraphError):
        disk.bfs_batches(0, stop, host_limit_bytes=cap, scratch_limit_bytes=0, scratch_dir=scratch)
    assert not list(scratch.iterdir())

    token = tg.CancellationToken()
    seen: list[int] = []

    def cancel(first: int, values: list[int]) -> None:
        seen.append(first)
        token.cancel()
        assert values[0] == 0

    for _ in range(2):
        with pytest.raises(InterruptedError, match="cancelled"):
            disk.bfs_batches(
                0, cancel, host_limit_bytes=cap, scratch_dir=scratch, cancellation=token
            )
        assert seen == [0]
        assert not list(scratch.iterdir())
