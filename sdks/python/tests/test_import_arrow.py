"""Arrow graph admission and local/remote storage parity."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def test_arrow_plan_and_lazy(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    data = pa.table(
        {
            "src": pa.chunked_array([["x", "y"], ["z"]]),
            "dst": pa.chunked_array([["z", "x"], ["z"]]),
            "w": [0.5, 2.0, 4.0],
        }
    )
    cache = tmp_path / "pages"
    report = tg.preflight_arrow(
        data,
        weight_col="w",
        directed=False,
        target_op="wcc_batches",
        cache_dir=str(cache),
    )
    assert report["source_stats"]["entries"] == 5
    assert report["source_stats"]["self_loops"] == 1
    assert report["recommendation"] == "full"
    assert report["execution_verdict"] == "fits"
    with pytest.raises(tg.TideGraphRuntimeError):
        tg.import_arrow(
            data, mode="lazy", weight_col="w", scratch_limit_bytes=0, cache_dir=str(cache)
        )
    with pytest.raises(tg.InvalidArgumentError):
        tg.import_arrow(data, mode="lazy", cache_dir=str(cache))
    with pytest.raises(tg.TideGraphRuntimeError):
        tg.import_arrow(data, mode="auto", host_limit_bytes=0)
    assert not cache.exists()
    lazy = tg.import_arrow(
        data,
        directed=False,
        weight_col="w",
        mode="lazy",
        chunk_nodes=1,
        cache_dir=str(cache),
    )
    full = tg.import_arrow(data, directed=False, weight_col="w", mode="full")
    assert lazy.is_disk_scanned and not full.is_disk_scanned
    assert lazy.logical_num_edges == full.logical_num_edges == 3
    assert lazy.num_self_loops == full.num_self_loops == 1
    assert list(lazy.bfs(0, engine="cpu")) == list(full.bfs(0, engine="cpu")) == [0, 1, 1]
    token = tg.CancellationToken()
    token.cancel()
    with pytest.raises(InterruptedError):
        tg.import_arrow(data, cancellation=token)


def test_empty_and_typed_arrow() -> None:
    pa = pytest.importorskip("pyarrow")
    empty = pa.table({"src": pa.array([], pa.uint32()), "dst": pa.array([], pa.uint32())})
    assert tg.import_arrow(empty, num_nodes=5).num_nodes == 5
    with pytest.raises(tg.InvalidArgumentError):
        tg.import_arrow(empty, weight_col="missing")
    typed = pa.table({"src": [0], "dst": [1], "kind": [65536]})
    with pytest.raises(tg.InvalidArgumentError, match="u16"):
        tg.import_arrow(typed, edge_type_col="kind")


def test_one_shot_reader_consumes_pages_in_order(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    data = pa.record_batch({"src": ["a", "b"], "dst": ["b", "b"], "w": [1.0, 2.0]})
    other = pa.record_batch({"src": ["c", "a"], "dst": ["a", "b"], "w": [3.0, 4.0]})
    cache = tmp_path / "cache"

    def pages() -> Iterator[Any]:
        yield data
        assert list(cache.rglob("_tmp_buckets"))
        assert not list(cache.rglob("data"))
        yield other

    reader = pa.RecordBatchReader.from_batches
    opts: dict[str, Any] = dict(weight_col="w", directed=False, chunk_nodes=1)
    report = tg.preflight_arrow(reader(data.schema, [data, other]), **opts)
    assert report["source_stats"]["entries"] == 7
    lazy = tg.import_arrow(reader(data.schema, pages()), mode="lazy", cache_dir=str(cache), **opts)
    assert lazy.is_disk_scanned
    for mode in ("auto", "full"):
        full = tg.import_arrow(reader(data.schema, [data, other]), mode=mode, **opts)
        assert not full.is_disk_scanned
        assert full.logical_num_edges == lazy.logical_num_edges == 4
        assert full.num_self_loops == lazy.num_self_loops == 1
        assert list(full.bfs(0, engine="cpu")) == list(lazy.bfs(0, engine="cpu")) == [0, 1, 1]
    empty = tg.import_arrow(reader(data.schema, []), num_nodes=3, **opts)
    assert empty.num_nodes == 3 and empty.num_edges == 0
    with pytest.raises(tg.InvalidArgumentError):
        tg.import_arrow(reader(data.schema, [data]), mode="lazy")
    assert tg.import_arrow(reader(data.schema, [data])).num_nodes == 2


def test_reader_failure_aborts_before_publication(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    batch = pa.record_batch({"src": [0], "dst": [1]})
    token = tg.CancellationToken()
    cache = tmp_path / "stream"

    def failing() -> Iterator[Any]:
        yield batch
        raise ValueError("producer stopped")

    def cancelled() -> Iterator[Any]:
        yield batch
        token.cancel()
        yield batch
        raise AssertionError("reader pulled after cancellation")

    for source, error in ((failing, tg.InvalidArgumentError), (cancelled, InterruptedError)):
        with pytest.raises(error):
            tg.import_arrow(
                pa.RecordBatchReader.from_batches(batch.schema, source()),
                mode="lazy",
                cache_dir=str(cache),
                cancellation=token,
            )
        assert cache.is_dir() and not list(cache.iterdir())
