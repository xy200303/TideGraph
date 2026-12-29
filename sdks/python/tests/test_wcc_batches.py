from pathlib import Path
from unittest.mock import Mock

import pytest

import tidegraph as tg


def test_whole_column_does_not_duplicate_native_list() -> None:
    native = Mock()
    labels = [0, 0, 1]
    native.wcc.return_value = labels
    assert tg.Graph(native).wcc(engine="cpu") is labels
    native.wcc.assert_called_once_with("cpu")


def test_weak_labels_on_one_frame(tmp_path: Path) -> None:
    graph = tg.import_edges([(0, 2048, 1.0), (8192, 2048, 1.0)], directed=True, num_nodes=8193)
    prefix = str(tmp_path / "graph")
    graph.export_ipc(prefix)
    disk = tg.import_ipc(prefix, mode="lazy", chunk_nodes=128)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    cap = 23_000
    plan = disk.explain_wcc_batches(host_limit_bytes=cap, scratch_dir=scratch)
    assert plan["kernel"] == "wcc_ooc_paged"
    assert plan["contract_version"] == 2 and plan["edge_page_entries"] is None
    assert plan["storage"] == "paged" and plan["max_frames"] == 1
    assert plan["peak_host_bytes"] <= cap * 8 // 10
    batches: list[list[int]] = []

    def collect(first: int, values: list[int]) -> None:
        assert first == len(batches) * 1024
        batches.append(values)

    with pytest.raises(tg.TideGraphError):
        disk.wcc_batches(collect, host_limit_bytes=cap, scratch_limit_bytes=0)
    with pytest.raises(tg.TideGraphError):
        graph.wcc_batches(collect, host_limit_bytes=cap)
    assert not batches
    stats = disk.wcc_batches(collect, host_limit_bytes=cap, scratch_dir=scratch)
    assert stats["io"]["writes"] > 0 and stats["io"]["reads"] > 0
    assert stats["work"]["pages_read"] == stats["work"]["chunks_read"] == 65
    assert stats["work"]["components"] == 8191 and stats["output_batches"] == 9
    expected = [*range(2048), 0, *range(2048, 8191), 0]
    assert [x for batch in batches for x in batch] == expected == graph.wcc(engine="cpu")

    def stop(first: int, values: list[int]) -> None:
        raise LookupError("stop after one batch")

    with pytest.raises(LookupError, match="stop after one batch"):
        disk.wcc_batches(stop, host_limit_bytes=cap, scratch_dir=scratch)
    assert not list(scratch.iterdir())
