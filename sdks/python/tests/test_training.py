"""Exercise the optional training bridge against actual Arrow and DLPack owners."""

from __future__ import annotations

import gc
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from pathlib import Path


def revision() -> tg.TrainingRevision:
    return tg.TrainingRevision(
        dataset=5,
        revision=1,
        topology=2,
        id_mapping=3,
        partitioning=4,
        model_checkpoint=35,
        features=tg.TableVersion(12, 10),
        labels=tg.TableVersion(13, 9),
        split=tg.TableVersion(14, 10),
        partition_nodes=2,
        width=2,
        cutoff_ms=10,
    )


def inputs(pa: Any, *, frozen: bool = False) -> Any:
    columns = {
        "node_id": pa.array([1, 0, 3, 2, 4], type=pa.uint32()),
        "values": pa.array(
            [[1, 0], [2, 0], [0, 4], [0, 3], [-1, 0]], type=pa.list_(pa.float32(), 2)
        ),
    }
    if not frozen:
        columns["label"] = pa.array([11, 10, 13, 12, 14], type=pa.int64())
        columns["split"] = pa.array([0, 1, 1, 2, 2], type=pa.uint8())
    return pa.record_batch(columns)


def source() -> tg.Graph:
    return tg.import_temporal_edges(
        [(0, 1, 1.0, 10), (2, 1, 3.0, 9), (3, 1, 2.0, 11)], directed=True, num_nodes=5
    )


def test_pinned_tensors_and_restored_batch(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    v = revision()
    table = inputs(pa)
    with source().training_writer(tmp_path, v) as writer:
        for start in range(0, 5, 2):
            writer.write_partition(v, table.slice(start, 2))
        receipt = writer.finish()
    graph = source()
    with pytest.raises(LookupError):
        graph.restore_training(tmp_path, receipt, model_checkpoint=36)
    snapshot = graph.restore_training(tmp_path, receipt, model_checkpoint=35)
    sampler = graph.neighbor_sampler([None], cutoff_ms=10)
    batch = snapshot.training_prefix(sampler, [1, 4])
    assert batch.training_checkpoint == receipt
    assert batch.features is not None and batch.labels is not None and batch.split is not None
    with pytest.raises(ValueError, match="pinned"):
        batch.to_pyg_data([[0]] * 4)
    data = batch.to_pyg_data()
    assert data.training_checkpoint == receipt
    assert data.x.data_ptr() == batch.features.data_ptr
    assert data.y.data_ptr() == batch.labels.data_ptr
    assert data.split.data_ptr() == batch.split.data_ptr
    assert data.n_id.tolist() == [0, 1, 2, 4]
    assert data.x.tolist() == [[2, 0], [1, 0], [0, 3], [-1, 0]]
    assert data.y.tolist() == [10, 11, 12, 14]
    assert data.split.dtype == torch.uint8
    held = data.split
    del batch, snapshot, data, sampler, graph
    gc.collect()
    with pytest.raises(LookupError):
        tg.retire_training(tmp_path, receipt)
    assert held.tolist() == [1, 0, 2, 2]
    del held
    gc.collect()
    tg.retire_training(tmp_path, receipt)
    with pytest.raises(LookupError):
        source().restore_training(tmp_path, receipt, model_checkpoint=35)


def test_partition_contract_and_frozen_graph(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    graph = source()
    v = replace(revision(), embeddings=tg.TableVersion(71, 10))
    table = inputs(pa, frozen=True)
    with graph.training_writer(tmp_path, v) as writer:
        with pytest.raises(tg.InvalidArgumentError):
            writer.write_partition(v, pa.Table.from_batches([table]))
        with pytest.raises(tg.InvalidArgumentError):
            writer.write_partition(replace(v, topology=3), table.slice(0, 2))
        with pytest.raises(tg.InvalidArgumentError):
            writer.write_partition(
                v,
                table.set_column(
                    1, "values", pa.array([[1, None]] * 5, type=pa.list_(pa.float32(), 2))
                ).slice(0, 2),
            )
        writer.write_partition(v, table.slice(0, 2))
        with pytest.raises(LookupError):
            writer.finish()
    with graph.training_writer(tmp_path, v) as writer:
        for start in range(0, 5, 2):
            writer.write_partition(v, table.slice(start, 2))
        receipt = writer.finish()
    snapshot = graph.restore_training(tmp_path, receipt, model_checkpoint=35)
    with pytest.raises(LookupError):
        snapshot.training_prefix(graph.neighbor_sampler([None], cutoff_ms=10), [0])
    result = snapshot.build_cosine_knn(
        tmp_path / "graph", top_k=1, threshold_tau=0.5, tile_nodes=3, engine="cpu"
    )
    assert result.is_disk_scanned
    assert (result.num_nodes, result.num_edges) == (5, 4)
    assert result.edge_weight(2, 3) == 1.0
    paired = snapshot.build_cosine_knn(
        tmp_path / "pairs", top_k=1, threshold_tau=0.5, tile_nodes=3,
        neighbors="mutual", engine="cpu",
    )
    assert not paired.is_directed and paired.logical_num_edges == 2
    assert json.loads((tmp_path / "pairs/tg_training.json").read_text()) == json.loads(receipt)
    assert json.loads((tmp_path / "graph/tg_training.json").read_text()) == json.loads(receipt)
    assert graph.num_edges == 3
