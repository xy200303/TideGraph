"""Immutable training data and model receipts. No training dependency on import."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from tidegraph.learning import NeighborBatch

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from types import TracebackType

    from tidegraph._engine import EngineName
    from tidegraph._native import CancellationToken, NativeTrainingSnapshot, NativeTrainingWriter
    from tidegraph.graph import Graph
    from tidegraph.learning import NeighborSampler


@dataclass(frozen=True, slots=True)
class TableVersion:
    """Latest input time includes inputs used to compute derived features."""

    revision: int
    through_ms: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingRevision:
    """The dataset and revision pair is write-once, even after retirement."""

    dataset: int
    revision: int
    topology: int
    id_mapping: int
    partitioning: int
    model_checkpoint: int
    features: TableVersion
    labels: TableVersion
    split: TableVersion
    partition_nodes: int
    width: int
    cutoff_ms: int | None = None
    embeddings: TableVersion | None = None

    def to_json(self) -> str:
        metadata = asdict(self)
        metadata["versions"] = {k: metadata.pop(k) for k in ("features", "labels", "split")}
        vectors = metadata.pop("embeddings")
        metadata["kind"] = "Tables" if vectors is None else {"FrozenEmbeddings": vectors}
        return json.dumps(metadata)


class TrainingWriter:
    """Write complete ranges in order. Exiting without finish discards the stage."""

    def __init__(self, writer: NativeTrainingWriter) -> None:
        self._writer = writer

    def __enter__(self) -> TrainingWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._writer.close()

    def write_partition(self, revision: TrainingRevision, batch: Any) -> None:
        """One Arrow RecordBatch with node_id:u32 and values:fixed_size_list<f32>.

        Supervised tables also require label:i64 and split:u8. Rows may be
        shuffled within the global ID range. Keep input immutable during this call.
        """
        self._writer.write_partition(revision.to_json(), batch)

    def finish(self) -> str:
        """Atomically publish all ranges. Save this JSON with the model."""
        return self._writer.finish()


class TrainingSnapshot:
    """One restored graph and revision. Each returned batch owns its columns."""

    def __init__(self, snapshot: NativeTrainingSnapshot) -> None:
        self._snapshot = snapshot

    def training_prefix(self, sampler: NeighborSampler, seeds: Sequence[int]) -> NeighborBatch:
        """Advance by len(batch.seed_positions) if the byte cap shortened the batch."""
        return NeighborBatch(
            self._snapshot.training_prefix(
                sampler._sampler, list(seeds)  # pyright: ignore[reportPrivateUsage]
            )
        )

    def build_cosine_knn(
        self,
        out_dir: str | Path,
        *,
        top_k: int = 32,
        threshold_tau: float = 0.45,
        tile_nodes: int = 250_000,
        neighbors: Literal["directed", "union", "mutual"] = "directed",
        work_dir: str | Path | None = None,
        engine: EngineName | None = None,
        cancellation: CancellationToken | None = None,
    ) -> Graph:
        """Stream frozen embeddings to a new GraphAr directory."""
        from tidegraph.graph import Graph

        return Graph(
            self._snapshot.build_cosine_knn(
                out_dir, top_k, threshold_tau, tile_nodes, work_dir, engine, cancellation, neighbors
            )
        )


def retire_training(
    root: str | Path, checkpoint: str, *, cancellation: CancellationToken | None = None
) -> None:
    """Remove an unpinned revision permanently. A live reader raises LookupError."""
    from tidegraph._native import NativeTrainingSnapshot

    NativeTrainingSnapshot.retire(root, checkpoint, cancellation)
