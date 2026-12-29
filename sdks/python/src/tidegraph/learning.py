"""Optional tensor adapters. Sampling and memory admission stay in Rust."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from tidegraph._native import NativeNeighborBatch, NativeNeighborSampler
    from tidegraph.graph import Graph


class NeighborBatch:
    """Compact subgraph with one supervision position per input seed.

    The local node order is sorted by global ID. Edge columns are grouped by
    hop, in the original graph direction, with parallel edges kept separate.
    payload_bytes counts graph and training columns handed to the consumer.
    It excludes network framing, temporary workspace and gradient traffic.
    """

    def __init__(self, batch: NativeNeighborBatch) -> None:
        self._batch = batch
        self.node_ids = batch.node_ids
        self.seed_positions = batch.seed_positions
        self.hop_indptr = batch.hop_indptr
        self.edge_index = batch.edge_index
        self.weights = batch.weights
        self.timestamps_ms = batch.timestamps_ms
        self.payload_bytes = batch.payload_bytes
        self.peak_bytes = batch.peak_bytes
        self.chunk_reads = batch.chunk_reads
        self.features = batch.features
        self.labels = batch.labels
        self.split = batch.split
        self.training_checkpoint = batch.training_checkpoint

    def matches_graph(self, graph: Graph) -> bool:
        """Check local snapshot identity. This check does not span processes."""
        return self._batch.matches_graph(graph._graph)  # pyright: ignore[reportPrivateUsage]

    def to_pyg_data(self, node_features: Any = None) -> Any:
        """Use feature rows already ordered by this batch's node_ids.

        Clone shared CPU tensors before writing. Use seed_positions to select
        supervision rows. Seeds may be repeated or isolated.
        """
        if self.features is not None and node_features is not None:
            raise ValueError("cannot replace pinned training features")
        if node_features is not None and len(node_features) != len(self.node_ids):
            raise ValueError("expected one feature row per sampled node")
        torch = importlib.import_module("torch")
        pyg_data = importlib.import_module("torch_geometric.data")
        data = pyg_data.Data(
            x=torch.from_dlpack(self.features) if self.features is not None else node_features,
            num_nodes=len(self.node_ids),
            n_id=torch.from_dlpack(self.node_ids),
            seed_positions=torch.from_dlpack(self.seed_positions),
            hop_indptr=torch.from_dlpack(self.hop_indptr),
            edge_index=torch.from_dlpack(self.edge_index),
            edge_weight=torch.from_dlpack(self.weights),
        )
        if self.labels is not None and self.split is not None:
            data.y = torch.from_dlpack(self.labels)
            data.split = torch.from_dlpack(self.split)
            data.training_checkpoint = self.training_checkpoint
        if self.timestamps_ms is not None:
            data.edge_time = torch.from_dlpack(self.timestamps_ms)
        return data


class NeighborSampler:
    """Read a pinned local graph on demand, with optional bounded prefetch."""

    def __init__(self, sampler: NativeNeighborSampler) -> None:
        self._sampler = sampler

    def excluding_edges(
        self, pairs: Sequence[tuple[int, int]], *, exclude_reverse: bool = True
    ) -> NeighborSampler:
        """Return a new sampler excluding global (source, destination) pairs on all hops.

        Exclusions accumulate and cover parallel edges. Set exclude_reverse=False
        when the reverse direction is a separate observation allowed by the task.
        """
        return NeighborSampler(self._sampler.excluding_edges(pairs, exclude_reverse))

    def sample(self, seeds: Sequence[int]) -> NeighborBatch:
        """Require all seed positions in one batch."""
        return NeighborBatch(self._sampler.sample(list(seeds), False))

    def batches(
        self,
        seeds: Sequence[int],
        batch_size: int,
        *,
        prefetch_batches: int = 0,
        max_inflight_bytes: int | None = None,
    ) -> Generator[NeighborBatch, None, None]:
        """Yield budgeted prefixes of at most batch_size supervision rows.

        By default sampling runs on the calling thread. For prefetch, supply
        both a positive depth and a byte limit for Rust seed IDs, queued
        columns and the active read. Delivered batches use the shared graph
        budget until their last view is released. Close a retained generator
        after an early break, for example with contextlib.closing.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if prefetch_batches < 0:
            raise ValueError("prefetch_batches must be nonnegative")
        if prefetch_batches:
            if max_inflight_bytes is None or max_inflight_bytes < 1:
                raise ValueError("prefetch requires positive max_inflight_bytes")
            window = (prefetch_batches + 1) * batch_size
            for offset in range(0, len(seeds), window):
                count = min(window, len(seeds) - offset)
                if count * 4 > max_inflight_bytes:
                    raise ValueError("prefetch seed window exceeds max_inflight_bytes")
                reader = self._sampler.prefetch(
                    list(seeds[offset : offset + count]),
                    batch_size,
                    prefetch_batches,
                    max_inflight_bytes,
                )
                try:
                    while (item := reader.next_batch()) is not None:
                        yield NeighborBatch(item)
                        del item
                finally:
                    reader.close()
            return
        if max_inflight_bytes is not None:
            raise ValueError("max_inflight_bytes requires prefetch_batches")
        start = 0
        while start < len(seeds):
            rows = list(seeds[start : start + batch_size])
            batch = self._sampler.sample(rows, True)
            start += len(batch.seed_positions)
            yield NeighborBatch(batch)
            del batch
