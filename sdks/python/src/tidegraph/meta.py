"""Embedded pure-Rust `redb` MVCC vertex ID dictionary, snapshot watermarks, and delta log."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from tidegraph._engine import native

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tidegraph._native import NativeMetaStore
    from tidegraph.graph import Graph


@dataclass(frozen=True, slots=True)
class SnapshotWatermark:
    """Persisted upstream sequence watermark (`last_seq_id`) for a named graph snapshot."""

    graph_name: str
    last_seq_id: int
    snapshot_path: str | None
    updated_at_ms: int


class MetaStore:
    """ACID, MVCC read-lock-free embedded local metadata store backed by pure-Rust `redb`."""

    def __init__(self, db_path: str) -> None:
        self._store: NativeMetaStore = native.NativeMetaStore(db_path)

    @classmethod
    def open(cls, db_path: str) -> MetaStore:
        """Open or create a `redb` metadata store file at `db_path`."""
        return cls(db_path)

    @property
    def native_handle(self) -> NativeMetaStore:
        return self._store

    @property
    def num_nodes(self) -> int:
        """Total number of unique external vertex keys currently interned."""
        return int(self._store.num_nodes)

    def intern_nodes(self, keys: Sequence[str]) -> list[int]:
        """Intern external string/UUID vertex keys into dense `0..N-1` integer IDs."""
        return [int(i) for i in self._store.intern_nodes([str(k) for k in keys])]

    def lookup_id(self, key: str) -> int | None:
        """Resolve an external vertex key to its dense `0..N-1` integer ID."""
        res = self._store.lookup_id(key)
        return None if res is None else int(res)

    def lookup_key(self, node_id: int) -> str | None:
        """Resolve a dense `0..N-1` vertex ID back to its external string/UUID key."""
        return self._store.lookup_key(int(node_id))

    def set_watermark(
        self,
        graph_name: str,
        last_seq_id: int,
        snapshot_path: str | None = None,
    ) -> None:
        """Persist the latest upstream sequence ID (`last_seq_id`) for `graph_name`."""
        self._store.set_watermark(graph_name, int(last_seq_id), snapshot_path)

    def get_watermark(self, graph_name: str) -> SnapshotWatermark | None:
        """Read the persisted `SnapshotWatermark` for `graph_name`, or `None` if absent."""
        raw = self._store.get_watermark(graph_name)
        if raw is None:
            return None
        gname, seq_id, snap_path, updated_ms = raw
        return SnapshotWatermark(
            graph_name=str(gname),
            last_seq_id=int(seq_id),
            snapshot_path=snap_path,
            updated_at_ms=int(updated_ms),
        )

    def append_delta(
        self,
        graph_name: str,
        seq_id: int,
        added: Sequence[tuple[int, int, float]] = (),
        removed: Sequence[tuple[int, int]] = (),
    ) -> None:
        """Durably append an incremental delta batch (`added` / `removed` edges) at `seq_id`."""
        add_list = [(int(u), int(v), float(w)) for (u, v, w) in added]
        rem_list = [(int(u), int(v)) for (u, v) in removed]
        self._store.append_delta(graph_name, int(seq_id), add_list, rem_list)

    def apply_delta(self, graph: Graph, graph_name: str) -> int | None:
        """Replay all uncompacted delta batches for `graph_name` into `graph`'s `DeltaOverlay`."""
        return graph.apply_meta_delta(self, graph_name)

    def clear_delta(self, graph_name: str, max_seq_id: int) -> int:
        """Prune persisted delta batches for `graph_name` with `seq_id <= max_seq_id`."""
        return int(self._store.clear_delta(graph_name, int(max_seq_id)))
