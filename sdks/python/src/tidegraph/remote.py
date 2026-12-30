"""Authenticated Arrow Flight access to graph spaces and statistical operations."""

from __future__ import annotations

import importlib
import json
import math
import operator
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from tidegraph.graph import SbmFitOutput, SbmPair

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from types import TracebackType

    from tidegraph._engine import EngineName


_STATISTICS_VERSION = 1


def _reader_batches(reader: Any, expected_rows: int) -> Iterator[Any]:
    """Keep the last nonempty page until EOF so close-on-error cannot commit a prefix."""
    remaining = expected_rows
    last = None
    for page in reader:
        if page.num_rows == 0:
            continue
        remaining -= page.num_rows
        if remaining < 0:
            raise ValueError("Arrow reader exceeds expected_rows")
        if remaining:
            yield page
        else:
            last = page
    if remaining:
        raise ValueError("Arrow reader ended before expected_rows")
    if last is not None:
        yield last


@dataclass(frozen=True, slots=True)
class EditSnapshot:
    """An opaque write revision. It is not a credential or a persistent content hash."""

    graph: str
    revision: str
    applied_seq: int
    num_nodes: int
    directed: bool


@dataclass(frozen=True, slots=True)
class SbmSnapshot:
    """Identity of the graph whose internal ID order defines the label positions."""

    graph: str
    num_nodes: int
    applied_seq: int
    snapshot_id: str


@dataclass(frozen=True, slots=True)
class SbmFitSummary:
    """Server totals after all pages and the final Flight status were checked."""

    group_sizes: list[int]
    possible_dyads: int
    observed_edges: int
    execution: dict[str, Any]


class RemoteClient:
    """One reusable Flight channel. Only remote calls require the arrow extra."""

    def __init__(self, location: str, *, token: str | None = None, timeout_sec: float = 60) -> None:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive and finite")
        try:
            self._pa = importlib.import_module("pyarrow")
            self._flight = importlib.import_module("pyarrow.flight")
        except ImportError as exc:
            raise ImportError("Install tidegraph[arrow] for Arrow Flight access") from exc
        self._timeout_sec = timeout_sec
        self._headers = [(b"authorization", b"Bearer " + token.encode())] if token else []
        self._client = self._flight.connect(location)

    def _options(self, *, exchange: bool = False) -> Any:
        headers = self._headers.copy()
        if exchange:
            headers.append((b"x-tidegraph-operation", b"sbm_fit"))
        return self._flight.FlightCallOptions(timeout=self._timeout_sec, headers=headers)

    def close(self) -> None:
        """Close the underlying Flight channel."""
        self._client.close()

    def __enter__(self) -> RemoteClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def import_arrow(
        self,
        graph: str,
        data: Any,
        *,
        mode: Literal["auto", "full", "lazy"] = "auto",
        directed: bool = True,
        src_col: str = "src",
        dst_col: str = "dst",
        weight_col: str | None = None,
        timestamp_col: str | None = None,
        edge_type_col: str | None = None,
        edge_seq_id_col: str | None = None,
        num_nodes: int | None = None,
        retain_extra_properties: bool = True,
        chunk_nodes: int = 250_000,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        expected_rows: int | None = None,
        seq_id: int = 0,
    ) -> dict[str, Any]:
        """Mount or replace a graph from a PyArrow Table, RecordBatch or RecordBatchReader.

        Readers require expected_rows. The client checks EOF before sending the
        last page. DoPut requires admin permission and infers weight and timestamp_ms.
        The server limits a decoded page to 512 MiB. When projecting properties,
        all retained pages together must fit that limit.
        """
        expected_rows, batches = self._input_pages(data, expected_rows)
        cmd = json.dumps(
            dict(
                name=graph,
                mode=mode,
                directed=directed,
                src_col=src_col,
                dst_col=dst_col,
                expected_rows=expected_rows,
                weight_col=weight_col,
                timestamp_col=timestamp_col,
                edge_type_col=edge_type_col,
                edge_seq_id_col=edge_seq_id_col,
                num_nodes_hint=num_nodes,
                seq_id=seq_id,
                retain_extra_properties=retain_extra_properties,
                chunk_nodes=chunk_nodes,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
            )
        ).encode()
        info = self._put(graph, cmd, data.schema, batches)
        if info["applied_seq"] != seq_id or info["directed"] != directed:
            raise RuntimeError("unexpected graph import receipt")
        return info

    def edit_snapshot(self, graph: str) -> EditSnapshot:
        """Pin the identity used to resolve numeric IDs for a subsequent removal."""
        body = json.dumps(dict(version=1, space_id=graph)).encode()
        action = self._flight.Action("edit_snapshot", body)
        results = iter(self._client.do_action(action, self._options()))
        reply = next(results, None)
        if reply is None or next(results, None) is not None:
            raise RuntimeError("expected one edit_snapshot receipt")
        info: dict[str, Any] = json.loads(bytes(reply.body))
        revision = info.get("revision")
        nodes, seq, directed = info.get("num_nodes"), info.get("applied_seq"), info.get("directed")
        if (
            info.get("space_id") != graph
            or not isinstance(revision, str)
            or len(revision) != 64
            or any(c not in "0123456789abcdef" for c in revision)
            or type(nodes) is not int
            or nodes < 0
            or type(seq) is not int
            or type(directed) is not bool
        ):
            raise RuntimeError("invalid edit_snapshot receipt")
        return EditSnapshot(graph, revision, seq, nodes, directed)

    def remove_edges_by_id(
        self,
        parent: EditSnapshot,
        data: Any,
        *,
        seq_id: int,
        expected_rows: int | None = None,
        host_limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Remove one occurrence per (src, dst, edge_seq_id) against this exact parent.

        A stale revision requires a new snapshot and re-resolving the IDs.
        Do not automatically replay an upload after a transport error.
        """
        rows, batches = self._input_pages(data, expected_rows)
        if not rows or isinstance(seq_id, bool) or operator.index(seq_id) <= parent.applied_seq:
            raise ValueError("expected a nonempty removal and a newer sequence")
        cmd = json.dumps(
            dict(
                op="remove_edges_by_id",
                version=1,
                space_id=parent.graph,
                parent_revision=parent.revision,
                seq_id=operator.index(seq_id),
                expected_rows=rows,
                host_limit_bytes=host_limit_bytes,
            )
        ).encode()
        info = self._put(parent.graph, cmd, data.schema, batches)
        if info.get("applied_seq") != seq_id or info.get("directed") != parent.directed:
            raise RuntimeError("unexpected edge removal receipt")
        return info

    def _input_pages(self, data: Any, expected_rows: int | None) -> tuple[int, Iterator[Any]]:
        pa = self._pa
        if isinstance(expected_rows, bool):
            raise ValueError("expected_rows must be a count")
        if expected_rows is not None:
            expected_rows = operator.index(expected_rows)
        if isinstance(data, pa.RecordBatchReader):
            if expected_rows is None or expected_rows < 0:
                raise ValueError("RecordBatchReader requires nonnegative expected_rows")
            batches = _reader_batches(data, expected_rows)
        elif isinstance(data, (pa.RecordBatch, pa.Table)):
            if expected_rows is not None and expected_rows != data.num_rows:
                raise ValueError("expected_rows does not match the Arrow input")
            expected_rows = int(data.num_rows)
            batches = (
                iter((data,))
                if isinstance(data, pa.RecordBatch)
                else iter(data.to_batches(max_chunksize=65_536))
            )
        else:
            raise TypeError("expected a PyArrow table, record batch or record batch reader")
        return expected_rows, batches

    def _put(self, graph: str, cmd: bytes, schema: Any, batches: Iterator[Any]) -> dict[str, Any]:
        descriptor = self._flight.FlightDescriptor.for_command(cmd)
        writer, metadata = self._client.do_put(descriptor, schema, self._options())
        try:
            sent = False
            for batch in batches:
                writer.write_batch(batch)
                sent = True
            if not sent:
                writer.write_batch(self._pa.RecordBatch.from_pylist([], schema=schema))
            writer.done_writing()
            result = metadata.read()
            if result is not None and metadata.read() is not None:
                raise RuntimeError("unexpected extra DoPut receipt")
        except BaseException:
            with suppress(Exception):
                writer.close()
            raise
        writer.close()
        if result is None:
            raise RuntimeError("missing DoPut response")
        decoded = json.loads(bytes(result))
        if not isinstance(decoded, dict):
            raise RuntimeError("expected DoPut space metadata")
        info = cast("dict[str, Any]", decoded)
        if (
            info.get("space_id") != graph
            or type(info.get("directed")) is not bool
            or type(info.get("applied_seq")) is not int
        ):
            raise RuntimeError("invalid DoPut graph receipt")
        return info

    def sbm_snapshot(self, graph: str, *, min_required_seq: int = 0) -> SbmSnapshot:
        """Obtain an immutable content identifier before aligning labels."""
        cmd = json.dumps(
            dict(
                op="sbm_snapshot",
                version=_STATISTICS_VERSION,
                graph=graph,
                min_required_seq=min_required_seq,
            )
        ).encode()
        reader = self._client.do_get(self._flight.Ticket(cmd), self._options())
        pa = self._pa
        schema = pa.schema(
            [("num_nodes", pa.uint64()), ("applied_seq", pa.int64()), ("snapshot_id", pa.string())]
        )
        result = None
        for chunk in reader:
            batch = chunk.data
            if (
                batch is None
                or result is not None
                or batch.num_rows != 1
                or not _matches(batch, schema)
            ):
                reader.cancel()
                raise ValueError("Invalid SBM snapshot response")
            n, seq, digest = (column[0].as_py() for column in batch.columns)
            if (
                not 0 <= n < 2**32
                or seq < min_required_seq
                or len(digest) != 64
                or len(bytes.fromhex(digest)) != 32
            ):
                raise ValueError("Invalid SBM snapshot fields")
            result = SbmSnapshot(graph, n, seq, digest)
        if result is None:
            raise ValueError("Missing SBM snapshot")
        return result

    def sbm_fit(
        self,
        snapshot: SbmSnapshot,
        labels: Sequence[int],
        group_count: int,
        *,
        method: str = "analytic_mle",
        engine: EngineName | None = None,
    ) -> SbmFitOutput:
        """Send groups in snapshot order. Recheck alignment on a stale snapshot."""
        pairs: list[SbmPair] = []
        summary = self._fit(snapshot, labels, group_count, method, engine, pairs, None)
        return SbmFitOutput(
            summary.group_sizes,
            pairs,
            summary.possible_dyads,
            summary.observed_edges,
            summary.execution,
        )

    def sbm_fit_batches(
        self,
        snapshot: SbmSnapshot,
        labels: Sequence[int],
        group_count: int,
        visit: Callable[[Any], None],
        *,
        method: str = "analytic_mle",
        engine: EngineName | None = None,
    ) -> SbmFitSummary:
        """Visit each PyArrow RecordBatch. Commit any output only after success.

        Raising from visit cancels the exchange. Retaining a batch extends the
        lifetime of its Arrow buffers in the caller.
        """
        if not callable(visit):
            raise TypeError("visit must accept a PyArrow RecordBatch")
        return self._fit(snapshot, labels, group_count, method, engine, None, visit)

    def _fit(
        self,
        snapshot: SbmSnapshot,
        labels: Sequence[int],
        group_count: int,
        method: str,
        engine: EngineName | None,
        pairs: list[SbmPair] | None,
        visit: Callable[[Any], None] | None,
    ) -> SbmFitSummary:
        if len(labels) != snapshot.num_nodes or not 0 < group_count < 2**32:
            raise ValueError("Expected one label per node and a positive uint32 group count")
        cmd = json.dumps(
            dict(
                op="sbm_fit",
                version=_STATISTICS_VERSION,
                graph=snapshot.graph,
                num_nodes=snapshot.num_nodes,
                applied_seq=snapshot.applied_seq,
                snapshot_id=snapshot.snapshot_id,
                group_count=group_count,
                method=method,
                engine=engine,
            )
        ).encode()
        pa = self._pa
        schema = pa.schema([("node_id", pa.uint32()), ("group_id", pa.uint32())])
        descriptor = self._flight.FlightDescriptor.for_command(cmd)
        writer, reader = self._client.do_exchange(descriptor, self._options(exchange=True))
        try:
            writer.begin(schema)
            for start in range(0, len(labels), 65_536):
                stop = min(len(labels), start + 65_536)
                writer.write_batch(
                    pa.record_batch(
                        [
                            pa.array(range(start, stop), type=pa.uint32()),
                            pa.array(map(operator.index, labels[start:stop]), type=pa.uint32()),
                        ],
                        schema=schema,
                    )
                )
            writer.done_writing()
            result = _read_fit(pa, reader, snapshot, group_count, method, pairs, visit)
        except BaseException:
            # Cancel the peer before closing an incomplete upload. Preserve the
            # original error even when the transport reports cancellation too.
            with suppress(Exception):
                reader.cancel()
            with suppress(Exception):
                writer.close()
            raise
        writer.close()
        return result


def _matches(batch: Any, schema: Any, *, nullable: str | None = None) -> bool:
    return (
        batch.schema.names == schema.names
        and batch.schema.types == schema.types
        and all(
            f.name == nullable or not col.null_count
            for f, col in zip(schema, batch.columns, strict=True)
        )
    )


_FIELDS: tuple[Literal["I", "Q", "d"], ...] = ("I", "I", "Q", "Q", "d", "Q")


def _values(column: Any, code: Literal["I", "Q", "d"]) -> Iterator[Any]:
    """Borrow an already type-checked primitive array, including sliced arrays."""
    bitmap, data = column.buffers()
    first: int = column.offset
    last = first + len(column)
    # Arrow offsets are in elements. Narrow to the logical length before
    # casting so padding and adjacent slices never become extra values.
    width = column.type.bit_width // 8
    raw = memoryview(data).cast("B")[first * width : last * width]
    values = raw.cast("d") if code == "d" else raw.cast(code)
    if len(values) != len(column):
        raise ValueError("Short SBM value buffer")
    if not column.null_count:
        yield from values
        return
    valid = memoryview(bitmap).cast("B")
    for i, value in enumerate(values, first):
        yield value if valid[i // 8] & (1 << (i % 8)) else None


def _read_fit(
    pa: Any,
    reader: Any,
    snapshot: SbmSnapshot,
    groups: int,
    method: str,
    pairs: list[SbmPair] | None,
    visit: Callable[[Any], None] | None,
) -> SbmFitSummary:
    meta: dict[bytes, bytes] = reader.schema.metadata or {}
    expected = dict(
        op="sbm_fit",
        statistics_version=str(_STATISTICS_VERSION),
        graph=snapshot.graph,
        snapshot_id=snapshot.snapshot_id,
        num_nodes=str(snapshot.num_nodes),
        applied_seq=str(snapshot.applied_seq),
        group_count=str(groups),
    )
    if any(meta.get(k.encode()) != v.encode() for k, v in expected.items()):
        raise ValueError("SBM result does not match the requested snapshot")
    execution = json.loads(meta[b"execution"])
    if execution["plan"]["method"] != method or not execution["plan"]["kernel"]:
        raise ValueError("Invalid SBM execution plan")
    possible = int(meta[b"possible_dyads"])
    observed = int(meta[b"observed_edges"])
    schema = pa.schema(
        [
            ("left", pa.uint32()),
            ("right", pa.uint32()),
            ("possible_dyads", pa.uint64()),
            ("observed_edges", pa.uint64()),
            ("probability", pa.float64()),
            ("right_size", pa.uint64()),
        ]
    )
    sizes: list[int] = []
    left = total_dyads = total_edges = 0
    for chunk in reader:
        batch = chunk.data
        if (
            batch is None
            or not 0 < batch.num_rows <= 16_384
            or not _matches(batch, schema, nullable="probability")
        ):
            raise ValueError("Invalid SBM pair batch")
        columns = (_values(col, code) for col, code in zip(batch.columns, _FIELDS, strict=True))
        for a, b, count, edges, probability, size in zip(*columns, strict=True):
            if left == 0:
                sizes.append(size)
            if (
                b >= groups
                or a != left
                or b != len(sizes) - 1
                or size != sizes[-1]
                or edges > count
                or (probability is None) != (count == 0)
                or (probability is not None and not 0 <= probability <= 1)
            ):
                raise ValueError("Invalid SBM pair data")
            if pairs is not None:
                pairs.append(
                    SbmPair(
                        a, b, count, edges, probability, "no_dyads" if probability is None else None
                    )
                )
            total_dyads += count
            total_edges += edges
            left = 0 if a == b else left + 1
        if visit is not None:
            visit(batch)
    if (
        left
        or len(sizes) != groups
        or sum(sizes) != snapshot.num_nodes
        or total_dyads != possible
        or total_edges != observed
    ):
        raise ValueError("Incomplete SBM response")
    return SbmFitSummary(sizes, possible, observed, execution)
