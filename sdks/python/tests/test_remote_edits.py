"""Exercise versioned edits over a real Flight connection without native bindings."""

from __future__ import annotations

import http.client
import importlib
import json
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from collections.abc import Iterator


def _ids(*rows: tuple[int, int, int | None]) -> Any:
    pa = importlib.import_module("pyarrow")
    return pa.record_batch(
        [
            pa.array([u for u, _, _ in rows], pa.uint32()),
            pa.array([v for _, v, _ in rows], pa.uint32()),
            pa.array([i for _, _, i in rows], pa.int64()),
        ],
        names=["src", "dst", "edge_seq_id"],
    )


def _mount(client: tg.RemoteClient) -> None:
    client.import_arrow(
        "demo",
        _ids((0, 1, 41), (0, 1, 42), (0, 0, 41)),
        directed=False,
        edge_seq_id_col="edge_seq_id",
        seq_id=20,
        mode="full",
    )


def _metrics(endpoint: str) -> dict[str, int]:
    conn = http.client.HTTPConnection(endpoint.removeprefix("grpc://"), timeout=5)
    try:
        conn.request("GET", "/metrics", headers={"Authorization": "Bearer test-sbm"})
        response = conn.getresponse()
        assert response.status == 200
        return {
            key: int(value)
            for line in response.read().decode().splitlines()
            if line.startswith("tidegraph_edge_edits_")
            for key, value in [line.split()]
        }
    finally:
        conn.close()


def test_empty_graph_requires_producer_completion(endpoint: str) -> None:
    pa = importlib.import_module("pyarrow")
    empty = _ids().select(["src", "dst"])
    with tg.RemoteClient(endpoint, token="test-sbm") as client:
        _mount(client)
        parent = client.edit_snapshot("demo")

        def broken() -> Iterator[Any]:
            yield empty
            raise ValueError("late failure")

        reader = pa.RecordBatchReader.from_batches(empty.schema, broken())
        with pytest.raises(ValueError, match="late failure"):
            client.import_arrow("demo", reader, expected_rows=0)
        assert client.edit_snapshot("demo") == parent
        info = client.import_arrow("demo", empty, num_nodes=5, mode="full")
        assert (info["num_nodes"], info["num_edges"]) == (5, 0)


def test_remove_parallel_and_loop(endpoint: str) -> None:
    pa = importlib.import_module("pyarrow")
    with tg.RemoteClient(endpoint, token="test-sbm") as client:
        _mount(client)
        initial = _metrics(endpoint)
        parent = client.edit_snapshot("demo")
        assert (parent.num_nodes, parent.applied_seq, parent.directed) == (2, 20, False)
        pages = [_ids((1, 0, 41)), _ids((0, 0, 41))]
        reader = pa.RecordBatchReader.from_batches(pages[0].schema, pages)
        info = client.remove_edges_by_id(parent, reader, expected_rows=2, seq_id=21)
        assert info["applied_seq"] == 21
        assert (info["num_edges"], info["logical_num_edges"], info["num_self_loops"]) == (2, 1, 0)
        current = _metrics(endpoint)
        assert current["tidegraph_edge_edits_messages_received_total"] >= 4
        assert current["tidegraph_edge_edits_messages_sent_total"] == 2
        for key in ("rx_bytes_total", "tx_bytes_total"):
            assert current["tidegraph_edge_edits_" + key] > initial["tidegraph_edge_edits_" + key]
        latest = client.edit_snapshot("demo")
        assert latest.revision != parent.revision
        assert latest.applied_seq == 21
        with pytest.raises(Exception, match="missing or ambiguous"):
            client.remove_edges_by_id(latest, pages[0], seq_id=22)
        assert client.edit_snapshot("demo") == latest
        info = client.remove_edges_by_id(latest, _ids((0, 1, 42)), seq_id=22)
        assert info["num_edges"] == 0 and info["logical_num_edges"] == 0


def test_replacement_and_invalid_removals(endpoint: str) -> None:
    pa = importlib.import_module("pyarrow")
    with tg.RemoteClient(endpoint, token="test-sbm") as client:
        _mount(client)
        old = client.edit_snapshot("demo")
        _mount(client)
        current = client.edit_snapshot("demo")
        assert old.applied_seq == current.applied_seq and old.revision != current.revision
        first = _ids((0, 1, 41))
        with pytest.raises(Exception, match="stale edge removal parent"):
            client.remove_edges_by_id(old, first, seq_id=21)
        with pytest.raises(Exception, match=r"(?i)budget|resource"):
            client.remove_edges_by_id(current, first, seq_id=21, host_limit_bytes=0)
        for page, reason in (
            (_ids((1, 0, 41)), "duplicate edge removal"),
            (_ids((0, 1, 99)), "missing or ambiguous"),
            (_ids((0, 1, 0)), "missing edge identity"),
            (_ids((0, 1, None)), "non-null"),
        ):
            table = pa.Table.from_batches([first, page])
            with pytest.raises(Exception, match=reason):
                client.remove_edges_by_id(current, table, seq_id=21)
            assert client.edit_snapshot("demo") == current
        with pytest.raises(Exception, match="non-null"):
            client.remove_edges_by_id(
                current, first.select(["dst", "src", "edge_seq_id"]), seq_id=21
            )

        def failed() -> Iterator[Any]:
            yield first
            yield _ids((0, 1, 42))
            raise RuntimeError("producer failed")

        reader = pa.RecordBatchReader.from_batches(first.schema, failed())
        with pytest.raises(RuntimeError, match="producer failed"):
            client.remove_edges_by_id(current, reader, seq_id=21, expected_rows=2)
        assert client.edit_snapshot("demo") == current
        client.import_arrow("demo", first.select(["src", "dst"]), mode="lazy")
        with pytest.raises(Exception, match="read-only"):
            client.edit_snapshot("demo")


def test_competing_writers_between_pages(endpoint: str) -> None:
    flight = importlib.import_module("pyarrow.flight")
    opts = flight.FlightCallOptions(timeout=10, headers=[(b"authorization", b"Bearer test-sbm")])
    with tg.RemoteClient(endpoint, token="test-sbm") as client, flight.connect(endpoint) as raw:
        _mount(client)
        parent = client.edit_snapshot("demo")
        cmd = dict(
            op="remove_edges_by_id",
            version=1,
            space_id="demo",
            parent_revision=parent.revision,
            expected_rows=2,
            seq_id=22,
        )
        first = _ids((0, 1, 41))
        descriptor = flight.FlightDescriptor.for_command(json.dumps(cmd).encode())
        key = "tidegraph_edge_edits_messages_received_total"
        baseline = _metrics(endpoint)[key]
        writer, metadata = raw.do_put(descriptor, first.schema, opts)
        try:
            writer.write_batch(first)
            deadline = time.monotonic() + 5
            # Observe both schema and data at the server before the second
            # writer advances the parent. No reliance on a fixed sleep.
            while _metrics(endpoint)[key] < baseline + 2:
                if time.monotonic() >= deadline:
                    pytest.fail("first page never reached the server")
                time.sleep(0.01)
            winner = client.remove_edges_by_id(parent, _ids((0, 1, 42)), seq_id=21)
            assert winner["num_edges"] == 3 and winner["applied_seq"] == 21
            writer.write_batch(_ids((0, 0, 41)))
            writer.done_writing()
            with pytest.raises(Exception, match="stale parent snapshot"):
                try:
                    metadata.read()
                finally:
                    writer.close()
        finally:
            # Flight may surface the final status on either read or close.
            with suppress(Exception):
                writer.close()
        head = client.edit_snapshot("demo")
        assert head.applied_seq == 21
        info = client.remove_edges_by_id(head, first, seq_id=22)
        assert info["num_edges"] == 1 and info["num_self_loops"] == 1


def test_remove_raw_command_cannot_replace_or_append(endpoint: str) -> None:
    flight = importlib.import_module("pyarrow.flight")
    opts = flight.FlightCallOptions(timeout=10, headers=[(b"authorization", b"Bearer test-sbm")])
    with tg.RemoteClient(endpoint, token="test-sbm") as client, flight.connect(endpoint) as raw:
        _mount(client)
        parent = client.edit_snapshot("demo")
        page = _ids((0, 1, 41))
        cmd = dict(
            op="remove_edges_by_id",
            version=1,
            space_id="demo",
            parent_revision=parent.revision,
            expected_rows=1,
            seq_id=21,
        )
        for changes in (
            dict(expected_rows=2),
            dict(seq_id=20),
            dict(name="demo"),
            dict(append=True),
            dict(version=2),
            dict(op="typo"),
        ):
            descriptor = flight.FlightDescriptor.for_command(json.dumps(cmd | changes).encode())
            with pytest.raises(Exception, match=r"invalid|expected_rows|watermark|expected v1"):
                writer, metadata = raw.do_put(descriptor, page.schema, opts)
                try:
                    writer.write_batch(page)
                    writer.done_writing()
                    metadata.read()
                finally:
                    writer.close()
            assert client.edit_snapshot("demo") == parent
        with tg.RemoteClient(endpoint, token="bad") as denied:
            with pytest.raises(flight.FlightUnauthenticatedError):
                denied.edit_snapshot("demo")
            with pytest.raises(flight.FlightUnauthenticatedError):
                denied.remove_edges_by_id(parent, page, seq_id=21)
        assert client.edit_snapshot("demo") == parent
