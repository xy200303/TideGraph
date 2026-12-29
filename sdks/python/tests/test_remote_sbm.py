"""Exercise the Python Flight client against tidegraphd built with flight,redb."""

from __future__ import annotations

import http.client
import importlib
import os
from typing import TYPE_CHECKING, Any

import pytest

import tidegraph as tg

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def _mount(endpoint: str, src: int, dst: int) -> None:
    pa = importlib.import_module("pyarrow")
    flight = importlib.import_module("pyarrow.flight")
    options = flight.FlightCallOptions(timeout=10, headers=[(b"authorization", b"Bearer test-sbm")])
    batch = pa.record_batch(
        [pa.array([src], pa.uint32()), pa.array([dst], pa.uint32()), pa.array([1], pa.float32())],
        names=["src", "dst", "weight"],
    )
    cmd = flight.FlightDescriptor.for_command(b'{"name":"demo","directed":false}')
    with flight.connect(endpoint) as client:
        writer, metadata = client.do_put(cmd, batch.schema, options)
        writer.write_batch(batch)
        writer.done_writing()
        assert metadata.read() is not None
        writer.close()


def _metrics(endpoint: str) -> dict[str, int]:
    connection = http.client.HTTPConnection(endpoint.removeprefix("grpc://"), timeout=5)
    try:
        connection.request("GET", "/metrics")
        response = connection.getresponse()
        assert response.status == 200
        return {
            key: int(value)
            for line in response.read().decode().splitlines()
            if line.startswith(("tidegraph_sbm_", "tidegraph_worker_tx_bytes_total "))
            for key, value in [line.split()]
        }
    finally:
        connection.close()


def test_sliced_flight_columns() -> None:
    pytest.importorskip("pyarrow")
    pa = importlib.import_module("pyarrow")
    remote = importlib.import_module("tidegraph.remote")
    # Validity starts mid-byte and crosses the next byte boundary.
    values = [0.0, None, 1.0, None, 0.25]
    probability = pa.array([1.0] * 6 + values + [None]).slice(6, 5)
    assert list(remote._values(probability, "d")) == values
    for ty, code in ((pa.uint32(), "I"), (pa.uint64(), "Q")):
        indices = pa.array([0, 1, 2, 2**32 - 1, 4], ty).slice(1, 3)
        assert list(remote._values(indices, code)) == [1, 2, 2**32 - 1]


def test_remote_sbm(endpoint: str) -> None:
    flight = importlib.import_module("pyarrow.flight")
    pa = importlib.import_module("pyarrow")
    _mount(endpoint, 0, 3)
    with (
        tg.RemoteClient(endpoint, token="bad", timeout_sec=10) as denied,
        pytest.raises(flight.FlightUnauthenticatedError),
    ):
        denied.sbm_snapshot("demo")
    with tg.RemoteClient(endpoint, token="test-sbm", timeout_sec=10) as client:
        assert _metrics(endpoint)["tidegraph_sbm_messages_received_total"] == 0
        snapshot = client.sbm_snapshot("demo")
        assert snapshot.num_nodes == 4
        bound = _metrics(endpoint)
        assert bound["tidegraph_sbm_messages_received_total"] == 1
        assert bound["tidegraph_sbm_messages_sent_total"] == 2
        labels = [0, 0, 1, 1]
        result = client.sbm_fit(snapshot, labels, 183, engine="cpu")
        fitted = _metrics(endpoint)
        assert fitted["tidegraph_sbm_rx_bytes_total"] - bound["tidegraph_sbm_rx_bytes_total"] > 32
        assert fitted["tidegraph_sbm_tx_bytes_total"] - bound["tidegraph_sbm_tx_bytes_total"] >= (
            40 * 16_836
        )
        assert fitted["tidegraph_sbm_messages_sent_total"] >= 5
        assert fitted["tidegraph_worker_tx_bytes_total"] == 0
        assert result.group_sizes == [2, 2] + [0] * 181
        assert result.possible_dyads == 6 and result.observed_edges == 1
        assert len(result.pairs) == 16_836
        assert result.pairs[1] == tg.SbmPair(0, 1, 4, 1, 0.25, None)
        assert result.pairs[-1] == tg.SbmPair(182, 182, 0, 0, None, "no_dyads")
        assert result.execution["plan"]["method"] == "analytic_mle"
        pages: list[Any] = []
        summary = client.sbm_fit_batches(snapshot, labels, 183, pages.append, engine="cpu")
        assert summary.group_sizes == result.group_sizes
        assert summary.observed_edges == 1 and summary.possible_dyads == 6
        assert len(pages) >= 2
        assert sum(page.num_rows for page in pages) == len(result.pairs)
        assert pages[0].column(4)[1].as_py() == 0.25
        assert pages[-1].column(4)[-1].as_py() is None

        def stop(_page: Any) -> None:
            raise RuntimeError("stop visiting")

        with pytest.raises(RuntimeError, match="stop visiting"):
            client.sbm_fit_batches(snapshot, labels, 183, stop)
        with pytest.raises(ValueError, match="one label"):
            client.sbm_fit(snapshot, labels[:-1], 2)
        with pytest.raises(pa.ArrowInvalid):
            client.sbm_fit(snapshot, labels, 1)
        _mount(endpoint, 2, 3)
        with pytest.raises(pa.ArrowInvalid, match="graph or node mapping changed"):
            client.sbm_fit(snapshot, labels, 2)
        assert client.sbm_snapshot("demo").snapshot_id != snapshot.snapshot_id
        _mount(endpoint, 0, 65_536)
        large = client.sbm_snapshot("demo")
        assert large.num_nodes == 65_537
        many = client.sbm_fit(large, [0] * 65_536 + [1], 2)
        assert many.group_sizes == [65_536, 1]
        assert many.pairs[1].probability == 1 / 65_536


def test_arrow_modes_and_failed_replacement(endpoint: str, tmp_path: Path) -> None:
    pa = importlib.import_module("pyarrow")
    data = pa.table(
        {
            "src": pa.chunked_array([[0], [2]]),
            "dst": pa.chunked_array([[1], [3]]),
        }
    )
    with tg.RemoteClient(endpoint, token="test-sbm", timeout_sec=10) as client:
        info = client.import_arrow(
            "large",
            data,
            directed=False,
            mode="lazy",
            chunk_nodes=1,
            seq_id=42,
        )
        assert info["disk_scanned"] and info["num_edges"] == 4
        assert info["logical_num_edges"] == 2 and info["num_self_loops"] == 0
        snapshot = client.sbm_snapshot("large")
        assert snapshot.applied_seq == 42
        fit = client.sbm_fit(snapshot, [0, 0, 1, 1], 2, engine="cpu")
        assert fit.execution["plan"]["kernel"] == "sbm_analytic_ooc_stream"
        assert fit.execution["chunks_read"] == 4 and fit.observed_edges == 2
        with pytest.raises(pa.ArrowInvalid):
            client.import_arrow("large", data, num_nodes=1)
        with pytest.raises(pa.ArrowInvalid):
            client.import_arrow("large", data.append_column("flag", pa.array([1, 2])), mode="lazy")
        # A normally closed transport can still carry a truncated table.
        flight = importlib.import_module("pyarrow.flight")
        options = flight.FlightCallOptions(
            timeout=10, headers=[(b"authorization", b"Bearer test-sbm")]
        )
        before = set((tmp_path / "spaces").rglob("data"))
        descriptor = flight.FlightDescriptor.for_command(
            b'{"name":"large","expected_rows":2,"mode":"lazy"}'
        )
        with flight.connect(endpoint) as raw:
            writer, _ = raw.do_put(descriptor, data.schema, options)
            writer.write_batch(data.to_batches()[0])
            writer.done_writing()
            with pytest.raises(pa.ArrowInvalid, match="expected_rows"):
                writer.close()
        assert set((tmp_path / "spaces").rglob("data")) == before
        assert not list((tmp_path / "spaces").rglob(".stage-*"))
        assert client.sbm_snapshot("large") == snapshot
        info = client.import_arrow("large", data, directed=False, mode="full", seq_id=43)
        assert not info["disk_scanned"]
        resident = client.sbm_fit(client.sbm_snapshot("large"), [0, 0, 1, 1], 2)
        assert resident.execution["chunks_read"] == 0
        assert fit.pairs == resident.pairs


def test_flight_reader_larger_than_budget(endpoint: str) -> None:
    pa = importlib.import_module("pyarrow")
    n = 256
    pages = 257 if os.environ.get("TG_TEST_LARGE_ARROW") == "1" else 12
    page = pa.record_batch(
        {
            "src": pa.array(range(n), pa.uint32()),
            "dst": pa.array(range(1, n + 1), pa.uint32()),
            "padding": pa.array([b"x" * 8192] * n),
        }
    )
    reader = pa.RecordBatchReader.from_batches
    with tg.RemoteClient(endpoint, token="test-sbm", timeout_sec=90) as client:
        with pytest.raises(ValueError, match="expected_rows"):
            client.import_arrow("stream", reader(page.schema, [page]))
        info = client.import_arrow(
            "stream",
            reader(page.schema, [page] * pages),
            expected_rows=n * pages,
            retain_extra_properties=False,
            mode="lazy",
            chunk_nodes=32,
            host_limit_bytes=16 << 20,
        )
        assert info["disk_scanned"] and info["logical_num_edges"] == n * pages
        snapshot = client.sbm_snapshot("stream")

        def failing() -> Iterator[Any]:
            yield page
            yield page
            raise ValueError("reader stopped after its last row")

        with pytest.raises(ValueError, match="reader stopped"):
            client.import_arrow(
                "stream",
                reader(page.schema, failing()),
                expected_rows=2 * n,
                retain_extra_properties=False,
                mode="lazy",
            )
        with pytest.raises(ValueError, match="expected_rows"):
            client.import_arrow("stream", reader(page.schema, [page]), expected_rows=n - 1)
        assert client.sbm_snapshot("stream") == snapshot
