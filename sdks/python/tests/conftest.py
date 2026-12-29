"""Local Flight service fixture shared by remote SDK tests."""
from __future__ import annotations

import http.client
import os
import socket
import subprocess
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def endpoint(tmp_path: Path) -> Iterator[str]:
    daemon = os.environ.get("TIDEGRAPHD_BIN")
    if not daemon:
        pytest.skip("set TIDEGRAPHD_BIN to run the live Flight test")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = sock.getsockname()
    target = f"127.0.0.1:{addr[1]}"
    cmd = [
        daemon,
        "--listen",
        target,
        "--token",
        "test-sbm",
        "--engine",
        "cpu",
        "--cache-dir",
        str(tmp_path / "spaces"),
        "--meta-db",
        str(tmp_path / "test.redb"),
    ]
    with subprocess.Popen(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            deadline = time.monotonic() + 10
            while True:
                if (code := proc.poll()) is not None:
                    pytest.fail(
                        f"tidegraphd exited with code {code} before readiness. "
                        "The fixture uses --meta-db. Build the test server with "
                        "cargo build --locked -p tg-server --features flight,redb"
                    )
                if time.monotonic() >= deadline:
                    pytest.fail("tidegraphd /readyz did not return HTTP 200 within 10 seconds")
                probe = http.client.HTTPConnection(target, timeout=0.25)
                try:
                    probe.request("GET", "/readyz")
                    if probe.getresponse().status == 200:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    probe.close()
                time.sleep(0.05)
            yield "grpc://" + target
        finally:
            if proc.poll() is None:
                proc.terminate()
