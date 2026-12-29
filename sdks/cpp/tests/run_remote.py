"""Run a native consumer against a temporary local Flight service."""

import http.client
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time


def wait_ready(proc: subprocess.Popen, address: str) -> None:
    deadline = time.monotonic() + 15
    while proc.poll() is None and time.monotonic() < deadline:
        conn = http.client.HTTPConnection(address, timeout=0.25)
        try:
            conn.request("GET", "/readyz")
            if conn.getresponse().status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(0.05)
    raise RuntimeError(
        f"Flight service unavailable (exit {proc.poll()}). Enable flight,redb"
    )


def run(server: Path, test: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    env = dict(os.environ, TIDEGRAPH_TOKEN=secrets.token_hex(32))
    with tempfile.TemporaryDirectory(prefix="tg-space-test-") as folder:
        cmd = [
            server.resolve(strict=True),
            "--listen",
            address,
            "--engine",
            "cpu",
            "--cache-dir",
            "spaces",
            "--meta-db",
            "fixture.redb",
        ]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with subprocess.Popen(cmd, cwd=folder, env=env, creationflags=flags) as proc:
            try:
                wait_ready(proc, address)
                result = subprocess.run(
                    [test.resolve(strict=True), address],
                    cwd=folder,
                    env=env,
                    creationflags=flags,
                    capture_output=True,
                    timeout=40,
                )
                sys.stdout.buffer.write(result.stdout)
                sys.stderr.buffer.write(result.stderr)
                result.check_returncode()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
