"""Private, short-lived loopback database for integration tests and measurements."""

import contextlib
import secrets
import socket
import subprocess


def run(*args):
    subprocess.run(
        args, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


@contextlib.contextmanager
def postgres(root):
    data = root / "data"
    log = root / "pg.log"
    password = secrets.token_hex(24)
    credentials = root / "pg.pass"
    credentials.write_text(password + "\n", encoding="ascii")
    run("initdb", "-D", data, "-U", "tg_test", "-A", "scram-sha-256",
        f"--pwfile={credentials}", "--no-sync", "-E", "UTF8", "--locale=C")
    credentials.unlink()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    options = (f"-h 127.0.0.1 -p {port} -c shared_buffers=16MB "
               "-c log_statement=all -c logging_collector=off")
    try:
        run("pg_ctl", "-D", data, "-w", "-l", log, "-o", options, "start")
        yield f"host=127.0.0.1 port={port} dbname=postgres user=tg_test password={password}", log
    finally:
        if (data / "postmaster.pid").exists():
            run("pg_ctl", "-D", data, "-w", "-m", "fast", "stop")
