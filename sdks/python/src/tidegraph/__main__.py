"""Single-process CLI entrypoint (`python -m tidegraph worker --listen 0.0.0.0:7687`)."""

from __future__ import annotations

import argparse
import sys

from tidegraph._engine import list_backends, serve_worker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tidegraph",
        description="TideGraph single-process distributed worker & backend diagnostic CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    worker_cmd = sub.add_parser(
        "worker",
        help="Start a single-process peer-to-peer distributed worker",
    )
    worker_cmd.add_argument(
        "--listen",
        "-l",
        default="0.0.0.0:7687",
        help="TCP bind address (default: 0.0.0.0:7687)",
    )
    worker_cmd.add_argument(
        "--engine",
        "-e",
        default="auto",
        help="Node-local compute engine on this worker (auto, cpu, gpu, cuda, wgpu)",
    )
    worker_cmd.add_argument(
        "--token",
        "-t",
        default=None,
        help="Optional shared-secret cluster token (or TIDEGRAPH_CLUSTER_TOKEN)",
    )

    sub.add_parser(
        "backends",
        help="List registered compute and distributed backend plugins",
    )

    args = parser.parse_args(argv)
    if args.command == "worker":
        serve_worker(args.listen, engine=args.engine, token=args.token)
        return 0
    if args.command == "backends":
        for info in list_backends():
            state = "ready" if info.available else f"unavailable ({info.status_detail})"
            print(f"{info.name:14s} [{info.tier:15s}] {state}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
