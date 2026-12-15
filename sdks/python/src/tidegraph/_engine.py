"""Pluggable backend registry, 4-level Engine routing, and cluster controls."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from tidegraph import _native as native
    from tidegraph._native import NativeClusterHandle, NativeWorkerServer
else:
    try:
        from tidegraph import _native as native
    except ImportError as _import_err:

        class _MissingNative:
            def __init__(self, cause: ImportError) -> None:
                self._cause = cause

            def __getattr__(self, name: str) -> object:
                msg = (
                    f"Cannot invoke `{name}`: TideGraph native Rust extension "
                    "(`tidegraph._native`) is not installed. Install a prebuilt wheel via "
                    "`pip install tidegraph` or compile locally in `sdks/python` via "
                    "`maturin develop --release`."
                )
                raise RuntimeError(msg) from self._cause

        native = _MissingNative(_import_err)

BuiltinEngineName = Literal[
    "auto",
    "cpu",
    "cpu_simd",
    "cpu_roaring",
    "gpu",
    "cuda",
    "wgpu",
    "graphscope",
    "distributed",
]
EngineName = BuiltinEngineName | str


@dataclass(frozen=True, slots=True)
class BackendStatus:
    """Introspection record returned by `list_backends()`."""

    name: str
    tier: str
    available: bool
    status_detail: str | None
    analytics_ops: tuple[str, ...]
    kernel_ops: tuple[str, ...]


class ClusterHandle:
    """Handle to a registered `tg-distributed` peer-to-peer worker cluster."""

    def __init__(self, native_cluster: NativeClusterHandle) -> None:
        self._cluster = native_cluster

    @property
    def name(self) -> str:
        return str(self._cluster.name)

    @property
    def world_size(self) -> int:
        return int(self._cluster.world_size)

    @property
    def peers(self) -> list[str]:
        return list(self._cluster.peers)

    def ping_all(self) -> None:
        self._cluster.ping_all()

    def stats(self) -> dict[str, int]:
        tx, rx, msgs = self._cluster.stats()
        return {
            "tx_bytes": int(tx),
            "rx_bytes": int(rx),
            "messages_sent": int(msgs),
        }


class WorkerServer:
    """Single-process background `tg-distributed` TCP worker handle (`start_worker`)."""

    def __init__(self, native_server: NativeWorkerServer) -> None:
        self._server = native_server

    @property
    def addr(self) -> str:
        return str(self._server.addr)

    def stats(self) -> dict[str, int]:
        tx, rx, msgs = self._server.stats()
        return {
            "tx_bytes": int(tx),
            "rx_bytes": int(rx),
            "messages_handled": int(msgs),
        }

    def shutdown(self) -> None:
        self._server.shutdown()

    def __enter__(self) -> WorkerServer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()


def set_engine(engine: EngineName) -> None:
    """Set the process-wide default execution backend (`'auto'`, `'cpu'`, `'gpu'`, etc.)."""
    native.py_set_engine(engine)


def current_engine() -> str:
    """Return the active engine name on the current thread."""
    return str(native.py_current_engine())


def reset_engine() -> None:
    """Reset any process-wide `set_engine` override back to `TIDEGRAPH_ENGINE` / `'auto'`."""
    native.py_reset_engine()


@contextmanager
def use_engine(engine: EngineName) -> Generator[None, None, None]:
    """Thread-local context manager overriding the execution backend inside a `with` block."""
    native.py_push_scoped_engine(engine)
    try:
        yield
    finally:
        native.py_pop_scoped_engine()


def register_backend(
    name: str,
    handler: Any,
    *,
    supported_ops: Sequence[str] | None = None,
    tier: str = "distributed",
) -> None:
    """Register a Python analytics backend plugin directly into Rust's `BackendRegistry`."""
    raw_ops: Sequence[Any] = (
        supported_ops
        if supported_ops is not None
        else getattr(handler, "supported_ops", ())
    )
    ops: list[str] = [str(item) for item in raw_ops]
    native.py_register_backend(name, ops, handler, tier)


def unregister_backend(name: str) -> bool:
    """Unregister a custom backend plugin from Rust's `BackendRegistry`."""
    return bool(native.py_unregister_backend(name))


def list_backends() -> list[BackendStatus]:
    """List registered compute and distributed backends and supported operators."""
    raw_items: list[dict[str, Any]] = json.loads(native.py_list_backends_json())
    return [
        BackendStatus(
            name=str(item["name"]),
            tier=str(item["tier"]),
            available=bool(item["available"]),
            status_detail=(
                None if item.get("status_detail") is None else str(item["status_detail"])
            ),
            analytics_ops=tuple(str(x) for x in item.get("analytics_ops", ())),
            kernel_ops=tuple(str(x) for x in item.get("kernel_ops", ())),
        )
        for item in raw_items
    ]


def connect_cluster(
    peers: Sequence[str],
    *,
    name: str = "distributed",
    token: str | None = None,
    checkpoint_dir: str | None = None,
    checkpoint_interval: int = 10,
) -> ClusterHandle:
    """Connect to single-process `tidegraphd` TCP workers and register them under `name`."""
    return ClusterHandle(
        native.py_connect_cluster(
            list(peers),
            name,
            token,
            checkpoint_dir,
            checkpoint_interval,
        )
    )


def register_inproc_cluster(
    world_size: int = 4,
    *,
    name: str = "distributed",
    worker_engine: EngineName = "cpu",
) -> ClusterHandle:
    """Register a zero-network in-process distributed cluster of `world_size` virtual workers."""
    return ClusterHandle(native.py_register_inproc_cluster(world_size, name, worker_engine))


def start_worker(
    listen_addr: str = "127.0.0.1:0",
    *,
    engine: EngineName = "auto",
    token: str | None = None,
) -> WorkerServer:
    """Start a background single-process `tg-distributed` worker in the current process."""
    return WorkerServer(native.py_start_worker(listen_addr, engine, token))


def serve_worker(
    listen_addr: str = "0.0.0.0:7687",
    *,
    engine: EngineName = "auto",
    token: str | None = None,
) -> None:
    """Run a blocking single-process worker daemon (`python -m tidegraph worker`)."""
    native.py_serve_worker_blocking(listen_addr, engine, token)
