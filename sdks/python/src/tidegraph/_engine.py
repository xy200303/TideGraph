"""Four-level execution backend routing and distributed Arrow Flight ring controls."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Generator

    from tidegraph import _native as native
    from tidegraph._native import NativeRingCluster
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

EngineName = Literal["auto", "cpu", "cpu_simd", "cpu_roaring", "gpu", "cuda", "wgpu"]


class RingCluster:
    """Unidirectional Arrow Flight distributed ring cluster handle (`connect_ring`)."""

    def __init__(self, native_ring: NativeRingCluster) -> None:
        self._ring = native_ring

    @property
    def local_rank(self) -> int:
        return int(self._ring.local_rank)

    @property
    def max_net_bw_bps(self) -> int:
        return int(self._ring.max_net_bw_bps)

    @staticmethod
    def split_engine_arg(
        engine: EngineName | RingCluster | None,
    ) -> tuple[str | None, NativeRingCluster | None]:
        if isinstance(engine, RingCluster):
            return None, engine._ring
        return engine, None


def split_engine(
    engine: EngineName | RingCluster | None,
) -> tuple[str | None, NativeRingCluster | None]:
    return RingCluster.split_engine_arg(engine)


def set_engine(engine: EngineName) -> None:
    """Set the process-wide default execution backend (`'auto'`, `'cpu'`, `'gpu'`, etc.)."""
    native.py_set_engine(engine)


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


def connect_ring(
    peers: list[str],
    local_rank: int,
    max_net_bw_bps: int = 150 * 1024 * 1024,
) -> RingCluster:
    """Declare a rate-limited unidirectional Arrow Flight distributed ring cluster."""
    return RingCluster(native.py_connect_ring(peers, local_rank, max_net_bw_bps))
