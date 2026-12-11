"""Exception types raised by the native engine.

They are declared in Rust (`create_exception!`) so a failed call raises a specific class instead of
a bare `ValueError`; a source tree without the compiled extension falls back to local classes with
the same names, which keeps `import tidegraph` working for tooling that only reads type information.
"""

from __future__ import annotations

# The fallback classes below are only used when the compiled extension is absent; pyright sees the
# native types from the stub and flags the shadowing, which is exactly the intent here.
# pyright: reportAssignmentType=false

try:
    from tidegraph._native import (
        BackendUnavailableError,
        BackendUnsupportedError,
        InvalidArgumentError,
        IoError,
        TideGraphError,
        TideGraphRuntimeError,
    )
except ImportError:  # pragma: no cover - only reached without a built extension

    class TideGraphError(Exception):
        """Base class for every error raised by the TideGraph engine."""

    class InvalidArgumentError(TideGraphError):
        """A path, index, or option value is out of range."""

    class IoError(TideGraphError):
        """Reading or writing a CSV, Parquet, Arrow IPC, or GraphAr file failed."""

    class BackendUnavailableError(TideGraphError):
        """The requested GPU backend is not compiled in or no physical device is present."""

    class BackendUnsupportedError(TideGraphError):
        """The requested backend cannot run this algorithm; TideGraph never falls back silently."""

    class TideGraphRuntimeError(TideGraphError):
        """Distributed transport, checkpoint, or internal runtime failure."""


__all__ = [
    "BackendUnavailableError",
    "BackendUnsupportedError",
    "InvalidArgumentError",
    "IoError",
    "TideGraphError",
    "TideGraphRuntimeError",
]
