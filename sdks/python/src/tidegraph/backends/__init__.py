"""Pluggable external distributed and hardware backend adapters for TideGraph."""

from __future__ import annotations

from tidegraph.backends.graphscope import GraphScopeBackend, register_graphscope

__all__ = [
    "GraphScopeBackend",
    "register_graphscope",
]
