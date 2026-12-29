"""Typed output dataclasses for combinatorial, flow, path, and triangle graph operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LinkPredictionMetricName = Literal[
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "resource_allocation",
]


@dataclass(frozen=True, slots=True)
class TriangleStats:
    """Triangle counts and local/global clustering metrics returned by `Graph.triangles()`."""

    total_triangles: int
    per_node_triangles: list[int]
    local_clustering: list[float]
    average_clustering: float
    transitivity: float


@dataclass(frozen=True, slots=True)
class BellmanFordOutput:
    """Negative-weight single-source shortest paths and reachable negative-cycle indicator."""

    has_negative_cycle: bool
    distances: list[float]
    predecessors: list[int]


@dataclass(frozen=True, slots=True)
class MaxFlowOutput:
    """Maximum `s-t` flow value and minimum `s-t` cut source-side vertex membership."""

    max_flow: float
    source_partition: list[bool]


@dataclass(frozen=True, slots=True)
class TrussEdgeInfo:
    """Undirected edge `(src < dst)` annotated with its maximum `k`-truss level (`>= 2`)."""

    src: int
    dst: int
    trussness: int


@dataclass(frozen=True, slots=True)
class KTrussOutput:
    """Wang-Cheng triangle-support K-Truss edge decomposition output."""

    max_truss: int
    edges: list[TrussEdgeInfo]


@dataclass(frozen=True, slots=True)
class ColoringOutput:
    """Welsh-Powell greedy vertex coloring assignment (`0..num_colors-1`)."""

    num_colors: int
    colors: list[int]


@dataclass(frozen=True, slots=True)
class MatchingOutput:
    """General-graph Edmonds Blossom maximum-weight matching output."""

    total_weight: float
    pairs: list[tuple[int, int, float]]
