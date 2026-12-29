"""Public `Graph` handle and typed analytical/subgraph/statistical output models."""

from __future__ import annotations

from tidegraph.graph.handle import Graph
from tidegraph.graph.results import (
    BellmanFordOutput,
    ColoringOutput,
    KTrussOutput,
    LinkPredictionMetricName,
    MatchingOutput,
    MaxFlowOutput,
    TriangleStats,
    TrussEdgeInfo,
)
from tidegraph.graph.statistics import (
    ErgmFitOutput,
    ErgmGofBin,
    ErgmGofOutput,
    ErgmTermResult,
    SbmFitOutput,
    SbmPair,
)
from tidegraph.graph.subgraph import (
    CausalNodeInfo,
    CausalSubgraphOutput,
    ContextEdgeInfo,
    ContextNodeInfo,
    ContextSubgraphOutput,
)

__all__ = [
    "BellmanFordOutput",
    "CausalNodeInfo",
    "CausalSubgraphOutput",
    "ColoringOutput",
    "ContextEdgeInfo",
    "ContextNodeInfo",
    "ContextSubgraphOutput",
    "ErgmFitOutput",
    "ErgmGofBin",
    "ErgmGofOutput",
    "ErgmTermResult",
    "Graph",
    "KTrussOutput",
    "LinkPredictionMetricName",
    "MatchingOutput",
    "MaxFlowOutput",
    "SbmFitOutput",
    "SbmPair",
    "TriangleStats",
    "TrussEdgeInfo",
]
