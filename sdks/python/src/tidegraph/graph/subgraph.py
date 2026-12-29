"""Structural, Roaring-masked, temporal, `ContextSubgraph`, and `CausalSubgraph` projections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tidegraph._engine import EngineName
    from tidegraph._native import NativeGraph
    from tidegraph.graph.handle import Graph


@dataclass(frozen=True, slots=True)
class ContextNodeInfo:
    node_id: int
    external_id: str | None
    node_type: int
    anchor_score: float
    ppr_score: float
    fused_score: float
    hop: int
    is_anchor: bool
    is_bridge: bool


@dataclass(frozen=True, slots=True)
class ContextEdgeInfo:
    src: int
    dst: int
    weight: float
    edge_type: int
    edge_seq_id: int
    timestamp_ms: int | None
    is_bridge: bool


@dataclass(frozen=True, slots=True)
class ContextSubgraphOutput:
    nodes: list[ContextNodeInfo]
    edges: list[ContextEdgeInfo]
    subgraph: Graph


@dataclass(frozen=True, slots=True)
class CausalNodeInfo:
    node_id: int
    external_id: str | None
    node_type: int
    earliest_arrival_ts_ms: int | None
    hop: int


@dataclass(frozen=True, slots=True)
class CausalSubgraphOutput:
    nodes: list[CausalNodeInfo]
    edges: list[ContextEdgeInfo]
    subgraph: Graph


class GraphSubgraphMixin:
    if TYPE_CHECKING:
        _graph: NativeGraph

    def subgraph(self, seeds: list[int], hops: int = 1) -> Graph:
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.subgraph(seeds, hops))

    def induced_subgraph(self, nodes: list[int]) -> Graph:
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.induced_subgraph(nodes))

    def filter_edges(self, min_weight: float) -> Graph:
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.filter_edges(min_weight))

    def to_undirected(self) -> Graph:
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.to_undirected())

    def transpose(self) -> Graph:
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.transpose())

    def filter_nodes_roaring(self, roaring_bytes: bytes) -> Graph:
        """Extract induced subgraph over vertices present in standard portable `RoaringBitmap`
        bytes (`roaring_bytes`), avoiding full compaction on `DeltaOverlay` and pruning `scan_*`.
        """
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.filter_nodes_roaring(roaring_bytes))

    def subgraph_roaring(
        self,
        seeds: Sequence[int],
        roaring_bytes: bytes,
        hops: int = 1,
    ) -> Graph:
        """Extract `hops`-hop neighborhood around `seeds` restricted strictly to `roaring_bytes`."""
        from tidegraph.graph.handle import Graph
        return Graph(
            self._graph.subgraph_roaring([int(s) for s in seeds], roaring_bytes, int(hops))
        )

    def bfs_roaring(self, source: int, roaring_bytes: bytes) -> list[int]:
        """BFS hop distances (`0..num_nodes`, `0xFFFFFFFF` if unreachable or outside mask)."""
        return [int(d) for d in self._graph.bfs_roaring(int(source), roaring_bytes)]

    def pagerank_roaring(
        self,
        roaring_bytes: bytes,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]:
        """Zero-copy PageRank restricted strictly to `roaring_bytes` (`0.0` outside mask)."""
        return [
            float(s)
            for s in self._graph.pagerank_roaring(roaring_bytes, alpha, max_iters, tol_l1)
        ]

    def ppr_roaring(
        self,
        seeds: Sequence[int],
        roaring_bytes: bytes,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]:
        """Zero-copy Personalized PageRank from `seeds` restricted strictly to `roaring_bytes`."""
        return [
            float(s)
            for s in self._graph.ppr_roaring(
                [int(u) for u in seeds],
                roaring_bytes,
                alpha,
                max_iters,
                tol_l1,
            )
        ]

    def leiden_roaring(
        self,
        roaring_bytes: bytes,
        resolution: float = 1.0,
    ) -> tuple[list[int], float]:
        """Leiden community detection restricted to `roaring_bytes` (`0xFFFFFFFF` outside mask)."""
        labels, mod = self._graph.leiden_roaring(roaring_bytes, resolution)
        return [int(c) for c in labels], float(mod)

    def filter_time_window(self, min_ts_ms: int, max_ts_ms: int) -> Graph:
        """Retain only edges whose millisecond timestamp falls inside `[min_ts_ms, max_ts_ms]`."""
        from tidegraph.graph.handle import Graph
        return Graph(self._graph.filter_time_window(min_ts_ms, max_ts_ms))

    def context_subgraph(
        self,
        anchors: Sequence[tuple[int, float] | int],
        *,
        alpha: float = 0.85,
        eps: float = 1e-4,
        degree_penalty: float = 0.5,
        reverse_weight_scale: float = 0.7,
        max_nodes: int = 48,
        max_edges: int = 128,
        max_hops: int = 3,
        bridge_anchors: bool = True,
        node_type_mask: int = 0,
        edge_type_mask: int = 0,
        roaring_mask: bytes | None = None,
        time_half_life_ms: int | None = None,
        reference_ts_ms: int | None = None,
        time_window_ms: tuple[int, int] | None = None,
        causal_order: Literal["none", "non_decreasing", "strictly_increasing"] = "none",
        max_hop_lag_ms: int | None = None,
        engine: EngineName | None = None,
    ) -> ContextSubgraphOutput:
        """Extract a bounded GraphRAG core subgraph (heuristic: `eps`-truncated local forward-push
        approximate PPR, hub damping, greedy multi-anchor bridges, and Roaring/ontology masks).
        """
        from tidegraph.graph.handle import Graph

        norm_anchors: list[tuple[int, float]] = [
            (int(a[0]), float(a[1])) if isinstance(a, tuple) else (int(a), 1.0)
            for a in anchors
        ]
        raw_nodes, raw_edges, sub = self._graph.context_subgraph(
            norm_anchors,
            alpha=float(alpha),
            eps=float(eps),
            degree_penalty=float(degree_penalty),
            reverse_weight_scale=float(reverse_weight_scale),
            max_nodes=int(max_nodes),
            max_edges=int(max_edges),
            max_hops=int(max_hops),
            bridge_anchors=bool(bridge_anchors),
            node_type_mask=int(node_type_mask),
            edge_type_mask=int(edge_type_mask),
            roaring_mask=roaring_mask,
            time_half_life_ms=time_half_life_ms,
            reference_ts_ms=reference_ts_ms,
            time_window_ms=time_window_ms,
            causal_order=causal_order,
            max_hop_lag_ms=max_hop_lag_ms,
            engine=engine,
        )
        return ContextSubgraphOutput(
            nodes=[
                ContextNodeInfo(
                    node_id=int(nid),
                    external_id=ext,
                    node_type=int(nt),
                    anchor_score=float(asc),
                    ppr_score=float(psc),
                    fused_score=float(fsc),
                    hop=int(hop),
                    is_anchor=bool(ia),
                    is_bridge=bool(ib),
                )
                for (nid, ext, nt, asc, psc, fsc, hop, ia, ib) in raw_nodes
            ],
            edges=[
                ContextEdgeInfo(
                    src=int(s),
                    dst=int(d),
                    weight=float(w),
                    edge_type=int(et),
                    edge_seq_id=int(seq),
                    timestamp_ms=ts,
                    is_bridge=bool(ib),
                )
                for (s, d, w, et, seq, ts, ib) in raw_edges
            ],
            subgraph=Graph(sub),
        )

    def causal_subgraph(
        self,
        seeds: Sequence[tuple[int, int | None] | int],
        *,
        max_hops: int = 4,
        max_nodes: int = 64,
        max_edges: int = 192,
        order: Literal["non_decreasing", "strictly_increasing"] = "non_decreasing",
        time_window_ms: tuple[int, int] | None = None,
        max_hop_lag_ms: int | None = None,
        node_type_mask: int = 0,
        edge_type_mask: int = 0,
        roaring_mask: bytes | None = None,
        engine: EngineName | None = None,
    ) -> CausalSubgraphOutput:
        """Extract a cross-hop monotonic temporal causal subgraph (`t_{k+1} >= t_k` or `>`)."""
        from tidegraph.graph.handle import Graph

        norm_seeds: list[tuple[int, int | None]] = [
            (int(s[0]), int(s[1]) if s[1] is not None else None)
            if isinstance(s, tuple)
            else (int(s), None)
            for s in seeds
        ]
        raw_nodes, raw_edges, sub = self._graph.causal_subgraph(
            norm_seeds,
            max_hops=int(max_hops),
            max_nodes=int(max_nodes),
            max_edges=int(max_edges),
            order=order,
            time_window_ms=time_window_ms,
            max_hop_lag_ms=max_hop_lag_ms,
            node_type_mask=int(node_type_mask),
            edge_type_mask=int(edge_type_mask),
            roaring_mask=roaring_mask,
            engine=engine,
        )
        return CausalSubgraphOutput(
            nodes=[
                CausalNodeInfo(
                    node_id=int(nid),
                    external_id=ext,
                    node_type=int(nt),
                    earliest_arrival_ts_ms=ts,
                    hop=int(hop),
                )
                for (nid, ext, nt, ts, hop) in raw_nodes
            ],
            edges=[
                ContextEdgeInfo(
                    src=int(s),
                    dst=int(d),
                    weight=float(w),
                    edge_type=int(et),
                    edge_seq_id=int(seq),
                    timestamp_ms=ts,
                    is_bridge=bool(ib),
                )
                for (s, d, w, et, seq, ts, ib) in raw_edges
            ],
            subgraph=Graph(sub),
        )
