"""Centrality, batch cursor, traversal, MST, community, and combinatorial CSR operators."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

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

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from tidegraph._engine import EngineName
    from tidegraph._native import BufferView, CancellationToken, NativeGraph


class GraphOperatorsMixin:
    if TYPE_CHECKING:
        _graph: NativeGraph

    def degree_centrality(
        self,
        weighted: bool = False,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.degree_centrality(weighted, engine)

    def eigenvector_centrality(
        self,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.eigenvector_centrality(max_iters, tol, engine)

    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.katz_centrality(alpha, beta, max_iters, tol, engine)

    def pagerank(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.pagerank(alpha, max_iters, tol_l1, engine)

    def pagerank_view(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> BufferView:
        """Borrow the float32 result via NumPy or Arrow until its last view is released."""
        return self._graph.pagerank_view(alpha, max_iters, tol_l1, engine)

    def explain_pagerank_batches(
        self,
        *,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Plan score and accumulator storage before scanning edges."""
        return json.loads(
            self._graph.explain_pagerank_batches_json(
                alpha=alpha,
                max_iters=max_iters,
                tol_l1=tol_l1,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
            )
        )

    def pagerank_batches(
        self,
        visit: Callable[[int, list[float]], object],
        *,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Deliver final scores in node order, at most 1,024 scores per callback.

        The caller owns each list. Callback errors stop delivery. Cancellation
        raises InterruptedError. Check work.converged before publishing results.
        """
        return json.loads(
            self._graph.pagerank_batches_json(
                visit,
                alpha=alpha,
                max_iters=max_iters,
                tol_l1=tol_l1,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
                cancellation=cancellation,
            )
        )

    def ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.ppr(seeds, alpha, max_iters, tol_l1, engine)

    def ppr_view(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> BufferView:
        """Borrow the float32 result via NumPy or Arrow until its last view is released."""
        return self._graph.ppr_view(seeds, alpha, max_iters, tol_l1, engine)

    def hits(
        self,
        max_iters: int = 100,
        tol: float = 1e-6,
        engine: EngineName | None = None,
    ) -> tuple[list[float], list[float]]:
        hubs, auths = self._graph.hits(max_iters, tol, engine)
        return list(hubs), list(auths)

    def betweenness_centrality(
        self,
        k_samples: int | None = None,
        normalized: bool = True,
        engine: EngineName | None = None,
    ) -> list[float]:
        """Brandes betweenness centrality (`k_samples=None` exact; `K` sampled pivots)."""
        return self._graph.betweenness_centrality(k_samples, normalized, engine)

    def closeness_centrality(
        self,
        k_samples: int | None = None,
        engine: EngineName | None = None,
    ) -> list[float]:
        """Wasserman-Faust closeness centrality (`k_samples=None` exact; `K` sampled pivots)."""
        return self._graph.closeness_centrality(k_samples, engine)

    def harmonic_centrality(
        self,
        k_samples: int | None = None,
        engine: EngineName | None = None,
    ) -> list[float]:
        """Harmonic centrality (`k_samples=None` exact; `K` sampled pivots)."""
        return self._graph.harmonic_centrality(k_samples, engine)

    def bfs(self, source: int, engine: EngineName | None = None) -> list[int]:
        return self._graph.bfs(source, engine)

    def explain_bfs_batches(
        self,
        source: int,
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Plan a bounded BFS. By default block reuse starts on a backward step.

        Set chunk_cache_limit_bytes to zero for one window or a positive limit
        to allow reuse from the first block.
        """
        return json.loads(
            self._graph.explain_bfs_batches_json(
                source,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
            )
        )

    def bfs_batches(
        self,
        source: int,
        visit: Callable[[int, list[int]], object],
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        chunk_cache_limit_bytes: int | None = None,
        cancellation: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Call visit(first_node, distances) for ordered batches of at most 1024 nodes.

        Unreachable nodes have distance 2**32 - 1. Raising stops delivery and removes
        scratch files. The caller owns retained lists. Returns the plan and I/O counters.
        Cancellation during traversal or delivery raises InterruptedError.
        """
        return json.loads(
            self._graph.bfs_batches_json(
                source,
                visit,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                chunk_cache_limit_bytes=chunk_cache_limit_bytes,
                cancellation=cancellation,
            )
        )

    def sssp(
        self,
        source: int,
        delta: float = 0.5,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.sssp(source, delta, engine)

    def astar(
        self,
        source: int,
        target: int,
        engine: EngineName | None = None,
    ) -> tuple[float, list[int]] | None:
        res = self._graph.astar(source, target, engine)
        if res is None:
            return None
        cost, path = res
        return float(cost), list(path)

    def wcc(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.wcc(engine)

    def explain_wcc_batches(
        self,
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Plan one pass over the edges and report the selected parent storage."""
        return json.loads(
            self._graph.explain_wcc_batches_json(
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
            )
        )

    def wcc_batches(
        self,
        visit: Callable[[int, list[int]], object],
        *,
        engine: EngineName | None = None,
        host_limit_bytes: int | None = None,
        scratch_limit_bytes: int | None = None,
        scratch_dir: str | Path | None = None,
        cancellation: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Deliver dense component labels in node order, up to 1024 per call.

        Raising in visit stops delivery. The caller owns retained Python lists.
        """
        return json.loads(
            self._graph.wcc_batches_json(
                visit,
                engine=engine,
                host_limit_bytes=host_limit_bytes,
                scratch_limit_bytes=scratch_limit_bytes,
                scratch_dir=scratch_dir,
                cancellation=cancellation,
            )
        )

    def scc(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.scc(engine)

    def toposort(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.toposort(engine)

    def explain_mst(
        self,
        *,
        algorithm: Literal["boruvka", "kruskal"] | None = None,
        engine: EngineName | None = None,
    ) -> dict[str, Any]:
        """Describe the selected MST implementation and extra host memory in bytes."""
        return json.loads(self._graph.explain_mst_json(algorithm=algorithm, engine=engine))

    def mst(
        self,
        *,
        algorithm: Literal["boruvka", "kruskal"] | None = None,
        engine: EngineName | None = None,
    ) -> list[tuple[int, int, float]]:
        """Minimum spanning forest of the undirected projection. Defaults to Boruvka."""
        edges, _ = self._graph.mst_run(algorithm=algorithm, engine=engine)
        return edges

    def mst_with_report(
        self,
        *,
        algorithm: Literal["boruvka", "kruskal"] | None = None,
        engine: EngineName | None = None,
    ) -> tuple[list[tuple[int, int, float]], dict[str, Any]]:
        """Return the forest and its execution report from a single solver call."""
        edges, raw = self._graph.mst_run(algorithm=algorithm, engine=engine, report=True)
        if raw is None:
            raise RuntimeError("missing MST execution report")
        return edges, json.loads(raw)

    def articulation_points(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.articulation_points(engine)

    def bridges(self, engine: EngineName | None = None) -> list[tuple[int, int]]:
        return [(int(u), int(v)) for (u, v) in self._graph.bridges(engine)]

    def leiden(
        self,
        resolution: float = 1.0,
        objective: Literal["modularity", "cpm"] = "modularity",
        engine: EngineName | None = None,
    ) -> tuple[list[int], float]:
        """Heuristic Leiden community detection (NP-hard objective; connected clusters)."""
        labels, score = self._graph.leiden(resolution, objective, engine)
        return list(labels), float(score)

    def louvain(
        self,
        resolution: float = 1.0,
        engine: EngineName | None = None,
    ) -> tuple[list[int], float]:
        """Heuristic multi-level Louvain modularity clustering."""
        labels, score = self._graph.louvain(resolution, engine)
        return list(labels), float(score)

    def lpa(
        self,
        max_iters: int = 30,
        engine: EngineName | None = None,
    ) -> tuple[list[int], int]:
        """Heuristic weighted Label Propagation community clustering."""
        return self._graph.lpa(max_iters, engine)

    def k_core(self, engine: EngineName | None = None) -> list[int]:
        return self._graph.k_core(engine)

    def triangles(self, engine: EngineName | None = None) -> TriangleStats:
        total, per_node, local_cc, avg_cc, trans = self._graph.triangles(engine)
        return TriangleStats(
            total_triangles=total,
            per_node_triangles=per_node,
            local_clustering=local_cc,
            average_clustering=avg_cc,
            transitivity=trans,
        )

    def clustering_coefficient(
        self,
        engine: EngineName | None = None,
    ) -> list[float]:
        return self._graph.clustering_coefficient(engine)

    def bellman_ford(
        self,
        source: int,
        engine: EngineName | None = None,
    ) -> BellmanFordOutput:
        has_neg, dists, preds = self._graph.bellman_ford(source, engine)
        return BellmanFordOutput(
            has_negative_cycle=bool(has_neg),
            distances=list(dists),
            predecessors=list(preds),
        )

    def k_shortest_paths(
        self,
        source: int,
        target: int,
        k: int = 5,
        engine: EngineName | None = None,
    ) -> list[tuple[float, list[int]]]:
        raw = self._graph.k_shortest_paths(source, target, k, engine)
        return [(float(d), list(nodes)) for (d, nodes) in raw]

    def find_cycle(
        self,
        source: int | None = None,
        engine: EngineName | None = None,
    ) -> list[int] | None:
        cyc = self._graph.find_cycle(source, engine)
        return None if cyc is None else list(cyc)

    def max_flow(
        self,
        source: int,
        sink: int,
        engine: EngineName | None = None,
    ) -> MaxFlowOutput:
        flow, part = self._graph.max_flow(source, sink, engine)
        return MaxFlowOutput(
            max_flow=float(flow),
            source_partition=[bool(b) for b in part],
        )

    def k_truss(
        self,
        engine: EngineName | None = None,
    ) -> KTrussOutput:
        max_truss, edges = self._graph.k_truss(engine)
        return KTrussOutput(
            max_truss=int(max_truss),
            edges=[
                TrussEdgeInfo(src=int(u), dst=int(v), trussness=int(tr))
                for (u, v, tr) in edges
            ],
        )

    def greedy_coloring(
        self,
        engine: EngineName | None = None,
    ) -> ColoringOutput:
        """Welsh-Powell greedy vertex coloring (heuristic upper bound `num_colors >= chi(G)`)."""
        num_colors, colors = self._graph.greedy_coloring(engine)
        return ColoringOutput(
            num_colors=int(num_colors),
            colors=list(colors),
        )

    def link_prediction(
        self,
        pairs: Sequence[tuple[int, int]],
        metric: LinkPredictionMetricName = "adamic_adar",
        engine: EngineName | None = None,
    ) -> list[float]:
        norm_pairs = [(int(u), int(v)) for (u, v) in pairs]
        return self._graph.link_prediction(norm_pairs, metric, engine)

    def max_weight_matching(
        self,
        max_cardinality: bool = False,
        engine: EngineName | None = None,
    ) -> MatchingOutput:
        total_w, pairs = self._graph.max_weight_matching(max_cardinality, engine)
        return MatchingOutput(
            total_weight=float(total_w),
            pairs=[(int(u), int(v), float(w)) for (u, v, w) in pairs],
        )

    def steiner_tree(
        self,
        terminals: Sequence[int],
        engine: EngineName | None = None,
    ) -> list[tuple[int, int, float]]:
        """Kou-Markowsky-Berman `2(1 - 1/|L|)`-approximation Steiner Tree over `terminals`
        (general graph Steiner Tree is NP-hard; returns a bounded-ratio approximate tree)."""
        norm_terms = [int(t) for t in terminals]
        raw = self._graph.steiner_tree(norm_terms, engine)
        return [(int(u), int(v), float(w)) for (u, v, w) in raw]
