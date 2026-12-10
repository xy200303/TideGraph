"""TideGraph Python SDK: thin declarative wrapper over the Rust native engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from types import TracebackType

__all__ = [
    "BipartiteSet",
    "Context",
    "SimGraph",
]

DeviceName = Literal["auto", "cpu", "cpu_simd", "cpu_roaring", "gpu"]
JoinMode = Literal["exact", "approx"]


def _load_native() -> Any:
    try:
        from tidegraph import _native
    except ImportError as exc:
        msg = "TideGraph native Rust extension is not built; run `maturin develop --release` in sdks/python"
        raise RuntimeError(msg) from exc
    return _native


class SimGraph:
    """CSR similarity graph handle returned by TideGraph construction or GraphAr loading."""

    def __init__(self, native_ctx: Any, native_graph: Any) -> None:
        self._ctx = native_ctx
        self._graph = native_graph

    @property
    def num_nodes(self) -> int:
        return int(self._graph.num_nodes)

    @property
    def num_edges(self) -> int:
        return int(self._graph.num_edges)

    def compute_leiden(self, resolution: float = 1.0) -> tuple[list[int], float]:
        """Run multi-level Leiden community detection returning `(labels, modularity)`."""
        labels, modularity = self._ctx.compute_leiden(self._graph, resolution)
        return list(labels), float(modularity)

    def save_graphar(self, root_dir: str, chunk_nodes: int = 250_000) -> None:
        """Persist CSR topology as Snappy-compressed Apache GraphAr Parquet chunks."""
        self._graph.save_graphar(root_dir, chunk_nodes)

    def to_csv(self, csv_path: str, max_edges: int = 1_000) -> None:
        """Export up to `max_edges` highest-similarity edges to a CSV report."""
        self._graph.to_csv(csv_path, max_edges)


class BipartiteSet:
    """Rarity-ordered bipartite entity set handle (e.g. patents mapped to genes/targets)."""

    def __init__(self, native_ctx: Any, native_bi: Any) -> None:
        self._ctx = native_ctx
        self._bi = native_bi

    @property
    def num_nodes(self) -> int:
        return int(self._bi.num_nodes)

    @property
    def num_entities(self) -> int:
        return int(self._bi.num_entities)

    def build_jaccard_graph(
        self,
        top_k: int = 50,
        threshold_tau: float = 0.3,
        mode: JoinMode = "exact",
        save_path: str | None = None,
    ) -> SimGraph:
        """Build a Top-K Jaccard similarity graph via Ping-Pong double-buffered tile streaming."""
        native_g = self._ctx.build_jaccard_graph(
            self._bi,
            top_k=top_k,
            threshold_tau=threshold_tau,
            mode=mode,
            save_path=save_path,
        )
        return SimGraph(self._ctx, native_g)

    def compute_implicit_ppr(
        self,
        seed_nodes: list[int],
        alpha: float = 0.85,
        max_iters: int = 30,
        tol_l1: float = 1e-6,
    ) -> tuple[list[float], list[float]]:
        """Run projection-free Personalized PageRank returning `(node_scores, entity_scores)`."""
        node_scores, entity_scores = self._ctx.compute_implicit_ppr(
            self._bi,
            seed_nodes,
            alpha,
            max_iters,
            tol_l1,
        )
        return list(node_scores), list(entity_scores)


class Context:
    """Execution context managing hardware backend selection, out-of-core cache, and rate limits."""

    def __init__(
        self,
        device: DeviceName = "auto",
        tile_nodes: int = 250_000,
        max_net_bw_bps: int = 150 * 1024 * 1024,
        work_dir: str | None = None,
    ) -> None:
        native = _load_native()
        self._ctx = native.NativeContext(
            device=device,
            tile_nodes=tile_nodes,
            max_net_bw_bps=max_net_bw_bps,
            work_dir=work_dir,
        )

    def __enter__(self) -> Context:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return None

    def encode_string_sets(
        self,
        node_names: list[str],
        entity_sets: list[list[str]],
        weighted_idf: bool = True,
    ) -> BipartiteSet:
        """Rarity-encode in-memory node entity lists into a `BipartiteSet`."""
        bi = self._ctx.encode_string_sets(node_names, entity_sets, weighted_idf)
        return BipartiteSet(self._ctx, bi)

    def load_entity_sets(
        self,
        source: str,
        node_col: str,
        entities_col: str,
        weighted_idf: bool = True,
    ) -> BipartiteSet:
        """Load and rarity-encode a Parquet dataset (`node_col`, `entities_col`)."""
        bi = self._ctx.load_entity_sets(source, node_col, entities_col, weighted_idf)
        return BipartiteSet(self._ctx, bi)

    def load_graphar(self, root_dir: str) -> SimGraph:
        """Load a persisted `SimGraph` from an Apache GraphAr directory."""
        return SimGraph(self._ctx, self._ctx.load_graphar(root_dir))

    def load_edges_csv(
        self,
        csv_path: str,
        has_header: bool = True,
        delimiter: str = ",",
        directed: bool = False,
    ) -> SimGraph:
        """Load any small, medium, or large graph directly from a CSV edge list (`src,dst[,weight]`)."""
        return SimGraph(
            self._ctx,
            self._ctx.load_edges_csv(csv_path, has_header, delimiter, directed),
        )

    def build_graph_from_edges(
        self,
        edges: list[tuple[int, int, float]],
        directed: bool = False,
        num_nodes: int | None = None,
    ) -> SimGraph:
        """Construct a `SimGraph` directly from an in-memory `(src, dst, weight)` edge list."""
        return SimGraph(
            self._ctx,
            self._ctx.build_graph_from_edges(edges, directed, num_nodes),
        )

    def load_entity_sets_csv(
        self,
        csv_path: str,
        has_header: bool = True,
        delimiter: str = ",",
        item_sep: str = "|",
        weighted_idf: bool = True,
    ) -> BipartiteSet:
        """Load sparse node-feature sets from a 2-column CSV (`node_id,f1|f2|f3`) for co-occurrence mining."""
        bi = self._ctx.load_entity_sets_csv(csv_path, has_header, delimiter, item_sep, weighted_idf)
        return BipartiteSet(self._ctx, bi)
