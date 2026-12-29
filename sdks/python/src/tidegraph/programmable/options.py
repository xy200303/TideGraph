"""Blocking options, propagation outputs, vector argument unpacking, and `ImplicitGraph`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from tidegraph._engine import native
from tidegraph._errors import InvalidArgumentError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tidegraph._native import NativeImplicitGraph
    from tidegraph.graph import Graph

EdgeDirection = Literal["forward", "reverse", "undirected"]
PropagateDir = Literal["out_to_in", "in_to_out", "undirected"]
ReduceKind = Literal["sum", "mean", "max", "min", "prod", "noisy_or"]


@dataclass(frozen=True, slots=True)
class PropagateOutput:
    """Result returned by `Graph.propagate`."""

    states: list[float]
    channels: int
    iterations: int
    residual_l1: float

    def channel_rows(self) -> list[list[float]]:
        """Reshape flat `states` into `[num_nodes][channels]` rows."""
        c = max(self.channels, 1)
        return [self.states[i : i + c] for i in range(0, len(self.states), c)]

def block_all_pairs() -> dict[str, Any]:
    """Evaluate all `N * (N - 1)` pairs in cache-friendly CPU/GPU/Distributed tiles."""
    return {"kind": "all_pairs"}

def block_bucket(col: str) -> dict[str, Any]:
    """Only pair vertices sharing an identical value in `col` (exact hash/category blocking)."""
    return {"kind": "bucket_by", "col": col}

def block_window(col: str, window: float, *, forward_only: bool = True) -> dict[str, Any]:
    """Sort vertices by numeric/timestamp column `col` and pair within sliding `window`."""
    return {
        "kind": "window_by",
        "col": col,
        "window": float(window),
        "forward_only": bool(forward_only),
    }

def block_shared_features(min_shared: int = 1) -> dict[str, Any]:
    """Inverted-index blocking over sparse features (`shared >= min_shared`)."""
    return {"kind": "shared_features", "min_shared": max(int(min_shared), 1)}

def block_lsh(
    num_tables: int = 4,
    bits_per_table: int = 8,
    seed: int = 0x517CC1B727220A95,
) -> dict[str, Any]:
    """Multi-table random hyperplane SimHash LSH blocking over dense embeddings."""
    return {
        "kind": "sim_hash_lsh",
        "num_tables": max(int(num_tables), 1),
        "bits_per_table": max(min(int(bits_per_table), 24), 1),
        "seed": int(seed),
    }

def random_rbf_map(
    out_dim: int = 64,
    gamma: float = 0.5,
    seed: int = 0x9E3779B97F4A7C15,
) -> dict[str, Any]:
    """FAVOR+ positive random RBF feature map specification for `ImplicitGraph`."""
    return {
        "kind": "positive_random_rbf",
        "out_dim": max(int(out_dim), 2),
        "gamma": float(gamma),
        "seed": int(seed),
    }

def unpack_vectors_arg(
    vectors: Any,
    vector_dim: int | None,
) -> tuple[Any, int | None]:
    """Infer `vector_dim` when `vectors` is a 2D `(N, D)` array or `(dim, data)` tuple."""
    from tidegraph.features import VectorSet

    if vectors is None:
        return None, vector_dim
    if isinstance(vectors, VectorSet):
        return vectors.native_handle, vector_dim
    if isinstance(vectors, tuple):
        tup = cast("tuple[Any, ...]", vectors)
        if len(tup) == 2 and isinstance(tup[0], int):
            return tup[1], int(tup[0])
        return tup, vector_dim
    shape_any: Any = getattr(vectors, "shape", None)
    if isinstance(shape_any, tuple):
        sh = cast("tuple[Any, ...]", shape_any)
        if len(sh) == 2:
            inferred_dim = int(sh[1])
            reshape_fn: Any = getattr(vectors, "reshape", None)
            flat: Any = reshape_fn(-1) if callable(reshape_fn) else vectors
            return flat, (vector_dim if vector_dim is not None else inferred_dim)
    return vectors, vector_dim

def mapping_to_dict(m: Any) -> dict[str, Any]:
    typed = cast("Mapping[str, Any]", m)
    return dict(typed)

class ImplicitGraph:
    """Zero-edge factorized virtual operator graph `W_{u->v} = <phi_u, psi_v>` (`W_{uu} = 0`)
    executing exact `O(N * D)` PageRank, PPR, HITS, Eigenvector, Katz, and multi-channel diffusion
    without materializing `O(N^2)` edges."""

    __slots__ = ("_ig",)

    def __init__(
        self,
        query_factors: Any,
        *,
        dim: int | None = None,
        num_nodes: int | None = None,
        key_factors: Any = None,
        feature_map: Literal["identity", "relu_normalized", "shifted_cosine"]
        | Mapping[str, Any] = "identity",
        node_names: list[str] | None = None,
    ) -> None:
        raw_q, eff_dim = unpack_vectors_arg(query_factors, dim)
        if eff_dim is None or eff_dim <= 0:
            raise InvalidArgumentError(
                "ImplicitGraph requires `dim` when `query_factors` is a 1D flat buffer"
            )
        raw_k, _ = unpack_vectors_arg(key_factors, eff_dim)
        if num_nodes is None:
            shape_any: Any = getattr(query_factors, "shape", None)
            if isinstance(shape_any, tuple):
                sh = cast("tuple[Any, ...]", shape_any)
                if len(sh) == 2:
                    num_nodes = int(sh[0])
            if num_nodes is None:
                if isinstance(raw_q, (bytes, bytearray)):
                    num_nodes = (len(raw_q) // 4) // eff_dim
                else:
                    num_nodes = len(raw_q) // eff_dim

        if isinstance(feature_map, str):
            fmap_json = json.dumps({"kind": feature_map})
        else:
            fmap_json = json.dumps(mapping_to_dict(feature_map))

        self._ig: NativeImplicitGraph = native.NativeImplicitGraph(
            int(num_nodes),
            int(eff_dim),
            raw_q,
            raw_k,
            fmap_json,
            node_names,
        )

    @property
    def num_nodes(self) -> int:
        return int(self._ig.num_nodes)

    @property
    def raw_dim(self) -> int:
        return int(self._ig.raw_dim)

    @property
    def effective_dim(self) -> int:
        return int(self._ig.effective_dim)

    @property
    def is_symmetric(self) -> bool:
        return bool(self._ig.is_symmetric)

    def out_degrees(self) -> list[float]:
        return list(self._ig.out_degrees())

    def in_degrees(self) -> list[float]:
        return list(self._ig.in_degrees())

    def spmv_forward(self, x: Sequence[float] | Any) -> list[float]:
        return list(self._ig.spmv_forward(x))

    def spmv_transpose(self, x: Sequence[float] | Any) -> list[float]:
        return list(self._ig.spmv_transpose(x))

    def pagerank(
        self,
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]:
        return list(self._ig.pagerank(alpha, max_iters, tol_l1))

    def ppr(
        self,
        seeds: Sequence[int],
        alpha: float = 0.85,
        max_iters: int = 50,
        tol_l1: float = 1e-6,
    ) -> list[float]:
        return list(self._ig.ppr([int(s) for s in seeds], alpha, max_iters, tol_l1))

    def hits(self, max_iters: int = 50, tol: float = 1e-6) -> tuple[list[float], list[float]]:
        h, a = self._ig.hits(max_iters, tol)
        return list(h), list(a)

    def eigenvector_centrality(self, max_iters: int = 100, tol: float = 1e-6) -> list[float]:
        return list(self._ig.eigenvector_centrality(max_iters, tol))

    def katz_centrality(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        max_iters: int = 100,
        tol: float = 1e-6,
    ) -> list[float]:
        return list(self._ig.katz_centrality(alpha, beta, max_iters, tol))

    def diffuse(
        self,
        signal: Sequence[float] | Any,
        *,
        channels: int | None = None,
        alpha: float = 0.5,
        steps: int = 3,
    ) -> list[float]:
        raw_sig, inferred_c = unpack_vectors_arg(signal, channels)
        eff_c = inferred_c if inferred_c is not None else (channels or 1)
        return list(self._ig.diffuse(raw_sig, max(int(eff_c), 1), alpha, steps))

    def materialize_topk(self, top_k: int = 16, threshold_tau: float = 0.0) -> Graph:
        from tidegraph.graph import Graph

        return Graph(self._ig.materialize_topk(top_k, threshold_tau))
