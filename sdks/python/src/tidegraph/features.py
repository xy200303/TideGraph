"""Sparse `FeatureSet` and dense `VectorSet` graph-construction handles (`build_*`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from tidegraph.graph import Graph

if TYPE_CHECKING:
    from tidegraph._engine import EngineName
    from tidegraph._native import NativeFeatureSet, NativeVectorSet


class FeatureSet:
    """Rarity-ordered sparse node-feature dataset handle."""

    def __init__(self, native_features: NativeFeatureSet) -> None:
        self._features = native_features

    @property
    def num_nodes(self) -> int:
        return int(self._features.num_nodes)

    @property
    def native_handle(self) -> NativeFeatureSet:
        return self._features

    @property
    def num_features(self) -> int:
        return int(self._features.num_features)

    @property
    def is_disk_scanned(self) -> bool:
        return bool(self._features.is_disk_scanned)

    def node_names(self) -> list[str] | None:
        names = self._features.node_names()
        return None if names is None else list(names)

    def implicit_ppr(
        self,
        seeds: list[int],
        alpha: float = 0.85,
        max_iters: int = 30,
        tol_l1: float = 1e-6,
        engine: EngineName | None = None,
    ) -> tuple[list[float], list[float]]:
        node_scores, feat_scores = self._features.implicit_ppr(
            seeds,
            alpha,
            max_iters,
            tol_l1,
            engine,
        )
        return list(node_scores), list(feat_scores)

    def build_jaccard(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: EngineName | None = None,
        work_dir: str | None = None,
        *,
        neighbors: Literal["directed", "union", "mutual"] = "directed",
    ) -> Graph:
        """Build a 100% exact Top-K IDF-weighted Jaccard graph via lossless PPJoin pruning."""
        return Graph(
            self._features.build_jaccard(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                work_dir=work_dir,
                neighbors=neighbors,
                return_disk_scanned=return_disk_scanned,
                engine=engine,
            )
        )

    def build_minhash(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: EngineName | None = None,
        work_dir: str | None = None,
        *,
        neighbors: Literal["directed", "union", "mutual"] = "directed",
    ) -> Graph:
        """Build an approximate Top-K Jaccard graph using fixed 64-byte DOPH MinHash sketches."""
        return Graph(
            self._features.build_minhash(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                work_dir=work_dir,
                neighbors=neighbors,
                return_disk_scanned=return_disk_scanned,
                engine=engine,
            )
        )


class VectorSet:
    """L2-normalized dense embedding dataset handle (`load_vectors`)."""

    def __init__(self, native_vectors: NativeVectorSet) -> None:
        self._vectors = native_vectors

    @property
    def num_nodes(self) -> int:
        return int(self._vectors.num_nodes)

    @property
    def native_handle(self) -> NativeVectorSet:
        return self._vectors

    @property
    def dim(self) -> int:
        return int(self._vectors.dim)

    def build_cosine_knn(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.45,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        precision: Literal["f32", "f16"] = "f32",
        engine: EngineName | None = None,
        work_dir: str | None = None,
        *,
        neighbors: Literal["directed", "union", "mutual"] = "directed",
    ) -> Graph:
        """Build a Top-K Cosine KNN graph (`precision='f32'` exact tiled scan;
        `precision='f16'` half-precision quantized approximation)."""
        return Graph(
            self._vectors.build_cosine_knn(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                work_dir=work_dir,
                neighbors=neighbors,
                return_disk_scanned=return_disk_scanned,
                precision=precision,
                engine=engine,
            )
        )
