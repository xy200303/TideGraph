"""Sparse `FeatureSet` and dense `VectorSet` graph-construction handles (`build_*`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tidegraph._engine import EngineName, RingCluster, split_engine
from tidegraph.graph import Graph

if TYPE_CHECKING:
    from tidegraph._native import NativeFeatureSet, NativeVectorSet


class FeatureSet:
    """Rarity-ordered sparse node-feature dataset handle."""

    def __init__(self, native_features: NativeFeatureSet) -> None:
        self._features = native_features

    @property
    def num_nodes(self) -> int:
        return int(self._features.num_nodes)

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
        engine: EngineName | RingCluster | None = None,
    ) -> Graph:
        eng_str, ring_obj = split_engine(engine)
        return Graph(
            self._features.build_jaccard(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                return_disk_scanned=return_disk_scanned,
                engine=eng_str,
                ring=ring_obj,
            )
        )

    def build_minhash(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.30,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: EngineName | RingCluster | None = None,
    ) -> Graph:
        eng_str, ring_obj = split_engine(engine)
        return Graph(
            self._features.build_minhash(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                return_disk_scanned=return_disk_scanned,
                engine=eng_str,
                ring=ring_obj,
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
    def dim(self) -> int:
        return int(self._vectors.dim)

    def build_cosine_knn(
        self,
        top_k: int = 32,
        threshold_tau: float = 0.45,
        tile_nodes: int = 250_000,
        out_dir: str | None = None,
        return_disk_scanned: bool = False,
        engine: EngineName | None = None,
    ) -> Graph:
        return Graph(
            self._vectors.build_cosine_knn(
                top_k=top_k,
                threshold_tau=threshold_tau,
                tile_nodes=tile_nodes,
                out_dir=out_dir,
                return_disk_scanned=return_disk_scanned,
                engine=engine,
            )
        )
