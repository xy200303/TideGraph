"""Pluggable GraphScope analytical engine adapter for TideGraph's `BackendRegistry`."""

from __future__ import annotations

import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from tidegraph._engine import register_backend

if TYPE_CHECKING:
    from collections.abc import Sequence

GRAPHSCOPE_SUPPORTED_OPS: tuple[str, ...] = (
    "pagerank",
    "eigenvector_centrality",
    "katz_centrality",
    "hits",
    "bfs",
    "sssp",
    "wcc",
    "triangles",
    "clustering_coefficient",
    "louvain",
    "k_core",
)


@dataclass
class _PreparedGraphScopeHandle:
    num_nodes: int
    directed: bool
    simple_graph: Any


def _import_graphscope_module() -> Any:
    import importlib

    return importlib.import_module("graphscope")


class GraphScopeBackend:
    """Adapter bridging TideGraph `Graph` handles to a live `graphscope.Session`."""

    supported_ops: tuple[str, ...] = GRAPHSCOPE_SUPPORTED_OPS

    def __init__(self, session: Any, *, gs_module: Any | None = None) -> None:
        self._session = session
        self._gs = gs_module

    def _module(self) -> Any:
        if self._gs is None:
            self._gs = _import_graphscope_module()
        return self._gs

    def check_available(self) -> None:
        if self._session is None:
            msg = "GraphScope session is None"
            raise RuntimeError(msg)
        closed = bool(getattr(self._session, "closed", False))
        if closed:
            msg = "GraphScope session is closed"
            raise RuntimeError(msg)

    def prepare_graph(self, info: dict[str, Any]) -> _PreparedGraphScopeHandle:
        num_nodes = int(info["num_nodes"])
        directed = bool(info["directed"])
        mode = str(info["mode"])

        if hasattr(self._session, "load_tidegraph_info"):
            simple = self._session.load_tidegraph_info(info)
            return _PreparedGraphScopeHandle(
                num_nodes=num_nodes,
                directed=directed,
                simple_graph=simple,
            )

        with tempfile.TemporaryDirectory(prefix="tg_gs_stage_") as stage_dir:
            stage = Path(stage_dir)
            v_csv = stage / "vertices.csv"
            e_csv = stage / "edges.csv"

            with v_csv.open("w", encoding="utf-8") as vf:
                vf.write("id\n")
                for vid in range(num_nodes):
                    vf.write(f"{vid}\n")

            if mode == "in_memory":
                indptr_bytes = cast("bytes", info["indptr"])
                indices_bytes = cast("bytes", info["indices"])
                weights_bytes = cast("bytes", info["weights"])

                indptr = struct.unpack(f"<{num_nodes + 1}q", indptr_bytes)
                num_edges = len(indices_bytes) // 4
                indices = struct.unpack(f"<{num_edges}I", indices_bytes)
                weights = struct.unpack(f"<{num_edges}f", weights_bytes)

                with e_csv.open("w", encoding="utf-8") as ef:
                    ef.write("src,dst,weight\n")
                    for u in range(num_nodes):
                        start = int(indptr[u])
                        end = int(indptr[u + 1])
                        for pos in range(start, end):
                            v = int(indices[pos])
                            if not directed and u > v:
                                continue
                            ef.write(f"{u},{v},{float(weights[pos])}\n")
            else:
                from tidegraph.io import scan_graphar, scan_ipc

                is_gar = bool(info.get("is_graphar", True))
                scanned = (
                    scan_graphar(str(info["root_dir"]))
                    if is_gar
                    else scan_ipc(str(info["root_dir"]))
                )
                scanned.export_csv(str(e_csv), max_edges=max(1, int(info["num_edges"])))

            g = self._session.g(directed=directed, oid_type="int64")
            g = g.add_vertices(str(v_csv), label="node", vid_field="id")
            g = g.add_edges(
                str(e_csv),
                label="sim",
                src_label="node",
                dst_label="node",
                src_field="src",
                dst_field="dst",
            )
            simple = g.project(vertices={"node": []}, edges={"sim": ["weight"]})
            return _PreparedGraphScopeHandle(
                num_nodes=num_nodes,
                directed=directed,
                simple_graph=simple,
            )

    @staticmethod
    def _extract_ordered_f32(ctx: Any, num_nodes: int, default: float = 0.0) -> list[float]:
        if isinstance(ctx, (list, tuple)):
            seq = cast("Sequence[Any]", ctx)
            return [float(x) for x in seq]
        df: Any = ctx.to_dataframe({"node": "v.id", "r": "r"}).sort_values("node")
        nodes: list[Any] = list(df["node"].tolist())
        vals: list[Any] = list(df["r"].tolist())
        out = [default] * num_nodes
        for nid, val in zip(nodes, vals, strict=False):
            idx = int(nid)
            if 0 <= idx < num_nodes:
                out[idx] = float(val)
        return out

    @staticmethod
    def _extract_ordered_u32(ctx: Any, num_nodes: int, default: int = 0) -> list[int]:
        if isinstance(ctx, (list, tuple)):
            seq = cast("Sequence[Any]", ctx)
            return [int(x) for x in seq]
        df: Any = ctx.to_dataframe({"node": "v.id", "r": "r"}).sort_values("node")
        nodes: list[Any] = list(df["node"].tolist())
        vals: list[Any] = list(df["r"].tolist())
        out = [default] * num_nodes
        for nid, val in zip(nodes, vals, strict=False):
            idx = int(nid)
            if 0 <= idx < num_nodes:
                out[idx] = int(val)
        return out

    def pagerank(
        self,
        handle: _PreparedGraphScopeHandle,
        alpha: float,
        max_iters: int,
        _tol_l1: float,
    ) -> list[float]:
        gs = self._module()
        ctx = gs.pagerank(handle.simple_graph, delta=alpha, max_round=max_iters)
        return self._extract_ordered_f32(ctx, handle.num_nodes)

    def eigenvector_centrality(
        self,
        handle: _PreparedGraphScopeHandle,
        max_iters: int,
        tol: float,
    ) -> list[float]:
        gs = self._module()
        ctx = gs.eigenvector_centrality(
            handle.simple_graph,
            tolerance=tol,
            max_round=max_iters,
        )
        return self._extract_ordered_f32(ctx, handle.num_nodes)

    def katz_centrality(
        self,
        handle: _PreparedGraphScopeHandle,
        alpha: float,
        beta: float,
        max_iters: int,
        tol: float,
    ) -> list[float]:
        gs = self._module()
        ctx = gs.katz_centrality(
            handle.simple_graph,
            alpha=alpha,
            beta=beta,
            tolerance=tol,
            max_round=max_iters,
        )
        return self._extract_ordered_f32(ctx, handle.num_nodes)

    def hits(
        self,
        handle: _PreparedGraphScopeHandle,
        max_iters: int,
        tol: float,
    ) -> tuple[list[float], list[float]]:
        gs = self._module()
        ctx: Any = gs.hits(handle.simple_graph, tolerance=tol, max_round=max_iters)
        if isinstance(ctx, tuple):
            pair = cast("tuple[Sequence[Any], Sequence[Any]]", ctx)
            return [float(x) for x in pair[0]], [float(x) for x in pair[1]]
        df: Any = ctx.to_dataframe({"node": "v.id", "hub": "r.hub", "auth": "r.auth"}).sort_values(
            "node"
        )
        nodes: list[Any] = list(df["node"].tolist())
        hub_col: list[Any] = list(df["hub"].tolist())
        auth_col: list[Any] = list(df["auth"].tolist())
        hubs = [0.0] * handle.num_nodes
        auths = [0.0] * handle.num_nodes
        for nid, h, a in zip(nodes, hub_col, auth_col, strict=False):
            idx = int(nid)
            if 0 <= idx < handle.num_nodes:
                hubs[idx] = float(h)
                auths[idx] = float(a)
        return hubs, auths

    def bfs(self, handle: _PreparedGraphScopeHandle, source: int) -> list[int]:
        gs = self._module()
        ctx = gs.bfs(handle.simple_graph, src=int(source))
        raw = self._extract_ordered_u32(ctx, handle.num_nodes, default=0xFFFFFFFF)
        return [0xFFFFFFFF if v < 0 or v >= 0x7FFFFFFF else v for v in raw]

    def sssp(
        self,
        handle: _PreparedGraphScopeHandle,
        source: int,
        _delta: float,
    ) -> list[float]:
        gs = self._module()
        ctx = gs.sssp(handle.simple_graph, src=int(source))
        return self._extract_ordered_f32(ctx, handle.num_nodes, default=float("inf"))

    def wcc(self, handle: _PreparedGraphScopeHandle) -> list[int]:
        gs = self._module()
        ctx = gs.wcc(handle.simple_graph)
        return self._extract_ordered_u32(ctx, handle.num_nodes)

    def k_core(self, handle: _PreparedGraphScopeHandle) -> list[int]:
        gs = self._module()
        ctx = gs.k_core(handle.simple_graph, k=1)
        return self._extract_ordered_u32(ctx, handle.num_nodes)

    def louvain(
        self,
        handle: _PreparedGraphScopeHandle,
        _resolution: float,
    ) -> tuple[list[int], float]:
        gs = self._module()
        ctx: Any = gs.louvain(handle.simple_graph)
        if isinstance(ctx, tuple):
            pair = cast("tuple[Sequence[Any], Any]", ctx)
            return [int(x) for x in pair[0]], float(pair[1])
        return self._extract_ordered_u32(ctx, handle.num_nodes), 0.0

    def clustering_coefficient(self, handle: _PreparedGraphScopeHandle) -> list[float]:
        gs = self._module()
        ctx = gs.clustering(handle.simple_graph)
        return self._extract_ordered_f32(ctx, handle.num_nodes)

    def triangles(
        self,
        handle: _PreparedGraphScopeHandle,
    ) -> tuple[int, list[int], list[float], float, float]:
        gs = self._module()
        tri_ctx = gs.triangles(handle.simple_graph)
        per_node = self._extract_ordered_u32(tri_ctx, handle.num_nodes)
        total = sum(per_node) // 3
        cc = self.clustering_coefficient(handle)
        avg_cc = sum(cc) / len(cc) if cc else 0.0
        return total, per_node, cc, avg_cc, avg_cc


def register_graphscope(
    session: Any | None = None,
    *,
    name: str = "graphscope",
    addr: str | None = None,
    num_workers: int | None = None,
    gs_module: Any | None = None,
) -> GraphScopeBackend:
    """Attach a `graphscope.Session` (or create one from `addr` / `num_workers`) and register it
    into TideGraph's `BackendRegistry` under `name` (default: `'graphscope'`).
    """
    mod = gs_module
    if session is None:
        if mod is None:
            mod = _import_graphscope_module()
        kwargs: dict[str, Any] = {}
        if addr is not None:
            kwargs["addr"] = addr
        if num_workers is not None:
            kwargs["num_workers"] = num_workers
        session = mod.session(**kwargs)

    adapter = GraphScopeBackend(session, gs_module=mod)
    register_backend(
        name,
        adapter,
        supported_ops=adapter.supported_ops,
        tier="distributed",
    )
    return adapter
