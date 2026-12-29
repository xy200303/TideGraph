"""Pluggable GraphScope analytical engine adapter for TideGraph's `BackendRegistry`."""

from __future__ import annotations

import importlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from tidegraph._engine import BackendRegistration, register_backend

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
    return importlib.import_module("graphscope")


def _try_import_optional(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        return None


def _decode_in_memory_edges(
    info: dict[str, Any],
    *,
    num_nodes: int,
    directed: bool,
) -> tuple[list[int], list[int], list[float]]:
    indptr_view = memoryview(cast("bytes", info["indptr"])).cast("q")
    indices_view = memoryview(cast("bytes", info["indices"])).cast("I")
    weights_view = memoryview(cast("bytes", info["weights"])).cast("f")

    srcs: list[int] = []
    dsts: list[int] = []
    wts: list[float] = []
    for u in range(num_nodes):
        start = int(indptr_view[u])
        end = int(indptr_view[u + 1])
        for pos in range(start, end):
            v = int(indices_view[pos])
            if not directed and u > v:
                continue
            srcs.append(u)
            dsts.append(v)
            wts.append(float(weights_view[pos]))
    return srcs, dsts, wts


def _decode_disk_scanned_edges(
    info: dict[str, Any],
    *,
    num_nodes: int,
    directed: bool,
) -> tuple[list[int], list[int], list[float]]:
    root_dir = Path(str(info["root_dir"]))
    is_gar = bool(info.get("is_graphar", True))
    pq = _try_import_optional("pyarrow.parquet")

    # Fast binary GraphAr Parquet chunk ingestion when `pyarrow` is installed:
    if is_gar and pq is not None:
        offset_dir = root_dir / "edge" / "node_sim_node" / "ordered_by_source" / "offset"
        adj_dir = root_dir / "edge" / "node_sim_node" / "ordered_by_source" / "adj_list"
        srcs: list[int] = []
        dsts: list[int] = []
        wts: list[float] = []
        base_u = 0
        chunk_idx = 0
        while True:
            off_file = offset_dir / f"chunk{chunk_idx}.parquet"
            adj_file = adj_dir / f"chunk{chunk_idx}.parquet"
            if not off_file.exists() or not adj_file.exists():
                break
            off_tbl: Any = pq.read_table(str(off_file), columns=["offset"])
            adj_tbl: Any = pq.read_table(str(adj_file), columns=["destination", "weight"])
            offsets: list[Any] = list(off_tbl.column("offset").to_pylist())
            chunk_dsts: list[Any] = list(adj_tbl.column("destination").to_pylist())
            chunk_wts: list[Any] = list(adj_tbl.column("weight").to_pylist())
            local_n = max(0, len(offsets) - 1)
            for local_u in range(local_n):
                u = base_u + local_u
                s = int(offsets[local_u])
                e = int(offsets[local_u + 1])
                for pos in range(s, e):
                    v = int(chunk_dsts[pos])
                    if not directed and u > v:
                        continue
                    srcs.append(u)
                    dsts.append(v)
                    wts.append(float(chunk_wts[pos]))
            base_u += local_n
            chunk_idx += 1
        return srcs, dsts, wts

    # Binary fallback via Rust chunk reader (`import_graphar` / `import_ipc`) without temporary CSV:
    from tidegraph.io import import_graphar, import_ipc

    loader = import_graphar if is_gar else import_ipc
    scanned = loader(str(root_dir), mode="lazy")
    srcs = []
    dsts = []
    wts = []
    for u in range(num_nodes):
        nbrs, edge_w = scanned.neighbors(u)
        for v, w in zip(nbrs, edge_w, strict=True):
            if not directed and u > v:
                continue
            srcs.append(u)
            dsts.append(int(v))
            wts.append(float(w))
    return srcs, dsts, wts


class GraphScopeBackend:
    """Adapter bridging TideGraph `Graph` handles to a live `graphscope.Session`."""

    registration: BackendRegistration | None = None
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

        if mode == "in_memory":
            srcs, dsts, wts = _decode_in_memory_edges(
                info,
                num_nodes=num_nodes,
                directed=directed,
            )
        else:
            srcs, dsts, wts = _decode_disk_scanned_edges(
                info,
                num_nodes=num_nodes,
                directed=directed,
            )

        vids = list(range(num_nodes))
        pd = _try_import_optional("pandas")
        pa = _try_import_optional("pyarrow")
        pq = _try_import_optional("pyarrow.parquet")

        # 1. Preferred zero-disk path: pass in-memory `pandas.DataFrame` directly to GraphScope
        #    (`graphscope` ships with `pandas`, avoiding any temporary files or ASCII formatting).
        if pd is not None:
            v_df: Any = pd.DataFrame({"id": vids})
            e_df: Any = pd.DataFrame({"src": srcs, "dst": dsts, "weight": wts})
            g = self._session.g(directed=directed, oid_type="int64")
            g = g.add_vertices(v_df, label="node", vid_field="id")
            g = g.add_edges(
                e_df,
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

        # 2. Binary Parquet staging when `pyarrow` is installed without `pandas`:
        if pa is not None and pq is not None:
            with tempfile.TemporaryDirectory(prefix="tg_gs_parquet_") as stage_dir:
                stage = Path(stage_dir)
                v_pq = stage / "vertices.parquet"
                e_pq = stage / "edges.parquet"
                v_tbl: Any = pa.table({"id": pa.array(vids, type=pa.int64())})
                e_tbl: Any = pa.table(
                    {
                        "src": pa.array(srcs, type=pa.int64()),
                        "dst": pa.array(dsts, type=pa.int64()),
                        "weight": pa.array(wts, type=pa.float32()),
                    }
                )
                pq.write_table(v_tbl, str(v_pq), compression="snappy")
                pq.write_table(e_tbl, str(e_pq), compression="snappy")
                g = self._session.g(directed=directed, oid_type="int64")
                g = g.add_vertices(str(v_pq), label="node", vid_field="id")
                g = g.add_edges(
                    str(e_pq),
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

        # 3. Minimal stdlib-only environment fallback (no `pandas` and no `pyarrow`):
        v_dict: dict[str, Any] = {"id": vids}
        e_dict: dict[str, Any] = {"src": srcs, "dst": dsts, "weight": wts}
        g = self._session.g(directed=directed, oid_type="int64")
        g = g.add_vertices(v_dict, label="node", vid_field="id")
        g = g.add_edges(
            e_dict,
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
    adapter.registration = register_backend(
        name,
        adapter,
        supported_ops=adapter.supported_ops,
        tier="distributed",
    )
    return adapter
