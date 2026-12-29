"""Compiled kernel wrappers, decorators, and `build_edges`."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tidegraph._engine import native
from tidegraph._errors import InvalidArgumentError
from tidegraph.programmable.ast_compiler import KernelAstCompiler
from tidegraph.programmable.options import (
    PropagateOutput,
    mapping_to_dict,
    unpack_vectors_arg,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tidegraph._engine import EngineName
    from tidegraph._native import NativeGraph
    from tidegraph.features import FeatureSet, VectorSet
    from tidegraph.graph import Graph
    from tidegraph.programmable.options import EdgeDirection, PropagateDir, ReduceKind


@dataclass(slots=True)
class CompiledEdgeKernel:
    """Compiled AST wrapper produced by `@tg.edge_kernel`."""

    fn: Callable[..., Any]
    where_expr: dict[str, Any] | None
    weight_expr: dict[str, Any]
    edge_attrs: list[tuple[str, dict[str, Any]]]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def to_spec_dict(
        self,
        *,
        top_k: int = 32,
        threshold_tau: float = 0.0,
        direction: EdgeDirection = "forward",
        blocking: str | Mapping[str, Any] = "all_pairs",
        tile_nodes: int = 2048,
    ) -> dict[str, Any]:
        block_obj: dict[str, Any]
        if isinstance(blocking, str):
            if blocking != "all_pairs":
                raise InvalidArgumentError(
                    f"unknown blocking string {blocking!r}; use 'all_pairs' or tg.block_*() helpers"
                )
            block_obj = {"kind": "all_pairs"}
        else:
            block_obj = dict(blocking)
        return {
            "blocking": block_obj,
            "where_expr": self.where_expr,
            "ir_version": 1,
            "weight_expr": self.weight_expr,
            "edge_attrs": [[name, expr] for name, expr in self.edge_attrs],
            "direction": direction,
            "top_k": max(int(top_k), 0),
            "threshold_tau": float(threshold_tau),
            "tile_nodes": max(int(tile_nodes), 1),
        }


@dataclass(slots=True)
class CompiledScalarKernel:
    """Compiled AST wrapper produced by `@tg.message_kernel` or `@tg.update_kernel`."""

    fn: Callable[..., Any]
    expr: dict[str, Any]
    where_expr: dict[str, Any] | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


def edge_kernel(fn: Callable[..., Any]) -> CompiledEdgeKernel:
    """Compile a Python `(u, v)` or `(u, v, e)` function into TideGraph's Kernel IR."""
    compiler = KernelAstCompiler(fn, "edge")
    where_ir, weight_ir, attrs = compiler.compile_stmts(compiler.fdef.body)
    return CompiledEdgeKernel(
        fn=fn,
        where_expr=where_ir,
        weight_expr=weight_ir,
        edge_attrs=attrs,
    )


def message_kernel(fn: Callable[..., Any]) -> CompiledScalarKernel:
    """Compile a Python `(u, v[, e[, iter]])` message function for `Graph.propagate`."""
    compiler = KernelAstCompiler(fn, "message")
    where_ir, msg_ir, _ = compiler.compile_stmts(compiler.fdef.body)
    return CompiledScalarKernel(fn=fn, expr=msg_ir, where_expr=where_ir)


def update_kernel(fn: Callable[..., Any]) -> CompiledScalarKernel:
    """Compile a Python `(v, agg[, has_msg[, iter]])` update function for `Graph.propagate`."""
    compiler = KernelAstCompiler(fn, "update")
    _, upd_ir, _ = compiler.compile_stmts(compiler.fdef.body)
    return CompiledScalarKernel(fn=fn, expr=upd_ir, where_expr=None)


def build_edges(
    kernel: CompiledEdgeKernel | Callable[..., Any] | Mapping[str, Any] | str,
    *,
    nodes: Any = None,
    node_name_col: str | None = None,
    vectors: VectorSet | Any = None,
    vector_dim: int | None = None,
    sparse_features: FeatureSet | None = None,
    num_nodes: int | None = None,
    top_k: int = 32,
    threshold_tau: float = 0.0,
    direction: EdgeDirection = "forward",
    blocking: str | Mapping[str, Any] = "all_pairs",
    tile_nodes: int = 2048,
    engine: EngineName | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    work_dir: str | os.PathLike[str] | None = None,
) -> Graph:
    """Construct a `Graph` from multi-modal node features using a compiled `@tg.edge_kernel`
    across CPU Rayon, physical GPU runtime WGSL shaders, or distributed clusters.

    Set out_dir to a new directory to stream directed Top-K rows into GraphAr
    and return a disk-backed graph. Optional work_dir holds resumable tiles.
    The node feature table is held in memory for the duration of the build.
    """
    from tidegraph.graph import Graph

    if isinstance(kernel, str):
        spec_json = kernel
    elif isinstance(kernel, Mapping):
        spec_json = json.dumps(mapping_to_dict(kernel))
    else:
        compiled = kernel if isinstance(kernel, CompiledEdgeKernel) else edge_kernel(kernel)
        spec_dict = compiled.to_spec_dict(
            top_k=top_k,
            threshold_tau=threshold_tau,
            direction=direction,
            blocking=blocking,
            tile_nodes=tile_nodes,
        )
        spec_json = json.dumps(spec_dict)

    raw_vecs, eff_dim = unpack_vectors_arg(vectors, vector_dim)
    raw_fs = sparse_features.native_handle if sparse_features is not None else None
    native_g = native.py_build_from_kernel(
        spec_json,
        nodes,
        node_name_col,
        raw_vecs,
        eff_dim,
        raw_fs,
        num_nodes,
        engine,
        None if out_dir is None else os.fspath(out_dir),
        None if work_dir is None else os.fspath(work_dir),
    )
    return Graph(native_g)


def encode_map_edges_spec(
    kernel: CompiledEdgeKernel | Callable[..., Any] | Mapping[str, Any] | str,
    *,
    top_k: int,
    threshold_tau: float,
    direction: EdgeDirection,
) -> str:
    if isinstance(kernel, str):
        return kernel
    if isinstance(kernel, Mapping):
        return json.dumps(mapping_to_dict(kernel))
    compiled = kernel if isinstance(kernel, CompiledEdgeKernel) else edge_kernel(kernel)
    return json.dumps(
        compiled.to_spec_dict(top_k=top_k, threshold_tau=threshold_tau, direction=direction)
    )


def run_propagate_kernel(
    native_graph: NativeGraph,
    init_state: Sequence[float] | Any,
    *,
    message: CompiledScalarKernel | Callable[..., Any] | Mapping[str, Any],
    reduce: ReduceKind,
    update: CompiledScalarKernel | Callable[..., Any] | Mapping[str, Any] | None,
    active: CompiledScalarKernel | Callable[..., Any] | Mapping[str, Any] | None,
    direction: PropagateDir,
    channels: int | None,
    nodes: Any,
    node_name_col: str | None,
    vectors: VectorSet | Any,
    vector_dim: int | None,
    sparse_features: FeatureSet | None,
    max_iters: int,
    tol_l1: float,
    engine: EngineName | None,
) -> PropagateOutput:
    raw_init, inferred_c = unpack_vectors_arg(init_state, channels)
    eff_channels = max(int(inferred_c if inferred_c is not None else (channels or 1)), 1)
    active_expr: dict[str, Any] | None = None
    if isinstance(message, Mapping):
        msg_expr: dict[str, Any] = mapping_to_dict(message)
    else:
        cm = message if isinstance(message, CompiledScalarKernel) else message_kernel(message)
        msg_expr = cm.expr
        if cm.where_expr is not None:
            active_expr = cm.where_expr
    if active is not None:
        if isinstance(active, Mapping):
            act_ir: dict[str, Any] = mapping_to_dict(active)
        else:
            ca = active if isinstance(active, CompiledScalarKernel) else message_kernel(active)
            act_ir = ca.expr
        active_expr = (
            act_ir
            if active_expr is None
            else {"op": "binary", "func": "and", "lhs": active_expr, "rhs": act_ir}
        )
    if update is None:
        upd_expr: dict[str, Any] = {"op": "agg"}
    elif isinstance(update, Mapping):
        upd_expr = mapping_to_dict(update)
    else:
        cu = update if isinstance(update, CompiledScalarKernel) else update_kernel(update)
        upd_expr = cu.expr
    empty_init: list[float] = []
    spec_dict: dict[str, Any] = {
        "channels": eff_channels,
        "init_state": empty_init,
        "direction": direction,
        "active_expr": active_expr,
        "ir_version": 1,
        "message_expr": msg_expr,
        "reduce_op": reduce,
        "update_expr": upd_expr,
        "max_iters": max(int(max_iters), 1),
        "tol_l1": float(tol_l1),
    }
    raw_vecs, eff_dim = unpack_vectors_arg(vectors, vector_dim)
    raw_fs = sparse_features.native_handle if sparse_features is not None else None
    states, out_c, iters, res = native_graph.propagate_kernel(
        json.dumps(spec_dict),
        raw_init,
        eff_channels,
        nodes,
        node_name_col,
        raw_vecs,
        eff_dim,
        raw_fs,
        engine,
    )
    return PropagateOutput(
        states=list(states),
        channels=int(out_c),
        iterations=int(iters),
        residual_l1=float(res),
    )
