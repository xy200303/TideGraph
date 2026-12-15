"""Programmable graph construction, runtime CPU/GPU/Distributed Kernel IR transpiler,
zero-edge `ImplicitGraph`, and synchronous generalized-semiring `Graph.propagate`."""

from __future__ import annotations

import ast
import ctypes
import heapq
import inspect
import json
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from tidegraph._engine import native
from tidegraph._errors import InvalidArgumentError

if TYPE_CHECKING:
    from tidegraph._engine import EngineName
    from tidegraph._native import NativeImplicitGraph
    from tidegraph.features import FeatureSet, VectorSet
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


# ---------------------------------------------------------------------------
# Intrinsic stubs (Provide IDE autocompletion & type-checking inside @edge_kernel)
# ---------------------------------------------------------------------------


def no_edge() -> None:
    """Sentinel inside `@edge_kernel` indicating that pair `(u, v)` emits no edge."""
    return None


def edge(weight: float, **attrs: float) -> float:
    """Sentinel inside `@edge_kernel` emitting weight plus named Arrow `f32` edge attributes."""
    _ = attrs
    return weight


def cosine(u: Any, v: Any) -> float:
    """Cosine similarity between dense embeddings of `u` and `v`."""
    _ = (u, v)
    return 0.0


def dot(u: Any, v: Any) -> float:
    """Unnormalized inner product `<x_u, x_v>`."""
    _ = (u, v)
    return 0.0


def l2(u: Any, v: Any) -> float:
    """Euclidean distance `||x_u - x_v||_2`."""
    _ = (u, v)
    return 0.0


def l1(u: Any, v: Any) -> float:
    """Manhattan distance `||x_u - x_v||_1`."""
    _ = (u, v)
    return 0.0


def rbf(u: Any, v: Any, gamma: float = 1.0) -> float:
    """Gaussian RBF similarity `exp(-gamma * ||x_u - x_v||_2^2)`."""
    _ = (u, v, gamma)
    return 0.0


def jaccard(u: Any, v: Any) -> float:
    """Exact IDF-weighted (or unweighted) Jaccard similarity on sparse feature sets."""
    _ = (u, v)
    return 0.0


def overlap(u: Any, v: Any) -> float:
    """Szymkiewicz-Simpson overlap similarity on sparse feature sets."""
    _ = (u, v)
    return 0.0


def dice(u: Any, v: Any) -> float:
    """Sorensen-Dice similarity on sparse feature sets."""
    _ = (u, v)
    return 0.0


def tversky(u: Any, v: Any, alpha: float = 0.5, beta: float = 0.5) -> float:
    """Asymmetric Tversky similarity on sparse feature sets."""
    _ = (u, v, alpha, beta)
    return 0.0


def shared_features(u: Any, v: Any) -> float:
    """Intersection weight / shared feature count on sparse feature sets."""
    _ = (u, v)
    return 0.0


def haversine(u: Any, v: Any, lat_col: str = "lat", lon_col: str = "lon") -> float:
    """Great-circle Haversine distance in km between `(u.<lat_col>, u.<lon_col>)` and `v`."""
    _ = (u, v, lat_col, lon_col)
    return 0.0


def sigmoid(x: float) -> float:
    """Logistic sigmoid `1 / (1 + exp(-x))`."""
    return x


def relu(x: float) -> float:
    """Rectified linear unit `max(x, 0.0)`."""
    return x


def clamp(val: float, lo: float, hi: float) -> float:
    """Clamp `val` into `[lo, hi]`."""
    return min(max(val, lo), hi)


# ---------------------------------------------------------------------------
# Candidate Blocking Helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pure-Stdlib Python AST -> TideGraph KernelExpr JSON Compiler
# ---------------------------------------------------------------------------

_UNARY_FUNCS: dict[str, str] = {
    "abs": "abs",
    "fabs": "abs",
    "sqrt": "sqrt",
    "exp": "exp",
    "log": "ln",
    "ln": "ln",
    "log1p": "log1p",
    "sigmoid": "sigmoid",
    "tanh": "tanh",
    "relu": "relu",
    "sin": "sin",
    "cos": "cos",
    "floor": "floor",
    "ceil": "ceil",
    "recip": "recip",
}

_CMP_MAP: dict[type[ast.cmpop], str] = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}

_BIN_MAP: dict[type[ast.operator], str] = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Pow: "pow",
    ast.Mod: "mod",
}


def _const_expr(val: float | int | bool) -> dict[str, Any]:
    return {"op": "const", "val": float(1.0 if val is True else (0.0 if val is False else val))}


def _bin_expr(func: str, lhs: dict[str, Any], rhs: dict[str, Any]) -> dict[str, Any]:
    return {"op": "binary", "func": func, "lhs": lhs, "rhs": rhs}


def _unary_expr(func: str, arg: dict[str, Any]) -> dict[str, Any]:
    return {"op": "unary", "func": func, "arg": arg}


def _select_expr(
    cond: dict[str, Any],
    then_e: dict[str, Any],
    else_e: dict[str, Any],
) -> dict[str, Any]:
    return {"op": "select", "cond": cond, "then_expr": then_e, "else_expr": else_e}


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


class _KernelAstCompiler:
    def __init__(
        self,
        fn: Callable[..., Any],
        mode: Literal["edge", "message", "update"],
    ) -> None:
        self.fn = fn
        self.mode = mode
        self.outer_vars: dict[str, float] = {}
        self._collect_outer_constants(fn)

        try:
            src = textwrap.dedent(inspect.getsource(fn))
        except OSError as exc:
            raise InvalidArgumentError(
                f"cannot inspect Python source for @{mode}_kernel {fn.__name__!r}; "
                "define the function in a .py file or pass a raw JSON/dict spec"
            ) from exc

        tree = ast.parse(src)
        func_defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if not func_defs:
            raise InvalidArgumentError(f"expected `def` function for @{mode}_kernel")
        self.fdef = func_defs[0]
        args = [a.arg for a in self.fdef.args.args]

        self.u_param: str | None = None
        self.v_param: str | None = None
        self.e_param: str | None = None
        self.agg_param: str | None = None
        self.has_msg_param: str | None = None
        self.iter_param: str | None = None

        if mode == "edge":
            if len(args) not in (2, 3):
                raise InvalidArgumentError(
                    f"@edge_kernel function `{self.fdef.name}` must take (u, v) or (u, v, e)"
                )
            self.u_param, self.v_param = args[0], args[1]
            if len(args) == 3:
                self.e_param = args[2]
        elif mode == "message":
            if len(args) not in (2, 3, 4):
                raise InvalidArgumentError(
                    f"@message_kernel function `{self.fdef.name}` must take (u, v[, e[, iter]])"
                )
            self.u_param, self.v_param = args[0], args[1]
            if len(args) >= 3:
                self.e_param = args[2]
            if len(args) == 4:
                self.iter_param = args[3]
        else:
            if not (2 <= len(args) <= 4):
                raise InvalidArgumentError(
                    f"@update_kernel `{self.fdef.name}` must take (v, agg[, has_msg[, iter]])"
                )
            self.v_param, self.agg_param = args[0], args[1]
            if len(args) >= 3:
                self.has_msg_param = args[2]
            if len(args) == 4:
                self.iter_param = args[3]

        self.local_slots: dict[str, int] = {}

    def _collect_outer_constants(self, fn: Callable[..., Any]) -> None:
        globs = getattr(fn, "__globals__", {}) or {}
        for k, v in globs.items():
            if isinstance(v, (int, float, bool)):
                self.outer_vars[k] = float(v)
        closure = getattr(fn, "__closure__", None)
        code = getattr(fn, "__code__", None)
        if closure and code:
            for name, cell in zip(code.co_freevars, closure, strict=False):
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(val, (int, float, bool)):
                    self.outer_vars[name] = float(val)

    def _alloc_slot(self, name: str) -> int:
        if name in self.local_slots:
            return self.local_slots[name]
        if len(self.local_slots) >= 16:
            raise InvalidArgumentError(
                f"kernel `{self.fdef.name}` uses more than 16 local variables"
            )
        slot = len(self.local_slots)
        self.local_slots[name] = slot
        return slot

    def _eval_static_num(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return float(node.value)
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
        ):
            return -float(node.operand.value)
        if isinstance(node, ast.Name) and node.id in self.outer_vars:
            return self.outer_vars[node.id]
        raise InvalidArgumentError(
            f"expected static numeric literal argument in `{self.fdef.name}`, got {ast.dump(node)}"
        )

    def _eval_static_str(self, node: ast.AST) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        raise InvalidArgumentError(
            f"expected string literal column name in `{self.fdef.name}`, got {ast.dump(node)}"
        )

    def _side_of(self, name: str) -> str | None:
        if name == self.u_param:
            return "u"
        if name == self.v_param:
            return "v"
        return None

    def compile_expr(self, node: ast.AST) -> dict[str, Any]:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return _const_expr(node.value)
            raise InvalidArgumentError(f"unsupported literal {node.value!r} in kernel expression")

        if isinstance(node, ast.Name):
            ident = node.id
            if ident in self.local_slots:
                return {"op": "local", "slot": self.local_slots[ident]}
            if ident == self.agg_param or (self.mode == "update" and ident == "agg"):
                return {"op": "agg"}
            if ident == self.has_msg_param or (self.mode == "update" and ident == "has_msg"):
                return {"op": "has_msg"}
            if ident == self.iter_param or ident == "iter_step":
                return {"op": "iter"}
            if ident in self.outer_vars:
                return _const_expr(self.outer_vars[ident])
            raise InvalidArgumentError(f"unknown identifier `{ident}` in `{self.fdef.name}`")

        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                side = self._side_of(node.value.id)
                attr = node.attr
                if side is not None:
                    if attr == "state":
                        return {"op": "current_state", "side": side}
                    if attr == "init":
                        if side != "v":
                            raise InvalidArgumentError("only `v.init` is supported in update_expr")
                        return {"op": "init_state_v"}
                    if attr in ("out_deg", "out_degree"):
                        return {"op": "out_degree", "side": side}
                    if attr in ("in_deg", "in_degree"):
                        return {"op": "in_degree", "side": side}
                    if attr in ("out_weight_sum", "out_wsum"):
                        return {"op": "out_weight_sum", "side": side}
                    return {"op": "node_attr", "side": side, "col": attr}
                if node.value.id == self.e_param or node.value.id == "e":
                    if attr == "weight":
                        return {"op": "edge_weight"}
                    if attr in ("ts_ms", "timestamp_ms"):
                        return {"op": "edge_timestamp"}
                    return {"op": "edge_attr", "col": attr}
            raise InvalidArgumentError(f"unsupported attribute access `{ast.unparse(node)}`")

        if isinstance(node, ast.Subscript):
            # Support `u["col"]`, `e["col"]`, `u.vec[k]`, `u.state[c]`:
            if isinstance(node.value, ast.Name):
                side = self._side_of(node.value.id)
                col = self._eval_static_str(node.slice)
                if side is not None:
                    return {"op": "node_attr", "side": side, "col": col}
                if node.value.id == self.e_param or node.value.id == "e":
                    if col == "weight":
                        return {"op": "edge_weight"}
                    if col in ("ts_ms", "timestamp_ms"):
                        return {"op": "edge_timestamp"}
                    return {"op": "edge_attr", "col": col}
            if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
                side = self._side_of(node.value.value.id)
                idx = int(self._eval_static_num(node.slice))
                if side is not None and node.value.attr in ("vec", "embedding"):
                    return {"op": "vec_elem", "side": side, "dim_idx": max(idx, 0)}
                if side is not None and node.value.attr == "state":
                    return {"op": "state", "side": side, "channel": max(idx, 0)}
            raise InvalidArgumentError(f"unsupported subscript `{ast.unparse(node)}`")

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return _unary_expr("neg", self.compile_expr(node.operand))
            if isinstance(node.op, ast.UAdd):
                return self.compile_expr(node.operand)
            if isinstance(node.op, ast.Not):
                return _unary_expr("not", self.compile_expr(node.operand))
            raise InvalidArgumentError(f"unsupported unary operator `{ast.unparse(node)}`")

        if isinstance(node, ast.BinOp):
            op_t = type(node.op)
            if op_t not in _BIN_MAP:
                raise InvalidArgumentError(f"unsupported binary operator `{ast.unparse(node)}`")
            return _bin_expr(
                _BIN_MAP[op_t],
                self.compile_expr(node.left),
                self.compile_expr(node.right),
            )

        if isinstance(node, ast.BoolOp):
            fn_name = "and" if isinstance(node.op, ast.And) else "or"
            acc = self.compile_expr(node.values[0])
            for v in node.values[1:]:
                acc = _bin_expr(fn_name, acc, self.compile_expr(v))
            return acc

        if isinstance(node, ast.Compare):
            left_ir = self.compile_expr(node.left)
            terms: list[dict[str, Any]] = []
            for op, comp in zip(node.ops, node.comparators, strict=True):
                op_t = type(op)
                if op_t not in _CMP_MAP:
                    raise InvalidArgumentError(f"unsupported comparison `{ast.unparse(node)}`")
                right_ir = self.compile_expr(comp)
                terms.append(_bin_expr(_CMP_MAP[op_t], left_ir, right_ir))
                left_ir = right_ir
            acc = terms[0]
            for t in terms[1:]:
                acc = _bin_expr("and", acc, t)
            return acc

        if isinstance(node, ast.IfExp):
            return _select_expr(
                self.compile_expr(node.test),
                self.compile_expr(node.body),
                self.compile_expr(node.orelse),
            )

        if isinstance(node, ast.Call):
            return self._compile_call(node)

        raise InvalidArgumentError(f"unsupported Python AST construct `{ast.unparse(node)}`")

    def _func_name(self, func: ast.AST) -> str:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        raise InvalidArgumentError(f"unsupported call target `{ast.unparse(func)}`")

    def _compile_call(self, call: ast.Call) -> dict[str, Any]:
        fname = self._func_name(call.func)
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}

        if fname in _UNARY_FUNCS:
            if len(call.args) != 1:
                raise InvalidArgumentError(f"`{fname}()` expects 1 argument")
            return _unary_expr(_UNARY_FUNCS[fname], self.compile_expr(call.args[0]))

        if fname == "float" or fname == "bool":
            if len(call.args) != 1:
                raise InvalidArgumentError(f"`{fname}()` expects 1 argument")
            inner = self.compile_expr(call.args[0])
            return _bin_expr("ne", inner, _const_expr(0.0)) if fname == "bool" else inner

        if fname in ("min", "max"):
            if len(call.args) < 2:
                raise InvalidArgumentError(f"`{fname}()` expects at least 2 arguments")
            acc = self.compile_expr(call.args[0])
            for arg in call.args[1:]:
                acc = _bin_expr(fname, acc, self.compile_expr(arg))
            return acc

        if fname in ("clamp", "clip"):
            if len(call.args) != 3:
                raise InvalidArgumentError(f"`{fname}(val, lo, hi)` expects 3 arguments")
            return {
                "op": "clamp",
                "val": self.compile_expr(call.args[0]),
                "lo": self.compile_expr(call.args[1]),
                "hi": self.compile_expr(call.args[2]),
            }

        if fname == "cosine":
            return {"op": "sim_cosine"}
        if fname == "dot":
            return {"op": "vec_dot"}
        if fname == "l2":
            return {"op": "vec_l2"}
        if fname == "l1":
            return {"op": "vec_l1"}
        if fname == "rbf":
            gamma_node = kw.get("gamma", call.args[2] if len(call.args) >= 3 else None)
            gamma = self._eval_static_num(gamma_node) if gamma_node is not None else 1.0
            return {"op": "vec_rbf", "gamma": gamma}
        if fname == "jaccard":
            return {"op": "sim_jaccard"}
        if fname == "overlap":
            return {"op": "sim_overlap"}
        if fname == "dice":
            return {"op": "sim_dice"}
        if fname == "tversky":
            a_node = kw.get("alpha", call.args[2] if len(call.args) >= 3 else None)
            b_node = kw.get("beta", call.args[3] if len(call.args) >= 4 else None)
            alpha = self._eval_static_num(a_node) if a_node is not None else 0.5
            beta = self._eval_static_num(b_node) if b_node is not None else 0.5
            return {"op": "sim_tversky", "alpha": alpha, "beta": beta}
        if fname == "shared_features":
            return {"op": "shared_features"}
        if fname == "haversine":
            lat_node = kw.get("lat_col", call.args[2] if len(call.args) >= 3 else None)
            lon_node = kw.get("lon_col", call.args[3] if len(call.args) >= 4 else None)
            lat_col = self._eval_static_str(lat_node) if lat_node is not None else "lat"
            lon_col = self._eval_static_str(lon_node) if lon_node is not None else "lon"
            return {"op": "dist_haversine", "lat_col": lat_col, "lon_col": lon_col}

        raise InvalidArgumentError(
            f"unsupported function call `{fname}(...)` in `{self.fdef.name}`"
        )

    def _is_no_edge_return(self, val: ast.AST | None) -> bool:
        if val is None:
            return True
        if isinstance(val, ast.Constant) and val.value is None:
            return True
        return bool(isinstance(val, ast.Call) and self._func_name(val.func) == "no_edge")

    def _parse_edge_return(
        self, val: ast.AST | None
    ) -> tuple[dict[str, Any] | None, dict[str, Any], list[tuple[str, dict[str, Any]]]]:
        if self._is_no_edge_return(val):
            return _const_expr(0.0), _const_expr(0.0), []
        assert val is not None
        if isinstance(val, ast.Call) and self._func_name(val.func) == "edge":
            kw = {k.arg: k.value for k in val.keywords if k.arg is not None}
            if call_args := val.args:
                w_node = call_args[0]
            elif "weight" in kw:
                w_node = kw.pop("weight")
            else:
                raise InvalidArgumentError("`tg.edge(...)` requires `weight=`")
            kw.pop("weight", None)
            w_ir = self.compile_expr(w_node)
            attrs = [(name, self.compile_expr(anode)) for name, anode in kw.items()]
            return None, w_ir, attrs
        return None, self.compile_expr(val), []

    def _strip_docstring(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        if (
            stmts
            and isinstance(stmts[0], ast.Expr)
            and isinstance(stmts[0].value, ast.Constant)
            and isinstance(stmts[0].value.value, str)
        ):
            return stmts[1:]
        return stmts

    def compile_stmts(
        self, stmts: list[ast.stmt]
    ) -> tuple[dict[str, Any] | None, dict[str, Any], list[tuple[str, dict[str, Any]]]]:
        clean = self._strip_docstring(stmts)
        if not clean:
            raise InvalidArgumentError(f"empty body in `{self.fdef.name}`")

        head = clean[0]
        rest = clean[1:]

        if isinstance(head, ast.Assign):
            if len(head.targets) != 1 or not isinstance(head.targets[0], ast.Name):
                raise InvalidArgumentError(
                    "only single variable assignments `x = expr` are supported in kernel functions"
                )
            val_ir = self.compile_expr(head.value)
            slot = self._alloc_slot(head.targets[0].id)
            w_cond, weight_ir, attrs = self.compile_stmts(rest)
            wrapped_w = {"op": "let", "slot": slot, "value": val_ir, "body": weight_ir}
            wrapped_cond = (
                {"op": "let", "slot": slot, "value": val_ir, "body": w_cond}
                if w_cond is not None
                else None
            )
            wrapped_attrs = [
                (aname, {"op": "let", "slot": slot, "value": val_ir, "body": aexpr})
                for aname, aexpr in attrs
            ]
            return wrapped_cond, wrapped_w, wrapped_attrs

        if (
            isinstance(head, ast.AnnAssign)
            and head.value is not None
            and isinstance(head.target, ast.Name)
        ):
            val_ir = self.compile_expr(head.value)
            slot = self._alloc_slot(head.target.id)
            w_cond, weight_ir, attrs = self.compile_stmts(rest)
            wrapped_w = {"op": "let", "slot": slot, "value": val_ir, "body": weight_ir}
            wrapped_cond = (
                {"op": "let", "slot": slot, "value": val_ir, "body": w_cond}
                if w_cond is not None
                else None
            )
            wrapped_attrs = [
                (aname, {"op": "let", "slot": slot, "value": val_ir, "body": aexpr})
                for aname, aexpr in attrs
            ]
            return wrapped_cond, wrapped_w, wrapped_attrs

        if isinstance(head, ast.Return):
            return self._parse_edge_return(head.value)

        if isinstance(head, ast.If):
            cond_ir = self.compile_expr(head.test)
            then_stmts = head.body
            else_stmts = head.orelse if head.orelse else rest
            if head.orelse and rest:
                raise InvalidArgumentError(
                    "statements after an `if/else` block are unreachable in kernel functions"
                )
            if not else_stmts:
                raise InvalidArgumentError(
                    "`if` in kernel function must be followed by `else` or a return"
                )
            c_t, w_t, a_t = self.compile_stmts(then_stmts)
            c_e, w_e, a_e = self.compile_stmts(else_stmts)

            combined_cond: dict[str, Any] | None
            if c_t is None and c_e is None:
                combined_cond = None
            else:
                ct_eff = c_t if c_t is not None else _const_expr(1.0)
                ce_eff = c_e if c_e is not None else _const_expr(1.0)
                combined_cond = _select_expr(cond_ir, ct_eff, ce_eff)

            combined_w = _select_expr(cond_ir, w_t, w_e)
            attr_names = list(dict.fromkeys([n for n, _ in a_t] + [n for n, _ in a_e]))
            map_t = dict(a_t)
            map_e = dict(a_e)
            combined_attrs = [
                (
                    aname,
                    _select_expr(
                        cond_ir,
                        map_t.get(aname, _const_expr(0.0)),
                        map_e.get(aname, _const_expr(0.0)),
                    ),
                )
                for aname in attr_names
            ]
            return combined_cond, combined_w, combined_attrs

        raise InvalidArgumentError(
            f"unsupported statement `{ast.unparse(head)}` in `{self.fdef.name}`"
        )


def edge_kernel(fn: Callable[..., Any]) -> CompiledEdgeKernel:
    """Compile a Python `(u, v)` or `(u, v, e)` function into TideGraph's Kernel IR."""
    compiler = _KernelAstCompiler(fn, "edge")
    where_ir, weight_ir, attrs = compiler.compile_stmts(compiler.fdef.body)
    return CompiledEdgeKernel(
        fn=fn,
        where_expr=where_ir,
        weight_expr=weight_ir,
        edge_attrs=attrs,
    )


def message_kernel(fn: Callable[..., Any]) -> CompiledScalarKernel:
    """Compile a Python `(u, v[, e[, iter]])` message function for `Graph.propagate`."""
    compiler = _KernelAstCompiler(fn, "message")
    where_ir, msg_ir, _ = compiler.compile_stmts(compiler.fdef.body)
    return CompiledScalarKernel(fn=fn, expr=msg_ir, where_expr=where_ir)


def update_kernel(fn: Callable[..., Any]) -> CompiledScalarKernel:
    """Compile a Python `(v, agg[, has_msg[, iter]])` update function for `Graph.propagate`."""
    compiler = _KernelAstCompiler(fn, "update")
    _, upd_ir, _ = compiler.compile_stmts(compiler.fdef.body)
    return CompiledScalarKernel(fn=fn, expr=upd_ir, where_expr=None)


# ---------------------------------------------------------------------------
# High-Level Python Builders & `ImplicitGraph`
# ---------------------------------------------------------------------------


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
) -> Graph:
    """Construct a `Graph` from multi-modal node features using a compiled `@tg.edge_kernel`
    across CPU Rayon, physical GPU runtime WGSL shaders, or `tidegraphd` distributed clusters."""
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
    )
    return Graph(native_g)


_CFUNC_PAIR_PROTO = ctypes.CFUNCTYPE(
    ctypes.c_bool,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
)


def build_pairwise(
    num_nodes: int,
    pair_fn: CompiledEdgeKernel | Callable[..., Any] | int,
    *,
    top_k: int = 32,
    threshold_tau: float = 0.0,
    directed: bool = True,
    nodes: Any = None,
    vectors: Any = None,
    vector_dim: int | None = None,
    sparse_features: FeatureSet | None = None,
    user_data_addr: int = 0,
    engine: EngineName | None = None,
) -> Graph:
    """Build a Top-K graph from any pairwise rule:
    1. `@tg.edge_kernel` -> compiles to native Rust Stack-VM / GPU WGSL / Distributed tiles.
    2. `@numba.cfunc` / `ctypes` C callback / int pointer -> zero-GIL multi-core Rayon.
    3. Arbitrary Python `fn(u, v) -> float | None` -> bounded Top-K heap without O(N^2) RAM."""
    from tidegraph.graph import Graph
    from tidegraph.io import import_edges

    if isinstance(pair_fn, CompiledEdgeKernel):
        return build_edges(
            pair_fn,
            nodes=nodes,
            vectors=vectors,
            vector_dim=vector_dim,
            sparse_features=sparse_features,
            num_nodes=num_nodes,
            top_k=top_k,
            threshold_tau=threshold_tau,
            direction="forward" if directed else "undirected",
            engine=engine,
        )

    # Raw integer address, `@numba.cfunc` `.address`, or `ctypes` function pointer:
    fn_addr: int | None = None
    keepalive_ref: Any = None
    fn_any: Any = pair_fn
    if isinstance(pair_fn, int):
        fn_addr = pair_fn
    else:
        addr_attr: Any = getattr(fn_any, "address", None)
        if isinstance(addr_attr, int):
            fn_addr = int(addr_attr)
            keepalive_ref = pair_fn
        else:
            try:
                cast_val = ctypes.cast(fn_any, ctypes.c_void_p).value
            except (ctypes.ArgumentError, TypeError):
                cast_val = None
            if isinstance(cast_val, int) and cast_val != 0:
                fn_addr = cast_val
                keepalive_ref = pair_fn

    if fn_addr is not None:
        native_g = native.py_build_pairwise_cfunc(
            int(num_nodes),
            max(int(top_k), 0),
            float(threshold_tau),
            bool(directed),
            int(fn_addr),
            int(user_data_addr),
        )
        _ = keepalive_ref
        return Graph(native_g)

    if not callable(pair_fn):
        raise InvalidArgumentError(
            "pair_fn must be an @edge_kernel, C/Numba cfunc, or Python callable"
        )

    # Pure Python callable fallback using per-vertex bounded Top-K min-heap (O(N * top_k) memory):
    n = int(num_nodes)
    k = max(int(top_k), 0)
    tau = float(threshold_tau)
    edges_out: list[tuple[int, int, float]] = []
    for u in range(n):
        row_candidates: list[tuple[float, int]] = []
        for v in range(n):
            if u == v:
                continue
            if directed:
                raw = pair_fn(u, v)
            else:
                a = pair_fn(u, v)
                b = pair_fn(v, u)
                if a is not None and b is not None:
                    raw = max(float(a), float(b))
                else:
                    raw = a if a is not None else b
            if raw is None:
                continue
            w = float(raw)
            if w != w or abs(w) == float("inf") or w < tau:
                continue
            if k > 0:
                item = (w, -v)
                if len(row_candidates) < k:
                    heapq.heappush(row_candidates, item)
                elif item > row_candidates[0]:
                    heapq.heapreplace(row_candidates, item)
            else:
                edges_out.append((u, v, w))
        if k > 0:
            for w, neg_v in row_candidates:
                edges_out.append((u, -neg_v, w))

    return import_edges(edges_out, directed=directed, num_nodes=n)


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
