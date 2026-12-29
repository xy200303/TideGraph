"""Python AST -> TideGraph Kernel IR compiler (`KernelAstCompiler`)."""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import TYPE_CHECKING, Any, Literal

from tidegraph._errors import InvalidArgumentError
from tidegraph.programmable.expressions import (
    BIN_MAP,
    CMP_MAP,
    UNARY_FUNCS,
    bin_expr,
    const_expr,
    select_expr,
    unary_expr,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class KernelAstCompiler:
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
                return const_expr(node.value)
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
                return const_expr(self.outer_vars[ident])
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
                return unary_expr("neg", self.compile_expr(node.operand))
            if isinstance(node.op, ast.UAdd):
                return self.compile_expr(node.operand)
            if isinstance(node.op, ast.Not):
                return unary_expr("not", self.compile_expr(node.operand))
            raise InvalidArgumentError(f"unsupported unary operator `{ast.unparse(node)}`")

        if isinstance(node, ast.BinOp):
            op_t = type(node.op)
            if op_t not in BIN_MAP:
                raise InvalidArgumentError(f"unsupported binary operator `{ast.unparse(node)}`")
            return bin_expr(
                BIN_MAP[op_t],
                self.compile_expr(node.left),
                self.compile_expr(node.right),
            )

        if isinstance(node, ast.BoolOp):
            fn_name = "and" if isinstance(node.op, ast.And) else "or"
            acc = self.compile_expr(node.values[0])
            for v in node.values[1:]:
                acc = bin_expr(fn_name, acc, self.compile_expr(v))
            return acc

        if isinstance(node, ast.Compare):
            left_ir = self.compile_expr(node.left)
            terms: list[dict[str, Any]] = []
            for op, comp in zip(node.ops, node.comparators, strict=True):
                op_t = type(op)
                if op_t not in CMP_MAP:
                    raise InvalidArgumentError(f"unsupported comparison `{ast.unparse(node)}`")
                right_ir = self.compile_expr(comp)
                terms.append(bin_expr(CMP_MAP[op_t], left_ir, right_ir))
                left_ir = right_ir
            acc = terms[0]
            for t in terms[1:]:
                acc = bin_expr("and", acc, t)
            return acc

        if isinstance(node, ast.IfExp):
            return select_expr(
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

        if fname in UNARY_FUNCS:
            if len(call.args) != 1:
                raise InvalidArgumentError(f"`{fname}()` expects 1 argument")
            return unary_expr(UNARY_FUNCS[fname], self.compile_expr(call.args[0]))

        if fname == "float" or fname == "bool":
            if len(call.args) != 1:
                raise InvalidArgumentError(f"`{fname}()` expects 1 argument")
            inner = self.compile_expr(call.args[0])
            return bin_expr("ne", inner, const_expr(0.0)) if fname == "bool" else inner

        if fname in ("min", "max"):
            if len(call.args) < 2:
                raise InvalidArgumentError(f"`{fname}()` expects at least 2 arguments")
            acc = self.compile_expr(call.args[0])
            for arg in call.args[1:]:
                acc = bin_expr(fname, acc, self.compile_expr(arg))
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
            return const_expr(0.0), const_expr(0.0), []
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
                ct_eff = c_t if c_t is not None else const_expr(1.0)
                ce_eff = c_e if c_e is not None else const_expr(1.0)
                combined_cond = select_expr(cond_ir, ct_eff, ce_eff)

            combined_w = select_expr(cond_ir, w_t, w_e)
            attr_names = list(dict.fromkeys([n for n, _ in a_t] + [n for n, _ in a_e]))
            map_t = dict(a_t)
            map_e = dict(a_e)
            combined_attrs = [
                (
                    aname,
                    select_expr(
                        cond_ir,
                        map_t.get(aname, const_expr(0.0)),
                        map_e.get(aname, const_expr(0.0)),
                    ),
                )
                for aname in attr_names
            ]
            return combined_cond, combined_w, combined_attrs

        raise InvalidArgumentError(
            f"unsupported statement `{ast.unparse(head)}` in `{self.fdef.name}`"
        )
