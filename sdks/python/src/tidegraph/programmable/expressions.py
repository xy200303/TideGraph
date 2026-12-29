"""Typed intrinsic stubs for `@edge_kernel` and JSON Kernel IR node constructors."""

from __future__ import annotations

import ast
from typing import Any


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

UNARY_FUNCS: dict[str, str] = {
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

CMP_MAP: dict[type[ast.cmpop], str] = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}

BIN_MAP: dict[type[ast.operator], str] = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Pow: "pow",
    ast.Mod: "mod",
}


def const_expr(val: float | int | bool) -> dict[str, Any]:
    return {"op": "const", "val": float(1.0 if val is True else (0.0 if val is False else val))}


def bin_expr(func: str, lhs: dict[str, Any], rhs: dict[str, Any]) -> dict[str, Any]:
    return {"op": "binary", "func": func, "lhs": lhs, "rhs": rhs}


def unary_expr(func: str, arg: dict[str, Any]) -> dict[str, Any]:
    return {"op": "unary", "func": func, "arg": arg}


def select_expr(
    cond: dict[str, Any],
    then_e: dict[str, Any],
    else_e: dict[str, Any],
) -> dict[str, Any]:
    return {"op": "select", "cond": cond, "then_expr": then_e, "else_expr": else_e}
