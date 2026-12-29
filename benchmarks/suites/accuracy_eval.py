"""Empirical cross-library ground-truth & multi-backend numerical accuracy evaluator
for TideGraph (`benchmarks/suites/accuracy_eval.py`).

Loads the deterministic datasets and multi-backend outputs produced by
`benchmarks/examples/accuracy_eval.rs` (`benchmarks/results/_acc_workspace/rust_accuracy_outputs.json`),
computes IEEE-754 `float64` analytical linear-system ground truths (`numpy.linalg.solve` / `svd`),
and evaluates against `NetworkX`, `C igraph`, `SciPy`, `rustworkx`, and `scikit-learn`.

Writes `benchmarks/results/latest_accuracy_results.json` and removes temporary workspace files.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import igraph as ig
import networkx as nx
import numpy as np
import rustworkx as rx
import scipy
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import sklearn
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "benchmarks" / "results" / "_acc_workspace"
RUST_JSON = WORKSPACE / "rust_accuracy_outputs.json"
OUT_JSON = ROOT / "benchmarks" / "results" / "latest_accuracy_results.json"
UNREACHABLE_U32 = (1 << 32) - 1


def vector_error_metrics(
    pred: list[float] | np.ndarray,
    ref: list[float] | np.ndarray,
    top_k: int = 100,
) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    diff = np.abs(p - r)
    linf = float(np.max(diff))
    l1 = float(np.sum(diff))
    rmse = float(np.sqrt(np.mean(diff**2)))
    denom = np.maximum(np.abs(r), 1e-12)
    mean_rel = float(np.mean(diff / denom))

    # Top-K hub overlap (`Recall@K` with exact tie tolerance):
    k_eff = min(top_k, len(r))
    ref_top = set(np.argsort(-r, kind="mergesort")[:k_eff].tolist())
    pred_top = set(np.argsort(-p, kind="mergesort")[:k_eff].tolist())
    recall_k = float(len(ref_top & pred_top)) / float(max(1, k_eff))

    if np.std(p) < 1e-15 and np.std(r) < 1e-15:
        rho = 1.0
        tau = 1.0
    else:
        rho_val = spearmanr(p, r).statistic
        tau_val = kendalltau(p, r).statistic
        rho = 1.0 if np.isnan(rho_val) else float(rho_val)
        tau = 1.0 if np.isnan(tau_val) else float(tau_val)

    return {
        "max_abs_linf": linf,
        "l1_norm": l1,
        "rmse": rmse,
        "mean_rel_err": mean_rel,
        "spearman_rho": rho,
        "kendall_tau": tau,
        f"top_{top_k}_recall": recall_k,
    }


def csr_dump_to_edge_dict(csr_dump: dict[str, Any]) -> dict[tuple[int, int], float]:
    n = int(csr_dump["num_nodes"])
    indptr = csr_dump["indptr"]
    indices = csr_dump["indices"]
    weights = csr_dump["weights"]
    out: dict[tuple[int, int], float] = {}
    for u in range(n):
        s = int(indptr[u])
        e = int(indptr[u + 1])
        for pos in range(s, e):
            out[(u, int(indices[pos]))] = float(weights[pos])
    return out


def compare_edge_dicts(
    pred_edges: dict[tuple[int, int], float],
    ref_edges: dict[tuple[int, int], float],
) -> dict[str, Any]:
    pred_keys = set(pred_edges.keys())
    ref_keys = set(ref_edges.keys())
    inter = pred_keys & ref_keys
    precision = len(inter) / max(1, len(pred_keys))
    recall = len(inter) / max(1, len(ref_keys))
    f1 = 2.0 * precision * recall / max(1e-15, precision + recall)
    if inter:
        w_diffs = np.asarray([abs(pred_edges[k] - ref_edges[k]) for k in inter], dtype=np.float64)
        w_linf = float(np.max(w_diffs))
        w_rmse = float(np.sqrt(np.mean(w_diffs**2)))
    else:
        w_linf = 0.0
        w_rmse = 0.0
    return {
        "pred_edges": len(pred_keys),
        "ref_edges": len(ref_keys),
        "matched_edges": len(inter),
        "missed_edges": len(ref_keys - pred_keys),
        "extra_edges": len(pred_keys - ref_keys),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "weight_max_abs_linf": w_linf,
        "weight_rmse": w_rmse,
    }


def evaluate_spectral_suite(spec: dict[str, Any]) -> dict[str, Any]:
    n = int(spec["num_nodes"])
    edges = spec["edges"]
    ppr_seeds = [int(s) for s in spec["ppr_seeds"]]

    # Build directed float64 adjacency matrix A (`A[u, v] = w` for edge `u -> v`), NetworkX, and igraph:
    A = np.zeros((n, n), dtype=np.float64)
    G_nx = nx.DiGraph()
    G_nx.add_nodes_from(range(n))
    for u, v, w in edges:
        ui, vi, wf = int(u), int(v), float(w)
        if ui == vi:
            continue
        if G_nx.has_edge(ui, vi):
            G_nx[ui][vi]["weight"] += wf
            A[ui, vi] += wf
        else:
            G_nx.add_edge(ui, vi, weight=wf)
            A[ui, vi] = wf

    edge_list_ig = [(u, v) for u, v in G_nx.edges()]
    weights_ig = [float(G_nx[u][v]["weight"]) for u, v in edge_list_ig]
    G_ig = ig.Graph(n=n, edges=edge_list_ig, directed=True)
    G_ig.es["weight"] = weights_ig

    # 1. Analytical float64 Closed-Form Solvers:
    out_w = A.sum(axis=1)
    dangling = (out_w <= 0.0).astype(np.float64)
    P = np.zeros_like(A)
    nz = out_w > 0.0
    P[nz] = A[nz] / out_w[nz, None]

    alpha_pr = 0.85
    v_unif = np.full(n, 1.0 / n, dtype=np.float64)
    M_unif = P.T + np.outer(v_unif, dangling)
    pr_analytical = np.linalg.solve(np.eye(n) - alpha_pr * M_unif, (1.0 - alpha_pr) * v_unif)

    v_ppr = np.zeros(n, dtype=np.float64)
    for sid in ppr_seeds:
        v_ppr[sid] += 1.0
    v_ppr /= v_ppr.sum()
    M_ppr = P.T + np.outer(v_ppr, dangling)
    ppr_analytical = np.linalg.solve(np.eye(n) - alpha_pr * M_ppr, (1.0 - alpha_pr) * v_ppr)

    # Katz analytical: `(I - alpha_k * A^T) x = beta * 1`, L2-normalized:
    alpha_k = 0.015
    katz_raw = np.linalg.solve(np.eye(n) - alpha_k * A.T, np.ones(n, dtype=np.float64))
    katz_analytical = katz_raw / np.linalg.norm(katz_raw)

    # Eigenvector & HITS analytical float64 power iteration (`tol = 1e-15`):
    ev_ref = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    for _ in range(2000):
        nxt = A.T @ ev_ref
        nxt /= np.linalg.norm(nxt)
        if np.sum(np.abs(nxt - ev_ref)) <= 1e-15:
            ev_ref = nxt
            break
        ev_ref = nxt

    h_ref = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    a_ref = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    for _ in range(2000):
        na = A.T @ h_ref
        na /= np.linalg.norm(na)
        nh = A @ na
        nh /= np.linalg.norm(nh)
        if np.sum(np.abs(nh - h_ref)) + np.sum(np.abs(na - a_ref)) <= 1e-15:
            h_ref, a_ref = nh, na
            break
        h_ref, a_ref = nh, na

    # NetworkX & igraph float64 references:
    deg_unw_nx = np.asarray([G_nx.out_degree(u) / (n - 1.0) for u in range(n)], dtype=np.float64)
    deg_w_nx = np.asarray([out_w[u] / (n - 1.0) for u in range(n)], dtype=np.float64)
    pr_nx_dict = nx.pagerank(G_nx, alpha=0.85, tol=1e-13, max_iter=500, weight="weight")
    pr_nx = np.asarray([pr_nx_dict[u] for u in range(n)], dtype=np.float64)
    pr_ig = np.asarray(G_ig.pagerank(damping=0.85, weights="weight"), dtype=np.float64)

    pers_dict = {u: float(v_ppr[u]) for u in range(n)}
    ppr_nx_dict = nx.pagerank(
        G_nx, alpha=0.85, personalization=pers_dict, dangling=pers_dict, tol=1e-13, max_iter=500, weight="weight"
    )
    ppr_nx = np.asarray([ppr_nx_dict[u] for u in range(n)], dtype=np.float64)

    katz_nx_dict = nx.katz_centrality_numpy(G_nx, alpha=alpha_k, beta=1.0, normalized=True, weight="weight")
    katz_nx = np.asarray([katz_nx_dict[u] for u in range(n)], dtype=np.float64)

    hits_h_nx_d, hits_a_nx_d = nx.hits(G_nx, max_iter=1000, tol=1e-13, normalized=True)
    hits_h_nx = np.asarray([hits_h_nx_d[u] for u in range(n)], dtype=np.float64)
    hits_a_nx = np.asarray([hits_a_nx_d[u] for u in range(n)], dtype=np.float64)
    hits_h_nx /= np.linalg.norm(hits_h_nx)
    hits_a_nx /= np.linalg.norm(hits_a_nx)

    # Undirected Brandes Betweenness, Closeness, and Harmonic Centrality vs NetworkX & igraph & rustworkx:
    G_undir = nx.Graph()
    G_undir.add_nodes_from(range(n))
    for u, v, w in spec["undir_edges"]:
        ui, vi = int(u), int(v)
        if ui != vi:
            G_undir.add_edge(ui, vi, weight=float(w))

    G_rx = rx.PyGraph()
    G_rx.add_nodes_from(list(range(n)))
    G_rx.add_edges_from_no_data(list(G_undir.edges()))
    betw_rx_dict = rx.betweenness_centrality(G_rx, normalized=True)
    betw_rx = np.asarray([betw_rx_dict[u] for u in range(n)], dtype=np.float64)

    betw_nx_dict = nx.betweenness_centrality(G_undir, normalized=True)
    betw_nx = np.asarray([betw_nx_dict[u] for u in range(n)], dtype=np.float64)

    close_nx_dict = nx.closeness_centrality(G_undir, wf_improved=True)
    close_nx = np.asarray([close_nx_dict[u] for u in range(n)], dtype=np.float64)

    harm_nx_dict = nx.harmonic_centrality(G_undir)
    harm_nx = np.asarray([harm_nx_dict[u] / (n - 1.0) for u in range(n)], dtype=np.float64)

    # Assemble cross-library ground-truth comparisons:
    vs_ground_truth = {
        "degree_unweighted": vector_error_metrics(spec["deg_unweighted_cpu"], deg_unw_nx),
        "degree_weighted": vector_error_metrics(spec["deg_weighted_cpu"], deg_w_nx),
        "pagerank_vs_analytical_f64": vector_error_metrics(spec["pagerank_cpu"], pr_analytical),
        "pagerank_vs_networkx": vector_error_metrics(spec["pagerank_cpu"], pr_nx),
        "pagerank_vs_igraph": vector_error_metrics(spec["pagerank_cpu"], pr_ig),
        "ppr_vs_analytical_f64": vector_error_metrics(spec["ppr_cpu"], ppr_analytical),
        "ppr_vs_networkx": vector_error_metrics(spec["ppr_cpu"], ppr_nx),
        "eigenvector_vs_analytical_f64": vector_error_metrics(spec["eigenvector_cpu"], ev_ref),
        "katz_vs_analytical_f64": vector_error_metrics(spec["katz_cpu"], katz_analytical),
        "katz_vs_networkx": vector_error_metrics(spec["katz_cpu"], katz_nx),
        "hits_hubs_vs_analytical_f64": vector_error_metrics(spec["hits_hubs_cpu"], h_ref),
        "hits_auth_vs_analytical_f64": vector_error_metrics(spec["hits_auth_cpu"], a_ref),
        "hits_hubs_vs_networkx": vector_error_metrics(spec["hits_hubs_cpu"], hits_h_nx),
        "betweenness_vs_networkx": vector_error_metrics(spec["betweenness_exact_cpu"], betw_nx),
        "betweenness_vs_rustworkx": vector_error_metrics(spec["betweenness_exact_cpu"], betw_rx),
        "closeness_vs_networkx": vector_error_metrics(spec["closeness_exact_cpu"], close_nx),
        "harmonic_vs_networkx": vector_error_metrics(spec["harmonic_exact_cpu"], harm_nx),
    }

    # Cross-backend parity (CPU vs OOC lazy GraphAr & CPU vs GPU wgpu):
    cross_backend: dict[str, Any] = {
        "degree_cpu_vs_ooc": vector_error_metrics(spec["deg_unweighted_cpu"], spec["deg_unweighted_ooc"]),
        "pagerank_cpu_vs_ooc": vector_error_metrics(spec["pagerank_cpu"], spec["pagerank_ooc"]),
        "ppr_cpu_vs_ooc": vector_error_metrics(spec["ppr_cpu"], spec["ppr_ooc"]),
        "eigenvector_cpu_vs_ooc": vector_error_metrics(spec["eigenvector_cpu"], spec["eigenvector_ooc"]),
        "katz_cpu_vs_ooc": vector_error_metrics(spec["katz_cpu"], spec["katz_ooc"]),
        "hits_hubs_cpu_vs_ooc": vector_error_metrics(spec["hits_hubs_cpu"], spec["hits_hubs_ooc"]),
        "hits_auth_cpu_vs_ooc": vector_error_metrics(spec["hits_auth_cpu"], spec["hits_auth_ooc"]),
    }
    if spec["pagerank_gpu"] is not None:
        cross_backend["pagerank_cpu_vs_gpu"] = vector_error_metrics(spec["pagerank_cpu"], spec["pagerank_gpu"])
        cross_backend["pagerank_gpu_vs_analytical_f64"] = vector_error_metrics(spec["pagerank_gpu"], pr_analytical)
    if spec.get("pagerank_gpu_ooc") is not None:
        cross_backend["pagerank_gpu_ooc_vs_analytical_f64"] = vector_error_metrics(
            spec["pagerank_gpu_ooc"], pr_analytical
        )
        cross_backend["pagerank_gpu_vs_gpu_ooc"] = vector_error_metrics(
            spec["pagerank_gpu_ooc"], spec["pagerank_gpu"]
        )
    if spec.get("ppr_gpu") is not None:
        cross_backend["ppr_cpu_vs_gpu"] = vector_error_metrics(spec["ppr_cpu"], spec["ppr_gpu"])
        cross_backend["ppr_gpu_vs_analytical_f64"] = vector_error_metrics(spec["ppr_gpu"], ppr_analytical)
    if spec.get("ppr_gpu_ooc") is not None:
        cross_backend["ppr_gpu_ooc_vs_analytical_f64"] = vector_error_metrics(spec["ppr_gpu_ooc"], ppr_analytical)
    if spec["eigenvector_gpu"] is not None:
        cross_backend["eigenvector_cpu_vs_gpu"] = vector_error_metrics(
            spec["eigenvector_cpu"], spec["eigenvector_gpu"]
        )
        cross_backend["eigenvector_gpu_vs_analytical_f64"] = vector_error_metrics(spec["eigenvector_gpu"], ev_ref)
    if spec.get("eigenvector_gpu_ooc") is not None:
        cross_backend["eigenvector_gpu_ooc_vs_analytical_f64"] = vector_error_metrics(
            spec["eigenvector_gpu_ooc"], ev_ref
        )
    if spec["katz_gpu"] is not None:
        cross_backend["katz_cpu_vs_gpu"] = vector_error_metrics(spec["katz_cpu"], spec["katz_gpu"])
        cross_backend["katz_gpu_vs_analytical_f64"] = vector_error_metrics(spec["katz_gpu"], katz_analytical)
    if spec.get("katz_gpu_ooc") is not None:
        cross_backend["katz_gpu_ooc_vs_analytical_f64"] = vector_error_metrics(
            spec["katz_gpu_ooc"], katz_analytical
        )
    if spec.get("hits_hubs_gpu") is not None and spec.get("hits_auth_gpu") is not None:
        cross_backend["hits_hubs_cpu_vs_gpu"] = vector_error_metrics(spec["hits_hubs_cpu"], spec["hits_hubs_gpu"])
        cross_backend["hits_auth_cpu_vs_gpu"] = vector_error_metrics(spec["hits_auth_cpu"], spec["hits_auth_gpu"])
        cross_backend["hits_hubs_gpu_vs_analytical_f64"] = vector_error_metrics(spec["hits_hubs_gpu"], h_ref)
        cross_backend["hits_auth_gpu_vs_analytical_f64"] = vector_error_metrics(spec["hits_auth_gpu"], a_ref)
    if spec.get("hits_hubs_gpu_ooc") is not None and spec.get("hits_auth_gpu_ooc") is not None:
        cross_backend["hits_hubs_gpu_ooc_vs_analytical_f64"] = vector_error_metrics(spec["hits_hubs_gpu_ooc"], h_ref)
        cross_backend["hits_auth_gpu_ooc_vs_analytical_f64"] = vector_error_metrics(spec["hits_auth_gpu_ooc"], a_ref)

    # Distributed Track (3-worker TCP `tidegraphd` InMemory, Direct GraphAr, & Checkpoint Resume):
    distributed_spectral = {
        "degree_unweighted_dist_vs_f64": vector_error_metrics(spec["deg_unweighted_dist"], deg_unw_nx),
        "degree_weighted_dist_vs_f64": vector_error_metrics(spec["deg_weighted_dist"], deg_w_nx),
        "pagerank_dist_vs_analytical_f64": vector_error_metrics(spec["pagerank_dist"], pr_analytical),
        "pagerank_dist_vs_cpu": vector_error_metrics(spec["pagerank_dist"], spec["pagerank_cpu"]),
        "pagerank_dist_graphar_vs_dist_mem": vector_error_metrics(
            spec["pagerank_dist_graphar"], spec["pagerank_dist"]
        ),
        "pagerank_dist_ckpt_resume_vs_uninterrupted": vector_error_metrics(
            spec["pagerank_dist_ckpt_resumed"], spec["pagerank_dist_graphar"]
        ),
        "ppr_dist_vs_analytical_f64": vector_error_metrics(spec["ppr_dist"], ppr_analytical),
        "ppr_dist_vs_cpu": vector_error_metrics(spec["ppr_dist"], spec["ppr_cpu"]),
        "eigenvector_dist_vs_analytical_f64": vector_error_metrics(spec["eigenvector_dist"], ev_ref),
        "eigenvector_dist_vs_cpu": vector_error_metrics(spec["eigenvector_dist"], spec["eigenvector_cpu"]),
        "katz_dist_vs_analytical_f64": vector_error_metrics(spec["katz_dist"], katz_analytical),
        "katz_dist_vs_cpu": vector_error_metrics(spec["katz_dist"], spec["katz_cpu"]),
        "hits_hubs_dist_vs_analytical_f64": vector_error_metrics(spec["hits_hubs_dist"], h_ref),
        "hits_auth_dist_vs_analytical_f64": vector_error_metrics(spec["hits_auth_dist"], a_ref),
        "hits_hubs_dist_vs_cpu": vector_error_metrics(spec["hits_hubs_dist"], spec["hits_hubs_cpu"]),
        "hits_auth_dist_vs_cpu": vector_error_metrics(spec["hits_auth_dist"], spec["hits_auth_cpu"]),
    }

    # Sampled Brandes convergence curve vs exact NetworkX float64 ground truth:
    exact_ms = float(spec["sampled_brandes"][-1]["elapsed_ms"])
    brandes_curve = []
    for pt in spec["sampled_brandes"]:
        k = int(pt["k_samples"])
        ms = float(pt["elapsed_ms"])
        m = vector_error_metrics(pt["scores"], betw_nx, top_k=50)
        brandes_curve.append(
            {
                "k_samples": k,
                "sample_ratio_pct": round(100.0 * k / n, 2),
                "elapsed_ms": round(ms, 3),
                "speedup_vs_exact": round(exact_ms / max(ms, 1e-6), 2),
                "max_abs_linf": m["max_abs_linf"],
                "rmse": m["rmse"],
                "spearman_rho": m["spearman_rho"],
                "top_50_recall": m["top_50_recall"],
            }
        )

    return {
        "num_nodes": n,
        "num_directed_edges": len(G_nx.edges()),
        "num_undirected_edges": len(G_undir.edges()),
        "vs_ground_truth": vs_ground_truth,
        "cross_backend": cross_backend,
        "distributed_spectral": distributed_spectral,
        "sampled_brandes_curve": brandes_curve,
    }


def evaluate_combinatorial_suite(comb: dict[str, Any]) -> dict[str, Any]:
    n = int(comb["num_nodes"])
    G_u = nx.Graph()
    G_u.add_nodes_from(range(n))
    rows, cols, vals = [], [], []
    for u, v, w in comb["undir_edges"]:
        ui, vi, wf = int(u), int(v), float(w)
        if ui != vi:
            G_u.add_edge(ui, vi, weight=wf)
            rows.extend([ui, vi])
            cols.extend([vi, ui])
            vals.extend([wf, wf])
    csr_u = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    G_d = nx.DiGraph()
    G_d.add_nodes_from(range(n))
    for u, v, w in comb["dir_edges"]:
        ui, vi, wf = int(u), int(v), float(w)
        if ui != vi:
            G_d.add_edge(ui, vi, weight=wf)

    G_ig_u = ig.Graph(n=n, edges=list(G_u.edges()), directed=False)
    G_ig_d = ig.Graph(n=n, edges=list(G_d.edges()), directed=True)

    # 1. BFS exact hop distances:
    nx_hops_dict = nx.single_source_shortest_path_length(G_u, 0)
    ref_bfs = [int(nx_hops_dict.get(u, UNREACHABLE_U32)) for u in range(n)]
    bfs_exact_matches = sum(1 for a, b in zip(comb["bfs_cpu"], ref_bfs, strict=True) if int(a) == b)
    bfs_ooc_matches = sum(1 for a, b in zip(comb["bfs_ooc"], comb["bfs_cpu"], strict=True) if int(a) == int(b))
    bfs_gpu_matches = (
        sum(1 for a, b in zip(comb["bfs_gpu"], comb["bfs_cpu"], strict=True) if int(a) == int(b))
        if comb["bfs_gpu"] is not None
        else None
    )
    bfs_gpu_ooc_matches = (
        sum(1 for a, b in zip(comb["bfs_gpu_ooc"], comb["bfs_cpu"], strict=True) if int(a) == int(b))
        if comb.get("bfs_gpu_ooc") is not None
        else None
    )
    bfs_dist_matches = sum(1 for a, b in zip(comb["bfs_dist"], ref_bfs, strict=True) if int(a) == b)
    bfs_dist_gar_matches = sum(1 for a, b in zip(comb["bfs_dist_graphar"], ref_bfs, strict=True) if int(a) == b)

    # 2. SSSP (Dijkstra + Delta-Stepping across delta + OOC + GPU) vs SciPy float64 Dijkstra:
    ref_sssp = csgraph.dijkstra(csr_u, directed=False, indices=0)

    def sssp_max_diff(pred_list: list[float | None]) -> tuple[int, float, float]:
        reach_mismatch = 0
        diffs = []
        for idx, pv in enumerate(pred_list):
            rv = float(ref_sssp[idx])
            p_inf = pv is None or (isinstance(pv, float) and not np.isfinite(pv))
            r_inf = not np.isfinite(rv)
            if p_inf != r_inf:
                reach_mismatch += 1
            elif not r_inf and pv is not None:
                diffs.append(abs(float(pv) - rv))
        arr = np.asarray(diffs, dtype=np.float64) if diffs else np.zeros(1)
        return reach_mismatch, float(np.max(arr)), float(np.sqrt(np.mean(arr**2)))

    dijk_mis, dijk_linf, dijk_rmse = sssp_max_diff(comb["sssp_dijkstra_cpu"])
    delta_sweep = []
    for delta_val, scores in comb["sssp_deltas"]:
        mis, linf, rmse = sssp_max_diff(scores)
        delta_sweep.append(
            {
                "delta": round(float(delta_val), 3),
                "reachability_mismatches": mis,
                "max_abs_linf_vs_scipy_f64": linf,
                "rmse_vs_scipy_f64": rmse,
            }
        )
    ooc_sssp_mis, ooc_sssp_linf, _ = sssp_max_diff(comb["sssp_ooc"])
    gpu_sssp_linf = sssp_max_diff(comb["sssp_gpu"])[1] if comb["sssp_gpu"] is not None else None
    gpu_ooc_sssp_linf = sssp_max_diff(comb["sssp_gpu_ooc"])[1] if comb.get("sssp_gpu_ooc") is not None else None
    dist_sssp_mis, dist_sssp_linf, _ = sssp_max_diff(comb["sssp_dist"])
    dist_gar_sssp_mis, dist_gar_sssp_linf, _ = sssp_max_diff(comb["sssp_dist_graphar"])

    # 3. A* point-to-point shortest paths vs NetworkX Dijkstra:
    astar_exact = 0
    astar_max_err = 0.0
    for src, dst, ans in comb["astar_queries"]:
        has_nx = nx.has_path(G_u, int(src), int(dst))
        if not has_nx and ans is None:
            astar_exact += 1
        elif has_nx and ans is not None:
            ref_cost = float(nx.shortest_path_length(G_u, int(src), int(dst), weight="weight"))
            err = abs(float(ans[0]) - ref_cost)
            astar_max_err = max(astar_max_err, err)
            if err <= 1e-4:
                astar_exact += 1

    # 4. WCC & SCC partition isomorphism (`ARI == 1.000000` & exact component count):
    n_wcc_ref, wcc_ref = csgraph.connected_components(csr_u, directed=False)
    wcc_ari = float(adjusted_rand_score(wcc_ref, comb["wcc_cpu"]))
    wcc_ooc_exact = comb["wcc_cpu"] == comb["wcc_ooc_graphar"] and comb["wcc_cpu"] == comb["wcc_ooc_ipc"]
    wcc_gpu_ari = (
        float(adjusted_rand_score(wcc_ref, comb["wcc_gpu"])) if comb["wcc_gpu"] is not None else None
    )
    wcc_gpu_ooc_ari = (
        float(adjusted_rand_score(wcc_ref, comb["wcc_gpu_ooc"])) if comb.get("wcc_gpu_ooc") is not None else None
    )
    wcc_dist_ari = float(adjusted_rand_score(wcc_ref, comb["wcc_dist"]))
    wcc_dist_gar_ari = float(adjusted_rand_score(wcc_ref, comb["wcc_dist_graphar"]))

    scc_ig = G_ig_d.connected_components(mode="strong").membership
    scc_ari = float(adjusted_rand_score(scc_ig, comb["scc_cpu"]))
    scc_count_tg = len(set(comb["scc_cpu"]))
    scc_count_ig = len(set(scc_ig))

    # 5. DAG Toposort zero-violation check:
    pos_map = {int(node_id): rank for rank, node_id in enumerate(comb["toposort_cpu"])}
    dag_violations = sum(
        1 for u, v, _ in comb["dag_edges"] if pos_map[int(u)] >= pos_map[int(v)]
    )

    # 6. Kruskal Minimum Spanning Forest total weight vs NetworkX:
    mst_nx_edges = list(nx.minimum_spanning_edges(G_u, weight="weight", data=True))
    ref_mst_weight = sum(float(d["weight"]) for _, _, d in mst_nx_edges)
    tg_mst_weight = sum(float(w) for _, _, w in comb["mst_edges_cpu"])

    # 7. Articulation Points & Bridges exact set equality:
    ref_aps = sorted(int(u) for u in nx.articulation_points(G_u))
    tg_aps = sorted(int(u) for u in comb["articulation_points_cpu"])

    ref_bridges = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in nx.bridges(G_u))
    tg_bridges = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in comb["bridges_cpu"])

    # 8. K-Core exact vertex coreness:
    ref_kcore = G_ig_u.coreness()
    kcore_matches = sum(1 for a, b in zip(comb["k_core_cpu"], ref_kcore, strict=True) if int(a) == int(b))
    kcore_dist_matches = sum(1 for a, b in zip(comb["k_core_dist"], ref_kcore, strict=True) if int(a) == int(b))
    kcore_dist_gar_matches = sum(
        1 for a, b in zip(comb["k_core_dist_graphar"], ref_kcore, strict=True) if int(a) == int(b)
    )

    # 8b. LPA Distributed vs Single-Node CPU exact labels & modularity parity:
    lpa_dist_exact_labels = comb["lpa_labels_cpu"] == comb["lpa_labels_dist"]
    lpa_dist_modularity_diff = abs(float(comb["lpa_modularity_cpu"]) - float(comb["lpa_modularity_dist"]))

    # 9. Triangles & Clustering Coefficient:
    nx_tris_dict = nx.triangles(G_u)
    ref_per_node_tris = [int(nx_tris_dict[u]) for u in range(n)]
    ref_total_tris = sum(ref_per_node_tris) // 3
    tri_node_matches = sum(
        1 for a, b in zip(comb["per_node_triangles_cpu"], ref_per_node_tris, strict=True) if int(a) == b
    )
    tri_dist_node_matches = sum(
        1 for a, b in zip(comb["per_node_triangles_dist"], ref_per_node_tris, strict=True) if int(a) == b
    )
    cc_dist_vs_cpu = vector_error_metrics(comb["local_clustering_dist"], comb["local_clustering_cpu"])
    ref_avg_cc = float(nx.average_clustering(G_u))
    ref_trans = float(nx.transitivity(G_u))

    # 10. 2-Hop Subgraph InMemory vs DiskScanned GraphAr:
    sub_cmp = compare_edge_dicts(
        csr_dump_to_edge_dict(comb["subgraph_2hop_ooc"]),
        csr_dump_to_edge_dict(comb["subgraph_2hop_mem"]),
    )

    return {
        "num_nodes": n,
        "num_undirected_edges": len(G_u.edges()),
        "num_directed_edges": len(G_d.edges()),
        "num_dag_edges": len(comb["dag_edges"]),
        "bfs_exact_match_count": bfs_exact_matches,
        "bfs_ooc_exact_match_count": bfs_ooc_matches,
        "bfs_gpu_exact_match_count": bfs_gpu_matches,
        "bfs_gpu_ooc_exact_match_count": bfs_gpu_ooc_matches,
        "bfs_dist_exact_match_count": bfs_dist_matches,
        "bfs_dist_graphar_exact_match_count": bfs_dist_gar_matches,
        "sssp_dijkstra_reach_mismatches": dijk_mis,
        "sssp_dijkstra_max_abs_linf": dijk_linf,
        "sssp_dijkstra_rmse": dijk_rmse,
        "sssp_delta_sweep": delta_sweep,
        "sssp_ooc_max_abs_linf": ooc_sssp_linf,
        "sssp_gpu_max_abs_linf": gpu_sssp_linf,
        "sssp_gpu_ooc_max_abs_linf": gpu_ooc_sssp_linf,
        "sssp_dist_reach_mismatches": dist_sssp_mis,
        "sssp_dist_max_abs_linf": dist_sssp_linf,
        "sssp_dist_graphar_reach_mismatches": dist_gar_sssp_mis,
        "sssp_dist_graphar_max_abs_linf": dist_gar_sssp_linf,
        "astar_queries_total": len(comb["astar_queries"]),
        "astar_queries_exact": astar_exact,
        "astar_max_cost_err": astar_max_err,
        "wcc_num_components_ref": int(n_wcc_ref),
        "wcc_num_components_tg": len(set(comb["wcc_cpu"])),
        "wcc_ari": wcc_ari,
        "wcc_ooc_bitwise_equal": wcc_ooc_exact,
        "wcc_gpu_ari": wcc_gpu_ari,
        "wcc_gpu_ooc_ari": wcc_gpu_ooc_ari,
        "wcc_dist_ari": wcc_dist_ari,
        "wcc_dist_graphar_ari": wcc_dist_gar_ari,
        "scc_num_components_ref": scc_count_ig,
        "scc_num_components_tg": scc_count_tg,
        "scc_ari": scc_ari,
        "toposort_order_length": len(comb["toposort_cpu"]),
        "toposort_edge_violations": dag_violations,
        "mst_edge_count_ref": len(mst_nx_edges),
        "mst_edge_count_tg": len(comb["mst_edges_cpu"]),
        "mst_total_weight_ref": ref_mst_weight,
        "mst_total_weight_tg": tg_mst_weight,
        "mst_weight_rel_err": abs(tg_mst_weight - ref_mst_weight) / max(1e-12, ref_mst_weight),
        "articulation_points_count": len(ref_aps),
        "articulation_points_exact_equal": tg_aps == ref_aps,
        "bridges_count": len(ref_bridges),
        "bridges_exact_equal": tg_bridges == ref_bridges,
        "k_core_exact_match_count": kcore_matches,
        "k_core_dist_exact_match_count": kcore_dist_matches,
        "k_core_dist_graphar_exact_match_count": kcore_dist_gar_matches,
        "lpa_dist_exact_labels": lpa_dist_exact_labels,
        "lpa_dist_modularity_abs_diff": lpa_dist_modularity_diff,
        "triangles_total_ref": ref_total_tris,
        "triangles_total_cpu": int(comb["total_triangles_cpu"]),
        "triangles_total_gpu": comb["total_triangles_gpu"],
        "triangles_total_dist": int(comb["total_triangles_dist"]),
        "triangles_per_node_exact_matches": tri_node_matches,
        "triangles_dist_per_node_exact_matches": tri_dist_node_matches,
        "clustering_coeff_dist_vs_cpu": cc_dist_vs_cpu,
        "average_clustering_abs_err": abs(float(comb["average_clustering_cpu"]) - ref_avg_cc),
        "average_clustering_dist_abs_err": abs(float(comb["average_clustering_dist"]) - ref_avg_cc),
        "transitivity_abs_err": abs(float(comb["transitivity_cpu"]) - ref_trans),
        "transitivity_dist_abs_err": abs(float(comb["transitivity_dist"]) - ref_trans),
        "subgraph_2hop_ooc_vs_mem": sub_cmp,
    }


def evaluate_similarity_suite(sim: dict[str, Any]) -> dict[str, Any]:
    n = int(sim["num_nodes"])
    m = int(sim["num_features"])
    f_indptr = np.asarray(sim["feature_indptr"], dtype=np.int64)
    f_indices = np.asarray(sim["feature_indices"], dtype=np.int32)
    idf_w = np.asarray(sim["idf_weights"], dtype=np.float64)
    row_sums = np.asarray(sim["node_weight_sums"], dtype=np.float64)
    top_k = int(sim["top_k"])
    tau = float(sim["threshold_tau"])

    # Build weighted sparse incidence matrix in float64 (`B_w @ B_1^T` gives exact weighted intersection!):
    nnz = len(f_indices)
    B_one = sp.csr_matrix((np.ones(nnz, dtype=np.float64), f_indices, f_indptr), shape=(n, m))
    B_idf = sp.csr_matrix((idf_w[f_indices], f_indices, f_indptr), shape=(n, m))
    inter_dense = (B_idf @ B_one.T).toarray()
    np.fill_diagonal(inter_dense, 0.0)
    denom = row_sums[:, None] + row_sums[None, :] - inter_dense
    exact_j_mat = np.divide(inter_dense, denom, out=np.zeros_like(inter_dense), where=denom > 1e-15)

    def build_oracle_edge_dict(k_lim: int, thresh: float) -> dict[tuple[int, int], float]:
        oracle: dict[tuple[int, int], float] = {}
        for u in range(n):
            row = exact_j_mat[u]
            cands = np.flatnonzero(row >= thresh - 1e-12)
            # Match Rust f32 threshold semantics cleanly:
            valid = [(int(v), float(row[v])) for v in cands if np.float32(row[v]) >= np.float32(thresh)]
            valid.sort(key=lambda item: (-np.float32(item[1]), item[0]))
            for v, w in valid[:k_lim]:
                oracle[(u, v)] = w
        return oracle

    oracle_edges = build_oracle_edge_dict(top_k, tau)
    simd_edges = csr_dump_to_edge_dict(sim["jaccard_simd"])
    roaring_edges = csr_dump_to_edge_dict(sim["jaccard_roaring"])
    ooc_edges = csr_dump_to_edge_dict(sim["jaccard_ooc"])
    ring3_edges = csr_dump_to_edge_dict(sim["jaccard_ring3"])

    jaccard_parity = {
        "cpu_simd_vs_f64_oracle": compare_edge_dicts(simd_edges, oracle_edges),
        "cpu_roaring_vs_f64_oracle": compare_edge_dicts(roaring_edges, oracle_edges),
        "ooc_pingpong_vs_cpu_simd": compare_edge_dicts(ooc_edges, simd_edges),
        "flight_ring3_vs_cpu_simd": compare_edge_dicts(ring3_edges, simd_edges),
        "ring3_transmitted_bytes": int(sim["ring3_transmitted_bytes"]),
    }

    # Analytical float64 Projected Bipartite PPR Ground Truth (`Node -> Feature -> Node`):
    df = np.asarray(B_one.sum(axis=0)).ravel()
    inv_df = np.divide(1.0, df, out=np.zeros_like(df), where=df > 0)
    inv_du = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    # Transition `P_uv = sum_e (B[u,e] * w_e / d_u) * (B[v,e] / df_e)` -> `T = P^T`
    P_bi = (sp.diags(inv_du) @ B_idf @ sp.diags(inv_df) @ B_one.T).toarray()
    dangling_bi = (row_sums <= 0.0).astype(np.float64)
    s_bi = np.zeros(n, dtype=np.float64)
    for sid in sim["implicit_ppr_seeds"]:
        s_bi[int(sid)] += 1.0
    s_bi /= s_bi.sum()
    alpha_bi = 0.85
    M_bi = P_bi.T + np.outer(s_bi, dangling_bi)
    imp_analytical = np.linalg.solve(np.eye(n) - alpha_bi * M_bi, (1.0 - alpha_bi) * s_bi)
    implicit_ppr_metrics = vector_error_metrics(sim["implicit_ppr_nodes"], imp_analytical)
    implicit_ppr_dist_metrics = vector_error_metrics(sim["implicit_ppr_nodes_dist"], imp_analytical)
    implicit_ppr_dist_vs_cpu = vector_error_metrics(sim["implicit_ppr_nodes_dist"], sim["implicit_ppr_nodes"])

    mh_cpu_035 = next(
        csr_dump_to_edge_dict(pt["minhash_cpu_csr"])
        for pt in sim["minhash_curves"]
        if abs(float(pt["threshold_tau"]) - 0.35) < 1e-3
    )
    minhash_dist_vs_cpu = compare_edge_dicts(csr_dump_to_edge_dict(sim["minhash_dist_tau035"]), mh_cpu_035)

    # MinHash DOPH 64-Byte Sketch vs Exact Jaccard Pareto curve & scatter pairs:
    minhash_pareto = []
    scatter_pairs: list[tuple[float, float]] = []
    for pt in sim["minhash_curves"]:
        t_val = float(pt["threshold_tau"])
        ex_d = csr_dump_to_edge_dict(pt["exact_csr"])
        mh_cpu_d = csr_dump_to_edge_dict(pt["minhash_cpu_csr"])
        cmp_mh = compare_edge_dicts(mh_cpu_d, ex_d)

        # Evaluate actual Jaccard error across all edges emitted by MinHash at tau=0.20 for estimator scatter:
        est_diffs = []
        for (u, v), mh_est in mh_cpu_d.items():
            true_j = float(exact_j_mat[u, v])
            est_diffs.append(mh_est - true_j)
            if abs(t_val - 0.20) < 1e-3 and len(scatter_pairs) < 800:
                scatter_pairs.append((round(true_j, 4), round(mh_est, 4)))
        est_arr = np.asarray(est_diffs, dtype=np.float64) if est_diffs else np.zeros(1)

        gpu_parity = None
        if pt["minhash_gpu_csr"] is not None:
            gpu_parity = compare_edge_dicts(csr_dump_to_edge_dict(pt["minhash_gpu_csr"]), mh_cpu_d)

        minhash_pareto.append(
            {
                "threshold_tau": round(t_val, 2),
                "exact_ms": round(float(pt["exact_ms"]), 3),
                "minhash_cpu_ms": round(float(pt["minhash_cpu_ms"]), 3),
                "minhash_gpu_ms": round(float(pt["minhash_gpu_ms"]), 3)
                if pt["minhash_gpu_ms"] is not None
                else None,
                "topk_recall_vs_exact": cmp_mh["recall"],
                "topk_precision_vs_exact": cmp_mh["precision"],
                "estimator_bias": float(np.mean(est_arr)),
                "estimator_rmse": float(np.sqrt(np.mean(est_arr**2))),
                "cpu_vs_gpu_minhash_f1": gpu_parity["f1"] if gpu_parity is not None else None,
            }
        )

    # Dense Cosine KNN (`N = 2,000, D = 128`) vs float64 BLAS exact Cosine matrix:
    vn = int(sim["vec_num_nodes"])
    vd = int(sim["vec_dim"])
    V_raw = np.asarray(sim["vec_flat_normed"], dtype=np.float64).reshape(vn, vd)
    norms = np.linalg.norm(V_raw, axis=1, keepdims=True)
    V = np.divide(V_raw, norms, out=np.zeros_like(V_raw), where=norms > 1e-15)
    cos_mat = V @ V.T
    np.fill_diagonal(cos_mat, -2.0)
    cos_k = int(sim["cosine_top_k"])
    cos_tau = float(sim["cosine_tau"])

    cos_oracle: dict[tuple[int, int], float] = {}
    for u in range(vn):
        row = cos_mat[u]
        cands = np.flatnonzero(row >= cos_tau - 1e-7)
        valid = [(int(v), float(row[v])) for v in cands if np.float32(row[v]) >= np.float32(cos_tau)]
        valid.sort(key=lambda item: (-np.float32(item[1]), item[0]))
        for v, w in valid[:cos_k]:
            cos_oracle[(u, v)] = w

    cos_single_d = csr_dump_to_edge_dict(sim["cosine_single_tile"])
    cos_prime_d = csr_dump_to_edge_dict(sim["cosine_prime_multitile"])
    cos_dist_d = csr_dump_to_edge_dict(sim["cosine_dist"])
    cosine_parity: dict[str, Any] = {
        "single_tile_vs_f64_blas": compare_edge_dicts(cos_single_d, cos_oracle),
        "prime_multitile_vs_single_tile": compare_edge_dicts(cos_prime_d, cos_single_d),
        "dist_tcp3_vs_single_tile": compare_edge_dicts(cos_dist_d, cos_single_d),
        "dist_tcp3_vs_f64_blas": compare_edge_dicts(cos_dist_d, cos_oracle),
    }
    if sim["cosine_gpu"] is not None:
        cos_gpu_d = csr_dump_to_edge_dict(sim["cosine_gpu"])
        cosine_parity["gpu_wgpu_vs_cpu_simd"] = compare_edge_dicts(cos_gpu_d, cos_single_d)
        cosine_parity["gpu_wgpu_vs_f64_blas"] = compare_edge_dicts(cos_gpu_d, cos_oracle)

    return {
        "num_nodes": n,
        "num_features": m,
        "jaccard_parity": jaccard_parity,
        "implicit_ppr_vs_analytical_f64": implicit_ppr_metrics,
        "implicit_ppr_dist_vs_analytical_f64": implicit_ppr_dist_metrics,
        "implicit_ppr_dist_vs_cpu": implicit_ppr_dist_vs_cpu,
        "minhash_dist_tcp3_vs_cpu": minhash_dist_vs_cpu,
        "minhash_pareto": minhash_pareto,
        "minhash_scatter_sample": scatter_pairs,
        "cosine_parity": cosine_parity,
    }


def evaluate_sbm_suite(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for tr in trials:
        n = int(tr["num_nodes"])
        gt = [int(x) for x in tr["ground_truth"]]
        edges = [(int(u), int(v)) for u, v, _ in tr["edges"]]
        weights = [float(w) for _, _, w in tr["edges"]]

        G_ig = ig.Graph(n=n, edges=edges, directed=False)
        G_ig.es["weight"] = weights
        t0 = time.perf_counter()
        ig_part = G_ig.community_leiden(objective_function="modularity", weights="weight", resolution=1.0)
        ig_ms = (time.perf_counter() - t0) * 1000.0
        ig_labels = list(ig_part.membership)
        ig_q = float(ig_part.modularity)

        G_nx = nx.Graph()
        G_nx.add_nodes_from(range(n))
        for (u, v), w in zip(edges, weights, strict=True):
            G_nx.add_edge(u, v, weight=w)
        nx_comms = nx.community.louvain_communities(G_nx, weight="weight", resolution=1.0, seed=42)
        nx_labels = [0] * n
        for cid, comm in enumerate(nx_comms):
            for u in comm:
                nx_labels[int(u)] = cid
        nx_q = float(nx.community.modularity(G_nx, nx_comms, weight="weight"))

        def score_part(pred: list[int]) -> tuple[float, float]:
            return (
                float(adjusted_rand_score(gt, pred)),
                float(normalized_mutual_info_score(gt, pred)),
            )

        tg_leiden_ari, tg_leiden_nmi = score_part(tr["tg_leiden_mod_labels"])
        tg_cpm_ari, tg_cpm_nmi = score_part(tr["tg_leiden_cpm_labels"])
        tg_louvain_ari, tg_louvain_nmi = score_part(tr["tg_louvain_labels"])
        tg_lpa_ari, tg_lpa_nmi = score_part(tr["tg_lpa_labels"])
        ig_ari, ig_nmi = score_part(ig_labels)
        nx_ari, nx_nmi = score_part(nx_labels)

        results.append(
            {
                "mu": round(float(tr["mu"]), 2),
                "num_nodes": n,
                "num_edges": int(tr["num_edges_undirected"]),
                "tg_leiden_ari": round(tg_leiden_ari, 5),
                "tg_leiden_nmi": round(tg_leiden_nmi, 5),
                "tg_leiden_q": round(float(tr["tg_leiden_mod_q"]), 5),
                "tg_leiden_ms": round(float(tr["tg_leiden_mod_ms"]), 3),
                "tg_leiden_cpm_ari": round(tg_cpm_ari, 5),
                "tg_leiden_cpm_nmi": round(tg_cpm_nmi, 5),
                "tg_louvain_ari": round(tg_louvain_ari, 5),
                "tg_louvain_nmi": round(tg_louvain_nmi, 5),
                "tg_louvain_q": round(float(tr["tg_louvain_q"]), 5),
                "tg_lpa_ari": round(tg_lpa_ari, 5),
                "tg_lpa_nmi": round(tg_lpa_nmi, 5),
                "igraph_leiden_ari": round(ig_ari, 5),
                "igraph_leiden_nmi": round(ig_nmi, 5),
                "igraph_leiden_q": round(ig_q, 5),
                "igraph_leiden_ms": round(ig_ms, 3),
                "nx_louvain_ari": round(nx_ari, 5),
                "nx_louvain_nmi": round(nx_nmi, 5),
                "nx_louvain_q": round(nx_q, 5),
            }
        )
    return results


def main() -> None:
    if not RUST_JSON.exists():
        raise FileNotFoundError(
            f"Missing {RUST_JSON}; run `cargo run --manifest-path benchmarks/Cargo.toml --release --locked --example accuracy_eval --features gpu` first."
        )
    print(f"[accuracy_eval.py] Loading {RUST_JSON}...")
    with RUST_JSON.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    print("[accuracy_eval.py] 1/4 Evaluating IEEE-754 float64 Spectral & 7-Centrality Ground Truths...")
    spectral_res = evaluate_spectral_suite(payload["spectral"])

    print("[accuracy_eval.py] 2/4 Evaluating Discrete Combinatorial & Path/Tree Zero-Error Invariants...")
    comb_res = evaluate_combinatorial_suite(payload["combinatorial"])

    print("[accuracy_eval.py] 3/4 Evaluating Fused Similarity PPJoin, Flight Ring, MinHash & Cosine GEMM...")
    sim_res = evaluate_similarity_suite(payload["similarity"])

    print("[accuracy_eval.py] 4/4 Evaluating Planted-Partition SBM Community Recovery vs igraph & NetworkX...")
    sbm_res = evaluate_sbm_suite(payload["sbm_trials"])

    final_report = {
        "environment": {
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "networkx_version": nx.__version__,
            "igraph_version": ig.__version__,
            "rustworkx_version": rx.__version__,
            "sklearn_version": sklearn.__version__,
            "gpu_available": bool(payload["gpu_available"]),
        },
        "spectral": spectral_res,
        "combinatorial": comb_res,
        "similarity": sim_res,
        "sbm_community": sbm_res,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    print(f"[accuracy_eval.py] Wrote empirical accuracy results to {OUT_JSON}")

    # Remove temporary exchange workspace to conserve disk space:
    shutil.rmtree(WORKSPACE, ignore_errors=True)
    print(f"[accuracy_eval.py] Cleaned temporary workspace {WORKSPACE}")


if __name__ == "__main__":
    main()
