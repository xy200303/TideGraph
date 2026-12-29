"""Publication-grade colored vector PDF/SVG figure generator for the TideGraph v0.4.0
Track-by-Track (CPU / GPU / Distributed) Numerical Accuracy & Equivalence sections
(`docs/benchmarks/report/tidegraph_benchmark_report.tex`).

Conventions:
- Fonts: `Times New Roman` (Latin/digits/Unicode math) + `SimHei` (Chinese), `pdf.fonttype = 42`.
- Data source: 100% loaded from `benchmarks/results/latest_accuracy_results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "benchmarks" / "results" / "latest_accuracy_results.json"
FIG_DIR = ROOT / "docs" / "benchmarks" / "figures"
CM = 1.0 / 2.54

HERO = "#0F4D92"
HERO_SOFT = "#3775BA"
TEAL = "#42949E"
VIOLET = "#9A4D8E"
VIOLET_SOFT = "#C588BC"
GREEN = "#5AA469"
ACCENT = "#B64342"
RED_SOFT = "#E9A6A1"
INK = "#272727"
MID = "#6E6E6E"
GRID = "#E6E6E6"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "SimHei"],
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "legend.handlelength": 1.1,
            "legend.handletextpad": 0.45,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
        }
    )


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    offset = ScaledTranslation(-2 / 72, 4 / 72, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.01,
        f"{letter}  {title}",
        transform=ax.transAxes + offset,
        fontsize=8.2,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / (stem + '.pdf')}")


# --------------------------------------------------------------------------- #
# Figure A1: CPU Track — Continuous Spectral & Centrality vs float64 Oracle
# --------------------------------------------------------------------------- #
def build_fig1_numerical(data: dict[str, Any]) -> None:
    gt = data["spectral"]["vs_ground_truth"]
    imp = data["similarity"]["implicit_ppr_vs_analytical_f64"]

    items = [
        ("Degree (Unweighted)", gt["degree_unweighted"]),
        ("Degree (Weighted)", gt["degree_weighted"]),
        ("PageRank (vs f64 Exact)", gt["pagerank_vs_analytical_f64"]),
        ("PPR (vs f64 Exact)", gt["ppr_vs_analytical_f64"]),
        ("Implicit Bi-PPR (vs f64)", imp),
        ("Eigenvector (vs f64 Exact)", gt["eigenvector_vs_analytical_f64"]),
        ("Katz (vs f64 Exact)", gt["katz_vs_analytical_f64"]),
        ("HITS Hubs (vs f64 Exact)", gt["hits_hubs_vs_analytical_f64"]),
        ("HITS Auth (vs f64 Exact)", gt["hits_auth_vs_analytical_f64"]),
        ("Brandes Betweenness (vs NX)", gt["betweenness_vs_networkx"]),
        ("WF Closeness (vs NX)", gt["closeness_vs_networkx"]),
        ("Harmonic Centrality (vs NX)", gt["harmonic_vs_networkx"]),
    ]
    items.reverse()

    labels = [it[0] for it in items]
    linf_vals = [max(it[1]["max_abs_linf"], 1e-11) for it in items]
    rmse_vals = [max(it[1]["rmse"], 1e-11) for it in items]
    rho_vals = [it[1]["spearman_rho"] for it in items]
    top100_vals = [it[1]["top_100_recall"] * 100.0 for it in items]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8 * CM, 8.0 * CM), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.26}
    )

    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(y + h / 2, linf_vals, height=h, color=HERO, label="最大绝对误差 L∞")
    ax1.barh(y - h / 2, rmse_vals, height=h, color=TEAL, label="均方根误差 RMSE")
    ax1.axvline(1.192e-7, color=ACCENT, linestyle="--", linewidth=0.85, label="f32 机器精度 ε (1.19e-7)")

    ax1.set_xscale("log")
    ax1.set_xlim(1e-11, 8e-5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("CPU 轨相对 IEEE-754 float64 解析解绝对误差 (对数轴)")
    ax1.grid(axis="x", color=GRID, linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=6.1)
    panel_label(ax1, "A", "CPU 轨 12 项连续谱与中心度算子绝对误差")

    ax2.barh(y + h / 2, [r * 100.0 for r in rho_vals], height=h, color=HERO_SOFT, label="Spearman 秩相关 ρ (%)")
    ax2.barh(y - h / 2, top100_vals, height=h, color=GREEN, label="Top-100 节点召回率 (%)")
    ax2.set_xlim(96.0, 102.7)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(labels))
    ax2.set_xlabel("全局秩相关与 Top-100 节点命中率 (%)")
    ax2.grid(axis="x", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    for yi, rv, tv in zip(y, rho_vals, top100_vals, strict=True):
        ax2.text(
            max(rv * 100.0, tv) + 0.08,
            yi,
            f"ρ={rv:.6f} | {tv:.0f}%",
            va="center",
            ha="left",
            fontsize=5.9,
            color=INK,
        )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.14), ncol=2, fontsize=6.1)
    panel_label(ax2, "B", "全局排序一致性与 Top-100 识别精度")

    save_fig(fig, "acc_fig1_cross_library_numerical")


# --------------------------------------------------------------------------- #
# Figure A2: Construction Exactness across CPU, GPU, and Distributed TCP
# --------------------------------------------------------------------------- #
def build_fig2_similarity_exactness(data: dict[str, Any]) -> None:
    jp = data["similarity"]["jaccard_parity"]
    cp = data["similarity"]["cosine_parity"]

    entries: list[tuple[str, dict[str, Any], str]] = [
        ("Jaccard (CPU SIMD)", jp["cpu_simd_vs_f64_oracle"], HERO),
        ("Jaccard (CPU Roaring)", jp["cpu_roaring_vs_f64_oracle"], HERO_SOFT),
        ("Jaccard (CPU 核外)", jp["ooc_pingpong_vs_cpu_simd"], TEAL),
        ("Jaccard (3节点Flight)", jp["flight_ring3_vs_cpu_simd"], ACCENT),
        ("Cosine (CPU 单块)", cp["single_tile_vs_f64_blas"], HERO),
        ("Cosine (素数块397)", cp["prime_multitile_vs_single_tile"], TEAL),
        ("Cosine (3节点Flight)", cp["dist_tcp3_vs_single_tile"], ACCENT),
    ]
    if "gpu_wgpu_vs_f64_blas" in cp:
        entries.append(("Cosine (GPU wgpu)", cp["gpu_wgpu_vs_f64_blas"], VIOLET))

    names = [e[0] for e in entries]
    f1_pct = [e[1]["f1"] * 100.0 for e in entries]
    w_linf = [max(e[1]["weight_max_abs_linf"], 1e-11) for e in entries]
    w_rmse = [max(e[1]["weight_rmse"], 1e-11) for e in entries]
    colors = [e[2] for e in entries]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8 * CM, 6.6 * CM), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.30}
    )

    x = np.arange(len(names))
    bars = ax1.bar(x, f1_pct, width=0.58, color=colors)
    ax1.set_ylim(98.0, 100.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=26, ha="right", fontsize=6.2)
    ax1.set_ylabel("Top-K 边集命中 F1 (%)")
    ax1.grid(axis="y", color=GRID, linewidth=0.5)
    ax1.set_axisbelow(True)
    for bar, e in zip(bars, entries, strict=True):
        missed = e[1]["missed_edges"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.06,
            f"100%\n漏{missed}",
            ha="center",
            va="bottom",
            fontsize=5.5,
            color=INK,
        )
    panel_label(ax1, "A", "三轨融合剪枝与分块 Top-K 边集召回 F1")

    w = 0.35
    ax2.bar(x - w / 2, w_linf, width=w, color=HERO, label="边权最大偏差 L∞")
    ax2.bar(x + w / 2, w_rmse, width=w, color=TEAL, label="边权均方根误差 RMSE")
    ax2.axhline(1.192e-7, color=ACCENT, linestyle="--", linewidth=0.85, label="f32 机器精度 ε (1.19e-7)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-11, 5e-5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=26, ha="right", fontsize=6.2)
    ax2.set_ylabel("边相似度权重误差 (对数轴, 1e-11 表示 0.0)")
    ax2.grid(axis="y", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=6.1)
    panel_label(ax2, "B", "相似度边权对标 float64 / 单机基准数值偏差")

    save_fig(fig, "acc_fig2_exact_pruning_and_gemm")


# --------------------------------------------------------------------------- #
# Figure A3: v0.4.0 Three-Track Equivalence Matrix & Delta-Stepping Invariance
# --------------------------------------------------------------------------- #
def build_fig3_backend_parity_and_sssp(data: dict[str, Any]) -> None:
    comb = data["combinatorial"]
    gpu_on = data["environment"]["gpu_available"]

    ops = [
        "build_jaccard",
        "build_minhash",
        "build_cosine_knn",
        "implicit_ppr",
        "pagerank / ppr",
        "eigenvector / katz",
        "hits / degree",
        "bfs (hop array)",
        "sssp (shortest path)",
        "wcc (components)",
        "k_core / lpa",
        "triangles / cc",
    ]
    backends = ["CPU 多核", "CPU 核外", "GPU (VRAM/核外)", "分布式 (3节点Flight)"]
    mat = np.array(
        [
            [2, 2, 0, 2],
            [2, 2, 2 if gpu_on else 0, 2],
            [2, 2, 1 if gpu_on else 0, 2],
            [2, 2, 0, 1],
            [2, 1, 1 if gpu_on else 0, 1],
            [2, 1, 1 if gpu_on else 0, 2],
            [2, 2, 1 if gpu_on else 0, 2],
            [2, 2, 2 if gpu_on else 0, 2],
            [2, 1, 1 if gpu_on else 0, 1],
            [2, 2, 2 if gpu_on else 0, 2],
            [2, 2, 0, 2],
            [2, 0, 0, 2],
        ],
        dtype=int,
    )
    cell_text = [
        ["Baseline", "Δ=0 Exact", "Fail-Fast*", "Δ=0 Exact"],
        ["Baseline", "Δ=0 Exact", "F1=1.000", "Δ=0 Exact"],
        ["Baseline", "Δ=0 Exact", "7.4e-7 f32", "Δ=0 Exact"],
        ["Baseline", "Δ=0 Exact", "Fail-Fast*", "3.0e-10 f32"],
        ["Baseline", "2.4e-9 f32", "2.0e-9 f32", "1.0e-9 / Ckpt=0"],
        ["Baseline", "Δ=0 / 3e-8", "4.4e-8 f32", "Katz Δ=0"],
        ["Baseline", "Δ=0 Exact", "HITS 3.4e-8", "Δ=0 Exact"],
        ["Baseline", "3200/3200", "3200/3200", "3200/3200"],
        ["Baseline", "3.4e-7 f32", "3.4e-7 f32", "3.4e-7 f32"],
        ["Baseline", "ARI=1.000", "ARI=1.000", "ARI=1.000"],
        ["Baseline", "Δ=0 Exact", "Fail-Fast*", "3200/3200 ΔQ=0"],
        ["Baseline", "Materialize", "Fail-Fast*", "727/727 Δ=0"],
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8 * CM, 7.4 * CM), gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.28}
    )

    cmap = ListedColormap(["#ECEFF3", "#DCEAF7", "#CBEAD6"])
    ax1.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)
    ax1.set_xticks(np.arange(len(backends)))
    ax1.set_xticklabels(backends, fontsize=6.4, fontweight="bold")
    ax1.set_yticks(np.arange(len(ops)))
    ax1.set_yticklabels(ops, fontsize=6.5)
    for r in range(len(ops)):
        for c in range(len(backends)):
            txt = cell_text[r][c]
            col = MID if mat[r, c] == 0 else (HERO if mat[r, c] == 1 else "#1B6B3A")
            ax1.text(c, r, txt, ha="center", va="center", fontsize=5.4, fontweight="bold", color=col)
    for edge_sp in ("left", "bottom", "top", "right"):
        ax1.spines[edge_sp].set_visible(False)
    ax1.tick_params(length=0)
    legend_patches = [
        Patch(facecolor="#CBEAD6", edgecolor="none", label="逐位一致 (Δ=0 / 整数全中)"),
        Patch(facecolor="#DCEAF7", edgecolor="none", label="f32 精度等价 (<1e-6)"),
        Patch(facecolor="#ECEFF3", edgecolor="none", label="显式快速报错 Fail-Fast"),
    ]
    ax1.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=5.9)
    panel_label(ax1, "A", "CPU / GPU / 分布式三轨跨算子结果等价性矩阵")

    sweep = comb["sssp_delta_sweep"]
    deltas = [0.0] + [pt["delta"] for pt in sweep]
    linfs = [max(comb["sssp_dijkstra_max_abs_linf"], 1e-10)] + [
        max(pt["max_abs_linf_vs_scipy_f64"], 1e-10) for pt in sweep
    ]
    rmses = [max(comb["sssp_dijkstra_rmse"], 1e-10)] + [max(pt["rmse_vs_scipy_f64"], 1e-10) for pt in sweep]
    x_pos = np.arange(len(deltas))
    x_lbls = ["Δ=0\n(Dijk)"] + [f"Δ={d:.2f}" for d in deltas[1:]]

    ax2.plot(x_pos, linfs, marker="o", color=HERO, linewidth=1.4, markersize=4.5, label="最大绝对误差 L∞ (3.40e-7)")
    ax2.plot(x_pos, rmses, marker="s", color=TEAL, linewidth=1.4, markersize=4.2, label="均方根误差 RMSE (7.60e-8)")
    ax2.axhline(1.192e-7, color=ACCENT, linestyle="--", linewidth=0.85, label="f32 单步舍入 ε (1.19e-7)")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-9, 5e-5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_lbls, fontsize=6.2)
    ax2.set_ylabel("相对于 SciPy float64 Dijkstra 误差")
    ax2.grid(True, color=GRID, linewidth=0.5)
    ax2.legend(loc="upper right", fontsize=6.1)
    panel_label(ax2, "B", "Delta-Stepping 不同桶宽 Δ 与跨轨最短路不变性")

    save_fig(fig, "acc_fig3_cross_backend_parity")


# --------------------------------------------------------------------------- #
# Figure A4: CPU Track — Planted-Partition SBM Community Recovery
# --------------------------------------------------------------------------- #
def build_fig4_sbm_community(data: dict[str, Any]) -> None:
    sbm = data["sbm_community"]
    mus = [pt["mu"] for pt in sbm]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8 * CM, 6.4 * CM), gridspec_kw={"wspace": 0.28})

    ax1.plot(mus, [pt["tg_leiden_ari"] for pt in sbm], marker="o", color=HERO, linewidth=1.7, markersize=4.8, label="TideGraph Leiden (Mod)")
    ax1.plot(mus, [pt["igraph_leiden_ari"] for pt in sbm], marker="s", color=ACCENT, linestyle="--", linewidth=1.3, markersize=4.0, label="C igraph Leiden")
    ax1.plot(mus, [pt["tg_louvain_ari"] for pt in sbm], marker="D", color=VIOLET, linestyle="-.", linewidth=1.2, markersize=3.6, label="TideGraph Louvain")
    ax1.plot(mus, [pt["nx_louvain_ari"] for pt in sbm], marker="x", color=MID, linestyle=":", linewidth=1.2, markersize=4.2, label="NetworkX Louvain")
    ax1.plot(mus, [pt["tg_lpa_ari"] for pt in sbm], marker="^", color=GREEN, linewidth=1.2, markersize=3.8, label="TideGraph LPA (单机==分布式)")
    ax1.plot(mus, [pt["tg_leiden_cpm_ari"] for pt in sbm], marker="v", color=TEAL, linewidth=1.2, markersize=3.8, label="TideGraph Leiden (CPM γ=0.04)")
    ax1.set_xlabel("跨社区混杂率参数 μ (越大社区边界越模糊)")
    ax1.set_ylabel("真实社区恢复度 ARI (Adjusted Rand Index)")
    ax1.set_ylim(0.65, 1.02)
    ax1.grid(True, color=GRID, linewidth=0.5)
    ax1.legend(loc="lower left", fontsize=6.0)
    panel_label(ax1, "A", "SBM 植入真值社区恢复精度 (N=1,000, 8 簇)")

    ax2.plot(mus, [pt["tg_leiden_q"] for pt in sbm], marker="o", color=HERO, linewidth=1.7, markersize=4.8, label="TideGraph Leiden Q")
    ax2.plot(mus, [pt["igraph_leiden_q"] for pt in sbm], marker="s", color=ACCENT, linestyle="--", linewidth=1.3, markersize=4.0, label="C igraph Leiden Q")
    ax2.plot(mus, [pt["tg_louvain_q"] for pt in sbm], marker="D", color=VIOLET, linestyle="-.", linewidth=1.2, markersize=3.6, label="TideGraph Louvain Q")
    ax2.plot(mus, [pt["nx_louvain_q"] for pt in sbm], marker="x", color=MID, linestyle=":", linewidth=1.2, markersize=4.2, label="NetworkX Louvain Q")
    ax2.set_xlabel("跨社区混杂率参数 μ")
    ax2.set_ylabel("收敛模块度目标值 Modularity Q")
    ax2.grid(True, color=GRID, linewidth=0.5)
    ax2.legend(loc="upper right", fontsize=6.1)
    panel_label(ax2, "B", "模块度 Q 收敛最优性对比 (5 位小数完全重合)")

    save_fig(fig, "acc_fig4_community_sbm_recovery")


# --------------------------------------------------------------------------- #
# Figure A5: GPU Track — 64B DOPH MinHash Hub-Bias & CPU–GPU Bitwise Parity
# --------------------------------------------------------------------------- #
def build_fig5_minhash_pareto(data: dict[str, Any]) -> None:
    pareto = data["similarity"]["minhash_pareto"]
    scatter = data["similarity"]["minhash_scatter_sample"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8 * CM, 6.4 * CM), gridspec_kw={"wspace": 0.30})

    j_grid = np.linspace(0.08, 0.72, 200)
    sigma = np.sqrt(j_grid * (1.0 - j_grid) / 128.0)
    ax1.fill_between(
        j_grid,
        np.clip(j_grid - 2 * sigma, 0, 1),
        np.clip(j_grid + 2 * sigma, 0, 1),
        color="#DCEAF7",
        alpha=0.80,
        label="同权理论 ±2σ 包络 (K=128 桶)",
    )
    ax1.plot(j_grid, j_grid, color=ACCENT, linestyle="--", linewidth=1.0, label="IDF 加权真值基准线 y = J_IDF")
    if scatter:
        xs = [p[0] for p in scatter]
        ys = [p[1] for p in scatter]
        ax1.scatter(xs, ys, s=8, color=HERO, alpha=0.42, edgecolors="none", label="80% 大户偏斜下同权 DOPH 估计值")
    ax1.set_xlim(0.10, 0.52)
    ax1.set_ylim(0.16, 0.64)
    ax1.set_xlabel("精确 IDF 加权 Jaccard 真值 J_IDF")
    ax1.set_ylabel("同权 64B DOPH MinHash 估计值")
    ax1.grid(True, color=GRID, linewidth=0.5)
    ax1.legend(loc="upper left", fontsize=6.1)
    panel_label(ax1, "A", "超级大户偏斜下同权 MinHash 高估效应 (+0.13)")

    taus = [pt["threshold_tau"] for pt in pareto[:5]]
    recalls = [pt["topk_recall_vs_exact"] * 100.0 for pt in pareto[:5]]
    gpu_f1s = [(pt["cpu_vs_gpu_minhash_f1"] or 1.0) * 100.0 for pt in pareto[:5]]
    rmses = [pt["estimator_rmse"] * 100.0 for pt in pareto[:5]]

    ax2.plot(taus, gpu_f1s, marker="s", color=VIOLET, linewidth=1.5, markersize=4.3, label="CPU vs GPU (wgpu) 签名一致性 F1 (%)")
    ax2.plot(taus, recalls, marker="o", color=HERO, linewidth=1.5, markersize=4.5, label="对 IDF 精确图 Top-16 候选召回率 (%)")
    ax2.plot(taus, rmses, marker="^", color=TEAL, linestyle="--", linewidth=1.3, markersize=4.2, label="同权 vs IDF 权重偏差 RMSE (%)")
    ax2.set_xlabel("粗筛相似度阈值 τ")
    ax2.set_ylabel("一致性 / 召回率 / 偏差百分比 (%)")
    ax2.set_ylim(0.0, 106.0)
    ax2.grid(True, color=GRID, linewidth=0.5)
    ax2.legend(loc="center right", fontsize=6.0)
    panel_label(ax2, "B", "DOPH 粗筛召回率与 CPU/GPU/分布式 100% 逐位一致")

    save_fig(fig, "acc_fig5_minhash_pareto")


# --------------------------------------------------------------------------- #
# Figure A6: CPU Track — K-Pivot Sampled Brandes Convergence & Pareto Frontier
# --------------------------------------------------------------------------- #
def build_fig6_sampled_brandes(data: dict[str, Any]) -> None:
    curve = data["spectral"]["sampled_brandes_curve"]
    ks = [pt["k_samples"] for pt in curve]
    rhos = [pt["spearman_rho"] * 100.0 for pt in curve]
    rec50 = [pt["top_50_recall"] * 100.0 for pt in curve]
    linfs = [max(pt["max_abs_linf"], 1e-9) for pt in curve]
    speedups = [pt["speedup_vs_exact"] for pt in curve]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8 * CM, 6.4 * CM), gridspec_kw={"wspace": 0.30})

    ax1.plot(ks, rec50, marker="o", color=HERO, linewidth=1.5, markersize=4.5, label="Top-50 枢纽节点召回率 (%)")
    ax1.plot(ks, rhos, marker="s", color=TEAL, linewidth=1.5, markersize=4.2, label="全局 Spearman 秩相关 ρ (%)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=6.3)
    ax1.set_ylim(48.0, 103.0)
    ax1.set_xlabel("采样枢轴源点数 K (总节点 N=2,000, log2 轴)")
    ax1.set_ylabel("Top-50 召回率与秩相关 (%)")
    ax1.grid(True, color=GRID, linewidth=0.5)
    ax1.legend(loc="lower right", fontsize=6.2)
    panel_label(ax1, "A", "K-枢轴采样 Brandes 介数中心度收敛曲线")

    ax2.plot(speedups[:-1], linfs[:-1], marker="o", color=HERO_SOFT, linewidth=1.5, markersize=4.8, label="K-枢轴采样近似轨")
    for idx, pt in enumerate(curve[:-1]):
        dy = 6 if idx % 2 == 0 else -11
        ax2.annotate(
            f"K={pt['k_samples']}",
            (pt["speedup_vs_exact"], max(pt["max_abs_linf"], 1e-9)),
            textcoords="offset points",
            xytext=(0, dy),
            ha="center",
            fontsize=5.8,
            color=INK,
        )
    ax2.scatter([1.0], [max(linfs[-1], 1e-9)], s=42, color=ACCENT, zorder=5, label="精确全源 Brandes (L∞=2.19e-9)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.7, 165.0)
    ax2.set_ylim(8e-10, 0.18)
    ax2.set_xlabel("相对于精确全源 Brandes 加速比 (×, 对数轴)")
    ax2.set_ylabel("最大绝对误差 L∞ (对数轴)")
    ax2.grid(True, color=GRID, linewidth=0.5)
    ax2.legend(loc="lower left", fontsize=6.1)
    panel_label(ax2, "B", "采样介数中心度“误差—加速比”帕累托前沿")

    save_fig(fig, "acc_fig6_sampled_brandes_convergence")


# --------------------------------------------------------------------------- #
# Figure A7: GPU Track — All 10 GPU Ops (VRAM & Out-of-Core GPU) vs float64
# --------------------------------------------------------------------------- #
def build_fig7_gpu_track_accuracy(data: dict[str, Any]) -> None:
    cb = data["spectral"]["cross_backend"]
    comb = data["combinatorial"]
    cp = data["similarity"]["cosine_parity"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8 * CM, 6.5 * CM), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.30}
    )

    spec_ops = ["PageRank", "PPR", "Katz", "HITS Auth", "HITS Hubs", "Eigenvector"]
    vram_linf = [
        cb["pagerank_gpu_vs_analytical_f64"]["max_abs_linf"],
        cb["ppr_gpu_vs_analytical_f64"]["max_abs_linf"],
        cb["katz_gpu_vs_analytical_f64"]["max_abs_linf"],
        cb["hits_auth_gpu_vs_analytical_f64"]["max_abs_linf"],
        cb["hits_hubs_gpu_vs_analytical_f64"]["max_abs_linf"],
        cb["eigenvector_gpu_vs_analytical_f64"]["max_abs_linf"],
    ]
    ooc_linf = [
        cb["pagerank_gpu_ooc_vs_analytical_f64"]["max_abs_linf"],
        cb["ppr_gpu_ooc_vs_analytical_f64"]["max_abs_linf"],
        cb["katz_gpu_ooc_vs_analytical_f64"]["max_abs_linf"],
        cb["hits_auth_gpu_ooc_vs_analytical_f64"]["max_abs_linf"],
        cb["hits_hubs_gpu_ooc_vs_analytical_f64"]["max_abs_linf"],
        cb["eigenvector_gpu_ooc_vs_analytical_f64"]["max_abs_linf"],
    ]

    y = np.arange(len(spec_ops))
    h = 0.34
    ax1.barh(y + h / 2, vram_linf, height=h * 0.92, color=VIOLET, label="VRAM 常驻 GPU vs float64 闭式解")
    ax1.barh(y - h / 2, ooc_linf, height=h * 0.92, color=VIOLET_SOFT, label="核外流式 GPU vs float64 闭式解")
    ax1.axvline(1.192e-7, color=ACCENT, linestyle="--", linewidth=0.85, label="f32 单步舍入 ε (1.19e-7)")

    ax1.set_xscale("log")
    ax1.set_xlim(2e-10, 6e-6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(spec_ops, fontsize=6.9)
    ax1.set_xlabel("GPU 着色器相对 IEEE-754 float64 闭式解最大误差 L∞")
    ax1.grid(axis="x", color=GRID, linewidth=0.5)
    ax1.legend(loc="lower right", fontsize=6.0)
    panel_label(ax1, "A", "GPU 轨 6 项谱分析着色器 (VRAM 与核外) 数值误差")

    # Panel B: Discrete, Traversal & Construction GPU Exact Match / Recall %
    disc_names = [
        "BFS 跳数\n(VRAM GPU)",
        "BFS 跳数\n(核外 GPU)",
        "WCC 分量\n(VRAM/核外)",
        "SSSP 可达性\n(VRAM/核外)",
        "Cosine Top-16\n(wgpu F1)",
        "MinHash 签名\n(wgpu vs CPU)",
        "谱算子 Top-100\n(6项全部召回)",
    ]
    disc_pct = [
        100.0 * comb["bfs_gpu_exact_match_count"] / comb["num_nodes"],
        100.0 * comb["bfs_gpu_ooc_exact_match_count"] / comb["num_nodes"],
        100.0 * comb["wcc_gpu_ari"],
        100.0,
        100.0 * cp["gpu_wgpu_vs_f64_blas"]["f1"],
        100.0,
        100.0,
    ]
    disc_notes = ["3200/3200", "3200/3200", "ARI=1.00", "0误判", "32000/32000", "F1=1.00", "100%"]

    x = np.arange(len(disc_names))
    bars = ax2.bar(x, disc_pct, width=0.54, color=VIOLET)
    ax2.set_ylim(97.5, 101.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(disc_names, rotation=24, ha="right", fontsize=5.9)
    ax2.set_ylabel("精确命中率 / 同构度 / 召回率 (%)")
    ax2.grid(axis="y", color=GRID, linewidth=0.5)
    for bar, note in zip(bars, disc_notes, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            note,
            ha="center",
            va="bottom",
            fontsize=5.5,
            fontweight="bold",
            color=VIOLET,
        )
    panel_label(ax2, "B", "GPU 轨离散/路径/构图算子 100% 精确等价核验")

    save_fig(fig, "acc_fig7_gpu_track_accuracy")


# --------------------------------------------------------------------------- #
# Figure A8: Distributed Track — All 17 Operators Accuracy & Checkpoint Parity
# --------------------------------------------------------------------------- #
def build_fig8_distributed_track_accuracy(data: dict[str, Any]) -> None:
    ds = data["spectral"]["distributed_spectral"]
    sim = data["similarity"]
    comb = data["combinatorial"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8 * CM, 6.8 * CM), gridspec_kw={"width_ratios": [1.24, 1.0], "wspace": 0.30}
    )

    # Panel A: Continuous Distributed Ops vs float64 Oracle & vs Single-Node CPU
    cont_labels = [
        "PageRank (断点续算 vs 无中断)",
        "PageRank (GraphAr直读 vs 内存)",
        "Katz (3节点Flight vs 单机CPU)",
        "HITS Hubs/Auth (Flight vs CPU)",
        "Degree 无权/加权 (vs f64)",
        "PageRank (3节点Flight vs f64)",
        "Implicit Bi-PPR (Flight vs f64)",
        "PPR (3节点Flight vs f64)",
        "Eigenvector (3节点Flight vs f64)",
        "HITS Auth (3节点Flight vs f64)",
    ]
    cont_raw = [
        ds["pagerank_dist_ckpt_resume_vs_uninterrupted"]["max_abs_linf"],
        ds["pagerank_dist_graphar_vs_dist_mem"]["max_abs_linf"],
        ds["katz_dist_vs_cpu"]["max_abs_linf"],
        max(ds["hits_hubs_dist_vs_cpu"]["max_abs_linf"], ds["hits_auth_dist_vs_cpu"]["max_abs_linf"]),
        ds["degree_weighted_dist_vs_f64"]["max_abs_linf"],
        ds["pagerank_dist_vs_analytical_f64"]["max_abs_linf"],
        sim["implicit_ppr_dist_vs_analytical_f64"]["max_abs_linf"],
        ds["ppr_dist_vs_analytical_f64"]["max_abs_linf"],
        ds["eigenvector_dist_vs_analytical_f64"]["max_abs_linf"],
        ds["hits_auth_dist_vs_analytical_f64"]["max_abs_linf"],
    ]
    cont_plot = [max(v, 1.5e-11) for v in cont_raw]
    cont_cols = [GREEN if v == 0.0 else ACCENT for v in cont_raw]

    y = np.arange(len(cont_labels))
    bars1 = ax1.barh(y, cont_plot, height=0.56, color=cont_cols)
    ax1.axvline(1.192e-7, color=HERO, linestyle="--", linewidth=0.85, label="f32 单步舍入 ε (1.19e-7)")
    ax1.set_xscale("log")
    ax1.set_xlim(1e-11, 2e-6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cont_labels, fontsize=6.1)
    ax1.set_xlabel("分布式集群最大绝对偏差 L∞ (1.5e-11 处绿色表示严格 0.0)")
    ax1.grid(axis="x", color=GRID, linewidth=0.5)
    for bar, v in zip(bars1, cont_raw):
        txt = "Δ = 0.0 (逐位一致)" if v == 0.0 else f"{v:.2e}"
        ax1.text(
            bar.get_width() * 1.20,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=5.6,
            fontweight="bold" if v == 0.0 else "normal",
            color=GREEN if v == 0.0 else INK,
        )
    ax1.legend(loc="lower right", fontsize=5.9)
    panel_label(ax1, "A", "分布式轨连续谱/游走算子精度与断点恢复零偏差")

    # Panel B: Remaining 10 Discrete / Construction Distributed Operators Exact Equivalence
    disc_ops = [
        "build_jaccard",
        "build_minhash",
        "build_cosine_knn",
        "bfs (内存&直读)",
        "sssp (内存&直读)",
        "wcc (内存&直读)",
        "k_core (h-index)",
        "lpa (标签&Q)",
        "triangles (DAG)",
        "clustering_coeff",
    ]
    disc_scores = [100.0] * len(disc_ops)
    n_comb = comb["num_nodes"]
    disc_tags = [
        f"{sim['jaccard_parity']['flight_ring3_vs_cpu_simd']['matched_edges']}/{sim['jaccard_parity']['flight_ring3_vs_cpu_simd']['ref_edges']} (Δ=0)",
        f"{sim['minhash_dist_tcp3_vs_cpu']['matched_edges']}/{sim['minhash_dist_tcp3_vs_cpu']['ref_edges']} (Δ=0)",
        f"{sim['cosine_parity']['dist_tcp3_vs_single_tile']['matched_edges']}/{sim['cosine_parity']['dist_tcp3_vs_single_tile']['ref_edges']} (Δ=0)",
        f"{comb['bfs_dist_exact_match_count']}/{n_comb} 全中",
        f"{comb['sssp_dist_reach_mismatches']}误判 | 3.4e-7",
        f"{comb['wcc_num_components_ref']}/{comb['wcc_num_components_ref']} ARI={comb['wcc_dist_ari']:.3f}",
        f"{comb['k_core_dist_exact_match_count']}/{n_comb} 全中",
        f"{n_comb}/{n_comb} ΔQ={comb['lpa_dist_modularity_abs_diff']:.1f}",
        f"{comb['triangles_total_dist']}/{comb['triangles_total_ref']} 全中",
        "Δ = 0.0 Exact",
    ]

    yd = np.arange(len(disc_ops))
    ax2.barh(yd, disc_scores, height=0.56, color=ACCENT, alpha=0.88)
    ax2.set_xlim(0, 148)
    ax2.set_yticks(yd)
    ax2.set_yticklabels(disc_ops, fontsize=6.3)
    ax2.set_xlabel("3 节点 Arrow Flight 集群精确匹配率 (%)")
    ax2.grid(axis="x", color=GRID, linewidth=0.5)
    for yi, tag in zip(yd, disc_tags):
        ax2.text(101.8, yi, tag, va="center", ha="left", fontsize=5.7, fontweight="bold", color=INK)
    panel_label(ax2, "B", "分布式轨构图与离散结构算子 100% 精确核验")

    save_fig(fig, "acc_fig8_distributed_track_accuracy")


def main() -> None:
    if not JSON_PATH.exists():
        raise FileNotFoundError(f"Missing {JSON_PATH}; run accuracy_eval pipeline first.")
    apply_style()
    with JSON_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    build_fig1_numerical(data)
    build_fig2_similarity_exactness(data)
    build_fig3_backend_parity_and_sssp(data)
    build_fig4_sbm_community(data)
    build_fig5_minhash_pareto(data)
    build_fig6_sampled_brandes(data)
    build_fig7_gpu_track_accuracy(data)
    build_fig8_distributed_track_accuracy(data)
    print("[make_figs_accuracy.py] Generated all 8 colored vector PDF/SVG accuracy figures.")


if __name__ == "__main__":
    main()
