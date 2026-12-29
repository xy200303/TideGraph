"""Publication-grade styling primitives and headline/ingestion/construction figures (Figs 1-4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullLocator  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

from .data import FIG_DIR

CM = 1.0 / 2.54

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "violet_soft": "#C588BC",
    "red_strong": "#B64342",
    "red_soft": "#E9A6A1",
    "green_3": "#5AA469",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
}

HERO = PALETTE["blue_main"]
HERO_SOFT = PALETTE["blue_secondary"]
VIOLET = PALETTE["violet"]
VIOLET_SOFT = PALETTE["violet_soft"]
TEAL = PALETTE["teal"]
ACCENT = PALETTE["red_strong"]
RED_SOFT = PALETTE["red_soft"]
GREEN = PALETTE["green_3"]
BASE = PALETTE["neutral_light"]
BASE_EDGE = "#9A9A9A"
INK = PALETTE["neutral_black"]
MID = PALETTE["neutral_mid"]
GRID = "#E6E6E6"
BAND_BG = "#F3F5F9"
DASH = (0, (4, 3))


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "SimHei"],
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "legend.frameon": False,
            "legend.handlelength": 1.0,
            "legend.handletextpad": 0.45,
            "legend.borderaxespad": 0.2,
            "legend.labelspacing": 0.26,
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


def save_fig(fig: plt.Figure, stem: str, fig_dir: Path = FIG_DIR) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(fig_dir / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"[saved] {fig_dir / (stem + '.pdf')}")

# --------------------------------------------------------------------------- #
# Figure 1: Cover Headline Speedup Grouped by CPU / GPU / Distributed Tracks
# --------------------------------------------------------------------------- #
def build_fig1_headline(data: dict[str, Any]) -> None:
    r = data["rust"]
    p = data["python_competitors"]

    w2_20k_tg_idf = r["w2_jaccard_powerlaw"][2]["build_jaccard_idf_cpu"]["median_ms"]
    w2_20k_sp = p["w2_scipy_jaccard_powerlaw"][2]["scipy_full_jaccard_topk"]["median_ms"]
    r_jaccard_idf = w2_20k_sp / w2_20k_tg_idf

    r4_cpu = r["w4_analytics_100k"]["tidegraph_cpu"]
    r4_gpu = r["w4_analytics_100k"]["tidegraph_gpu_wgpu"]
    p4_ig = p["w4_analytics_100k"]["igraph"]

    r_hits_cpu = p4_ig["hits"]["median_ms"] / r4_cpu["hits"]["median_ms"]
    r_pr_cpu = p4_ig["pagerank"]["median_ms"] / r4_cpu["pagerank"]["median_ms"]
    r_bfs_cpu = p4_ig["bfs"]["median_ms"] / r4_cpu["bfs"]["median_ms"]
    r_leiden_cpu = p4_ig["leiden"]["median_ms"] / r4_cpu["leiden"]["median_ms"]
    r_knn_cpu = (
        p["w3_cosine_knn_20k_d256"]["sklearn_nearest_neighbors_njobs_all"]["median_ms"]
        / r["w3_cosine_knn_20k_d256"]["tidegraph_cosine_knn_cpu"]["median_ms"]
    )

    r_sssp_gpu = p4_ig["sssp"]["median_ms"] / r4_gpu["sssp"]["median_ms"]
    r_hits_gpu = p4_ig["hits"]["median_ms"] / r4_gpu["hits"]["median_ms"]
    r_mh_gpu_vs_cpu = (
        r["w2_jaccard_powerlaw"][3]["build_minhash_cpu"]["median_ms"]
        / r["w2_jaccard_powerlaw"][3]["build_minhash_gpu_wgpu"]["median_ms"]
    )

    w6_p3 = r["w6_distributed_track"]["tcp_worker_scaling"][1]  # P = 3 TCP workers
    w6_p4 = r["w6_distributed_track"]["tcp_worker_scaling"][2]  # P = 4 TCP workers
    r_dist_lpa = p4_ig["lpa"]["median_ms"] / w6_p3["lpa_100k"]["median_ms"]
    r_dist_hits = p4_ig["hits"]["median_ms"] / w6_p3["hits_100k_graphar"]["median_ms"]
    r_dist_knn = (
        r["w6_distributed_track"]["cosine_knn_10k_d128_cpu_baseline"]["median_ms"]
        / w6_p4["cosine_knn_10k_d128"]["median_ms"]
    )

    categories = [
        "20K 幂律\nJaccard-IDF",
        "100K\nHITS",
        "100K\nPageRank",
        "100K\nBFS",
        "100K\nLeiden",
        "20K×256\n余弦 KNN",
        "100K SSSP\n(wgpu)",
        "100K HITS\n(wgpu)",
        "40K MinHash\n(vs 16T CPU)",
        "100K LPA\n(3节点集群)",
        "100K HITS\n(3节点直读)",
        "10K×128 KNN\n(4节点vs单机)",
    ]
    ratios = [
        r_jaccard_idf,
        r_hits_cpu,
        r_pr_cpu,
        r_bfs_cpu,
        r_leiden_cpu,
        r_knn_cpu,
        r_sssp_gpu,
        r_hits_gpu,
        r_mh_gpu_vs_cpu,
        r_dist_lpa,
        r_dist_hits,
        r_dist_knn,
    ]
    colors = [HERO] * 6 + [VIOLET] * 3 + [ACCENT] * 3

    fig, ax = plt.subplots(figsize=(16.5 * CM, 5.8 * CM))
    x = np.arange(len(categories))
    ax.axvspan(-0.5, 5.5, color="#F2F6FB", zorder=0)
    ax.axvspan(5.5, 8.5, color="#F8F2FA", zorder=0)
    ax.axvspan(8.5, 11.5, color="#FCF3F2", zorder=0)

    bars = ax.bar(x, ratios, width=0.52, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.7, 420)
    ax.axhline(1.0, color=INK, linewidth=0.7, linestyle=DASH, zorder=2)

    for bar, v, c in zip(bars, ratios, colors):
        label_str = f"{v:.1f}×" if v >= 10 else f"{v:.2f}×"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.15,
            label_str,
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=c,
        )

    legend_handles = [
        Patch(facecolor=HERO, label="第一轨：CPU 多核/SIMD 轨 (vs SciPy/igraph/sklearn)"),
        Patch(facecolor=VIOLET, label="第二轨：物理 GPU 着色器轨 (Radeon 780M wgpu)"),
        Patch(facecolor=ACCENT, label="第三轨：Arrow Flight 分布式轨 (tidegraphd 集群)"),
    ]
    ax.legend(
        handles=legend_handles,
        bbox_to_anchor=(0.5, 1.02),
        loc="lower center",
        ncol=3,
        fontsize=6.5,
        columnspacing=0.9,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=6.2)
    ax.set_xlim(-0.55, len(categories) - 0.45)
    ax.set_ylabel("相对对比基线加速比（×，对数轴）")
    ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}×"))
    ax.grid(axis="y", color=GRID, linewidth=0.45, zorder=0)
    save_fig(fig, "fig1_headline_speedup")


# --------------------------------------------------------------------------- #
# Figure 2: CPU Track — Ingestion Latency (a) & Topology Memory Footprint (b)
# --------------------------------------------------------------------------- #
def build_fig2_ingestion(data: dict[str, Any]) -> None:
    w1_r = data["rust"]["w1_ingestion_100k"]
    w1_p = data["python_competitors"]["w1_ingestion_100k"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.2 * CM, 6.1 * CM), gridspec_kw={"width_ratios": [1.16, 1.0]}
    )

    labels_a = [
        "NetworkX 3.6 (CSV)",
        "igraph 1.0 (C CSV)",
        "rustworkx 0.18 (CSV)",
        "TideGraph import_csv",
        "TideGraph import_graphar",
        "TideGraph import_ipc_mmap",
        "TideGraph scan_graphar (<1MB)",
    ]
    vals_a = [
        w1_p["networkx_from_csv"]["median_ms"],
        w1_p["igraph_csv_tuplelist"]["median_ms"],
        w1_p["rustworkx_from_csv"]["median_ms"],
        w1_r["tidegraph_import_csv_directed"]["median_ms"],
        w1_r["tidegraph_import_graphar"]["median_ms"],
        w1_r["tidegraph_import_ipc_mmap"]["median_ms"],
        w1_r["tidegraph_scan_graphar_lazy"]["median_ms"],
    ]
    cols_a = [BASE, BASE, BASE, HERO, HERO_SOFT, HERO_SOFT, TEAL]
    edges_a = [BASE_EDGE, BASE_EDGE, BASE_EDGE, HERO, HERO_SOFT, HERO_SOFT, TEAL]

    y_pos = np.arange(len(labels_a))
    bars_a = ax1.barh(y_pos, vals_a, height=0.56, color=cols_a, edgecolor=edges_a, linewidth=0.45, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(0.18, 42000)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_a, fontsize=6.8)
    ax1.set_xlabel("图加载 / 挂载中位数耗时（ms，对数轴）")
    ax1.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.grid(axis="x", color=GRID, linewidth=0.45, zorder=0)

    for i, (bar, v) in enumerate(zip(bars_a, vals_a)):
        txt_col = INK if i >= 3 else MID
        weight = "bold" if i in (3, 6) else "normal"
        txt = f"{v:,.2f} ms" if v < 100 else f"{v:,.1f} ms"
        ax1.text(
            v * 1.18,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=6.6,
            color=txt_col,
            fontweight=weight,
        )
    panel_label(ax1, "a", "100K 节点 / 1M 边加载与挂载延迟")

    labels_b = [
        "NX 3.6\n字典",
        "igraph\n(C)",
        "rx 0.18\n链表",
        "pg 0.8\n链表",
        "TG v0.4\nCSR",
        "TG v0.4\nscan",
        "TG 分布式\n4节点/单机",
    ]
    vals_b = [
        320.0,
        31.5,
        24.0,
        w1_r["petgraph_adj_ram_mb"],
        w1_r["tidegraph_csr_ram_mb"],
        w1_r["tidegraph_scan_catalog_ram_mb"],
        w1_r["tidegraph_csr_ram_mb"] / 4.0,
    ]
    cols_b = [BASE, BASE, BASE, BASE, HERO, TEAL, ACCENT]
    edges_b = [BASE_EDGE, BASE_EDGE, BASE_EDGE, BASE_EDGE, HERO, TEAL, ACCENT]

    x_pos = np.arange(len(labels_b))
    bars_b = ax2.bar(x_pos, vals_b, width=0.52, color=cols_b, edgecolor=edges_b, linewidth=0.45, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(0.008, 1100)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels_b, fontsize=6.1)
    ax2.set_ylabel("单进程常驻拓扑内存（MB，对数轴）")
    ax2.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
    ax2.grid(axis="y", color=GRID, linewidth=0.45, zorder=0)

    for i, (bar, v) in enumerate(zip(bars_b, vals_b)):
        txt = f">{v:.0f}" if i == 0 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")
        col = HERO if i == 4 else (TEAL if i == 5 else (ACCENT if i == 6 else MID))
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.25,
            txt,
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold" if i >= 4 else "normal",
            color=col,
        )
    panel_label(ax2, "b", "拓扑常驻内存（含核外与分布式 1/P 分片）")

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig2_ingestion_and_ram")


# --------------------------------------------------------------------------- #
# Figure 3: CPU & GPU Construction — Power-Law Jaccard Scaling & Memory Wall
# --------------------------------------------------------------------------- #
def build_fig3_powerlaw_jaccard(data: dict[str, Any]) -> None:
    w2_r = data["rust"]["w2_jaccard_powerlaw"]
    w2_p = data["python_competitors"]["w2_scipy_jaccard_powerlaw"]

    x_r = np.array([0.0, 1.0, 2.0, 3.0])
    x_sp = np.array([0.0, 1.0, 2.0])

    tg_idf = [row["build_jaccard_idf_cpu"]["median_ms"] for row in w2_r]
    tg_unw = [row["build_jaccard_unweighted_cpu"]["median_ms"] for row in w2_r[:3]]
    tg_mh_cpu = [row["build_minhash_cpu"]["median_ms"] for row in w2_r]
    tg_mh_gpu = [row["build_minhash_gpu_wgpu"]["median_ms"] for row in w2_r]
    tg_mem = [row["topk_workspace_mb"] for row in w2_r]

    sp_full = [row["scipy_full_jaccard_topk"]["median_ms"] for row in w2_p]
    sp_gemm = [row["scipy_gemm_only"]["median_ms"] for row in w2_p]
    sp_mem = [row["raw_gemm_ram_mb"] for row in w2_p]

    ratio_idf_20k = sp_full[2] / tg_idf[2]
    ratio_unw_20k = sp_full[2] / tg_unw[2]
    ratio_gpu_40k = tg_mh_cpu[3] / tg_mh_gpu[3]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2 * CM, 6.5 * CM))

    ax1.plot(x_sp, sp_full, color=ACCENT, lw=1.5, marker="D", markersize=4.4, label="SciPy B@B.T+TopK")
    ax1.plot(x_sp, sp_gemm, color=RED_SOFT, lw=1.2, linestyle="--", marker="d", markersize=3.9, label="SciPy 裸 B@B.T")
    ax1.plot(x_r, tg_mh_cpu, color=MID, lw=1.3, linestyle="-.", marker="^", markersize=4.1, label="TG MinHash (CPU)")
    ax1.plot(x_r[:3], tg_unw, color=HERO_SOFT, lw=1.35, linestyle="--", marker="s", markersize=3.9, label="TG Jaccard (无权)")
    ax1.plot(x_r, tg_mh_gpu, color=VIOLET, lw=1.5, marker="o", markersize=4.1, label="TG MinHash (wgpu)")
    ax1.plot(x_r, tg_idf, color=HERO, lw=1.8, marker="o", markersize=4.7, label="TG Jaccard (IDF)")

    ax1.annotate(
        "",
        xy=(2.0, tg_idf[2] * 1.14),
        xytext=(2.0, sp_full[2] * 0.88),
        arrowprops={"arrowstyle": "<|-|>", "color": ACCENT, "lw": 0.85, "mutation_scale": 6},
    )
    ax1.text(
        2.09,
        9600.0,
        f"快 {ratio_idf_20k:.1f}×\n(同权 {ratio_unw_20k:.1f}×)",
        fontsize=6.6,
        fontweight="bold",
        color=ACCENT,
        ha="left",
        va="center",
    )

    ax1.annotate(
        "",
        xy=(3.0, tg_mh_gpu[3] * 1.08),
        xytext=(3.0, tg_mh_cpu[3] * 0.92),
        arrowprops={"arrowstyle": "<|-|>", "color": VIOLET, "lw": 0.85, "mutation_scale": 6},
    )
    ax1.text(
        3.08,
        2150.0,
        f"wgpu\n{ratio_gpu_40k:.2f}×",
        fontsize=6.5,
        fontweight="bold",
        color=VIOLET,
        ha="left",
        va="center",
    )

    ax1.set_yscale("log")
    ax1.set_ylim(5, 240000)
    ax1.set_xlim(-0.26, 3.65)
    ax1.set_xticks(x_r)
    ax1.set_xticklabels(["5K\n(12.5M对)", "10K\n(50M对)", "20K\n(200M对)", "40K\n(800M对)"], fontsize=6.6)
    ax1.set_xlabel("节点规模 N（倍增对数轴，括号为候选对数）")
    ax1.set_ylabel("端到端构图耗时（ms，对数轴）")
    ax1.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax1.yaxis.set_minor_locator(NullLocator())
    ax1.grid(True, color=GRID, linewidth=0.45, zorder=0)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.1, columnspacing=0.8)
    panel_label(ax1, "a", "80% 超级大户偏斜下构图延迟扩展曲线")

    ax2.plot(x_sp, sp_mem, color=ACCENT, lw=1.6, marker="D", markersize=4.5, label="SciPy B@B.T 物化非零元 (实测)")
    ax2.plot(
        [2.0, 3.0],
        [sp_mem[2], sp_mem[2] * 4.0],
        color=ACCENT,
        lw=1.2,
        linestyle=":",
        marker="D",
        markersize=4.2,
        markerfacecolor="white",
        label="SciPy 40K 理论外推 (12.1 GB)",
    )
    ax2.plot(x_r, tg_mem, color=HERO, lw=2.0, marker="o", markersize=4.7, label="TideGraph 分块小顶堆 O(BK) = 1.22 MB")
    ax2.fill_between(x_r, 0.5, tg_mem, color=HERO, alpha=0.08)

    for xv, mv in zip(x_sp, sp_mem):
        ax2.text(xv, mv * 1.25, f"{mv:,.0f} MB", ha="center", va="bottom", fontsize=6.7, color=ACCENT, fontweight="bold")
    ax2.text(3.0, sp_mem[2] * 4.0 * 1.22, "12.1 GB", ha="center", va="bottom", fontsize=6.7, color=ACCENT)
    ax2.text(0.88, 1.65, "恒定 1.22 MB (5K×32×8B)", ha="center", va="bottom", fontsize=6.6, color=HERO, fontweight="bold")

    ax2.annotate(
        "",
        xy=(2.0, tg_mem[2] * 1.18),
        xytext=(2.0, sp_mem[2] * 0.85),
        arrowprops={"arrowstyle": "<|-|>", "color": ACCENT, "lw": 0.85, "mutation_scale": 6},
    )
    ax2.text(2.12, 58.0, "内存降低\n÷2,485", fontsize=7.1, fontweight="bold", color=ACCENT, ha="left", va="center")

    ax2.set_yscale("log")
    ax2.set_ylim(0.5, 180000)
    ax2.set_xlim(-0.28, 3.32)
    ax2.set_xticks(x_r)
    ax2.set_xticklabels(["5K", "10K", "20K", "40K"])
    ax2.set_xlabel("节点规模 N（倍增对数轴）")
    ax2.set_ylabel("中间工作集峰值内存（MB，对数轴）")
    ax2.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000, 100000]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
    ax2.grid(True, color=GRID, linewidth=0.45, zorder=0)
    ax2.legend(loc="upper left", fontsize=6.2)
    panel_label(ax2, "b", "防团爆炸：中间峰值工作集内存对比")

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig3_powerlaw_jaccard_scaling")


# --------------------------------------------------------------------------- #
# Figure 4: CPU Track — Dense Cosine KNN Latency & Memory Wall Elimination
# --------------------------------------------------------------------------- #
def build_fig4_cosine_knn(data: dict[str, Any]) -> None:
    w3_r = data["rust"]["w3_cosine_knn_20k_d256"]
    w3_p = data["python_competitors"]["w3_cosine_knn_20k_d256"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0 * CM, 5.7 * CM))

    methods = [
        "NumPy 2.3.5\nOpenBLAS X@X.T\n+ argpartition",
        "scikit-learn 1.9\nNearestNeighbors\n(n_jobs=-1)",
        "TideGraph v0.4\npulp AVX-512\nL2 分块融合堆",
    ]
    latencies = [
        w3_p["numpy_openblas_full_gemm"]["median_ms"] / 1000.0,
        w3_p["sklearn_nearest_neighbors_njobs_all"]["median_ms"] / 1000.0,
        w3_r["tidegraph_cosine_knn_cpu"]["median_ms"] / 1000.0,
    ]
    mems = [
        w3_p["numpy_dense_matrix_ram_mb"],
        1530.0,
        w3_r["tidegraph_peak_tile_heap_mb"],
    ]
    ratio_sk = latencies[1] / latencies[2]
    cols = [BASE, BASE, HERO]
    edges = [BASE_EDGE, BASE_EDGE, HERO]

    x = np.arange(len(methods))
    b1 = ax1.bar(x, latencies, width=0.45, color=cols, edgecolor=edges, linewidth=0.5, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=6.7)
    ax1.set_ylim(0, 11.8)
    ax1.set_ylabel("端到端构图耗时（s，越低越优）")
    ax1.yaxis.set_major_locator(MaxNLocator(5))
    ax1.grid(axis="y", color=GRID, linewidth=0.45, zorder=0)

    for i, (bar, v) in enumerate(zip(b1, latencies)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.24,
            f"{v:.2f} s",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold" if i == 2 else "normal",
            color=HERO if i == 2 else MID,
        )

    ax1.annotate(
        "",
        xy=(2.0, latencies[2] + 1.15),
        xytext=(0.8, latencies[1] + 0.65),
        arrowprops={"arrowstyle": "->", "color": ACCENT, "lw": 0.85},
    )
    ax1.text(
        1.52,
        6.8,
        f"提速 {ratio_sk:.2f}×\n（消除 3 GB 主存往返）",
        fontsize=6.7,
        fontweight="bold",
        color=ACCENT,
        ha="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.90},
    )
    panel_label(ax1, "a", "20,000 × 256 稠密向量 Top-32 余弦构图延迟")

    b2 = ax2.bar(x, mems, width=0.45, color=cols, edgecolor=edges, linewidth=0.5, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(0.4, 7500)
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=6.7)
    ax2.set_ylabel("峰值中间矩阵/堆内存（MB，对数轴）")
    ax2.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
    ax2.grid(axis="y", color=GRID, linewidth=0.45, zorder=0)

    for i, (bar, v) in enumerate(zip(b2, mems)):
        lbl = f">{v:,.0f} MB" if i == 1 else (f"{v:,.1f} MB" if v > 10 else f"{v:.2f} MB")
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.26,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if i == 2 else "normal",
            color=HERO if i == 2 else MID,
        )

    ax2.annotate(
        "",
        xy=(1.96, mems[2] * 2.5),
        xytext=(1.18, mems[1] * 0.78),
        arrowprops={"arrowstyle": "->", "color": ACCENT, "lw": 0.85},
    )
    ax2.text(
        1.78,
        72.0,
        "内存缩减\n÷1,234",
        fontsize=7.1,
        fontweight="bold",
        color=ACCENT,
        ha="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.9, "alpha": 0.90},
    )
    panel_label(ax2, "b", "L2 微块原地建堆 vs O(N²) 全矩阵物化")

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig4_cosine_knn_comparison")
