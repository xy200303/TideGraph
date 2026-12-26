"""Generates Figure 11 (`fig11_ergm_accuracy_and_scaling.{pdf,svg}`):
Empirical scaling, memory-wall comparison, and Raftery Horvitz-Thompson Case-Control
convergence of TideGraph's native 64B-CSR Exponential Random Graph Model (`ergm_fit`).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "benchmarks" / "results" / "latest_ergm_results.json"
PDF_OUT = ROOT / "docs" / "benchmarks" / "figures" / "fig11_ergm_accuracy_and_scaling.pdf"
SVG_OUT = ROOT / "docs" / "benchmarks" / "figures" / "fig11_ergm_accuracy_and_scaling.svg"
CM = 1.0 / 2.54

HERO = "#0F4D92"
HERO_NEW = "#3775BA"
TEAL = "#42949E"
CRIMSON = "#B64342"
AMBER = "#C87D28"
INK = "#272727"
GRID = "#E6E6E6"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "SimHei"],
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.3,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    scaling = data["scaling_4term_curved"]
    ratios = data["case_control_ratio_convergence_n2000"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16.5 * CM, 7.5 * CM),
        gridspec_kw={"width_ratios": [1.10, 1.0], "wspace": 0.42},
    )

    # Panel (a): Scaling from N = 500 to N = 100,000 (5 Billion dyads)
    ns = np.array([r["num_nodes"] for r in scaling], dtype=float)
    samp_ms = np.array([r["sampled_mple_ms"] for r in scaling], dtype=float)
    dense_ram_gb = np.array([r["dense_r_matrix_mb"] / 1024.0 for r in scaling], dtype=float)
    tg_ram_mb = np.array([r["sampled_workspace_mb"] for r in scaling], dtype=float)

    ex_rows = [r for r in scaling if r["exact_mple_ms"] is not None]
    ex_ns = np.array([r["num_nodes"] for r in ex_rows], dtype=float)
    ex_ms = np.array([r["exact_mple_ms"] for r in ex_rows], dtype=float)

    ax1.plot(
        ns,
        samp_ms,
        marker="o",
        markersize=4.5,
        linewidth=1.6,
        color=HERO,
        label="TideGraph Sampled MPLE (Raftery IPW, O(|E|·d))",
        zorder=4,
    )
    ax1.plot(
        ex_ns,
        ex_ms,
        marker="s",
        markersize=4.5,
        linewidth=1.4,
        linestyle="--",
        color=CRIMSON,
        label="TideGraph Exact MPLE (100% O(N²) 点对)",
        zorder=4,
    )

    # Quadratic O(N^2) projection line from N=2000 exact MPLE to show intractable full-dyad wall
    proj_ns = np.array([2_000.0, 5_000.0, 20_000.0, 50_000.0, 100_000.0])
    proj_ms = ex_ms[-1] * (proj_ns / 2_000.0) ** 2
    ax1.plot(
        proj_ns,
        proj_ms,
        linestyle=":",
        linewidth=1.1,
        color=CRIMSON,
        alpha=0.65,
        label="全点对 O(N²) 外推 (100K 需 223.5 GiB 矩阵)",
        zorder=2,
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(5.0, 1.8e6)
    ax1.set_xlabel("网络节点规模 N (4 项弯曲 ERGM 模型)", color=INK)
    ax1.set_ylabel("拟合耗时 (ms, 对数坐标)", color=INK)
    ax1.set_title("(a) 原生 CSR ERGM 线性扩展至 10 万点 (50 亿点对)", pad=7, color=INK)
    ax1.grid(True, which="major", color=GRID, linewidth=0.5, zorder=0)
    ax1.legend(loc="upper left", frameon=False, fontsize=6.1)

    # Annotate N=100,000 in the clean whitespace pocket between the two curves
    r_100k = scaling[-1]
    ax1.annotate(
        f"N=100K (50 亿点对)\n{r_100k['sampled_mple_ms']:.0f} ms | {tg_ram_mb[-1]:.1f} MB\n(稠密矩阵需 {dense_ram_gb[-1]:.0f} GiB)",
        xy=(ns[-1], samp_ms[-1]),
        xytext=(5_800.0, 2_300.0),
        arrowprops={"arrowstyle": "->", "color": HERO, "lw": 0.75},
        fontsize=6.1,
        fontweight="bold",
        color=HERO,
    )

    # Panel (b): Raftery Horvitz-Thompson Case-Control convergence at N = 2,000 (categorical even spacing)
    m_raw = [int(r["neg_sample_ratio"]) for r in ratios]
    x_idx = np.arange(len(ratios), dtype=float)
    errs = np.array([r["theta_linf_vs_exact"] for r in ratios], dtype=float)
    spds = np.array([r["speedup_vs_exact"] for r in ratios], dtype=float)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_linewidth(0.6)

    l1 = ax2.plot(
        x_idx,
        errs,
        marker="o",
        markersize=4.5,
        linewidth=1.6,
        color=TEAL,
        label="相对 Exact MPLE 参数误差 ||Δθ||_∞ (左轴)",
        zorder=4,
    )
    l2 = ax2_r.plot(
        x_idx,
        spds,
        marker="^",
        markersize=4.5,
        linewidth=1.4,
        linestyle="--",
        color=AMBER,
        label="相对 Exact MPLE 实测加速比 (右轴)",
        zorder=3,
    )

    ax2.set_xlim(-0.35, len(ratios) - 0.55)
    ax2.set_ylim(0.010, 0.152)
    ax2_r.set_ylim(0.0, 28.5)
    ax2.set_xlabel("负正采样比 m (N = 2,000, 199.9 万总点对)", color=INK)
    ax2.set_ylabel("参数无穷范数偏差 ||Δθ||_∞", color=TEAL)
    ax2_r.set_ylabel("加速比 (Exact / Sampled)", color=AMBER)
    ax2.set_title("(b) Raftery 逆概率加权负采样收敛与加速比", pad=7, color=INK)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{m}:1" for m in m_raw])
    ax2.grid(True, color=GRID, linewidth=0.5, zorder=0)

    lines = l1 + l2
    lbls = [ln.get_label() for ln in lines]
    ax2.legend(lines, lbls, loc="upper right", frameon=False, fontsize=6.0)

    for xi, err_v in zip(x_idx, errs, strict=True):
        ax2.text(
            xi + 0.04,
            err_v + 0.0045,
            f"{err_v:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            color=TEAL,
            fontweight="bold",
        )

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_OUT, bbox_inches="tight")
    fig.savefig(SVG_OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {PDF_OUT} and {SVG_OUT}")


if __name__ == "__main__":
    main()
