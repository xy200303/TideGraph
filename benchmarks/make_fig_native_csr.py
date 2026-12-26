"""Generates Figure 10 (`fig10_native_csr_vs_rustworkx.{pdf,svg}`):
Same-process Rust `--release` head-to-head speedup and latency comparison of TideGraph's
100% native CSR algorithms against `rustworkx-core 0.18.1` and `petgraph 0.8.3`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "benchmarks" / "results" / "latest_rustworkx_head_to_head.json"
PDF_OUT = ROOT / "docs" / "benchmarks" / "figures" / "fig10_native_csr_vs_rustworkx.pdf"
SVG_OUT = ROOT / "website" / "public" / "benchmarks" / "figures" / "fig10_native_csr_vs_rustworkx.svg"
CM = 1.0 / 2.54

HERO = "#0F4D92"
HERO_NEW = "#3775BA"
TEAL = "#42949E"
BASE = "#CFCECE"
INK = "#272727"
GRID = "#E6E6E6"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "SimHei"],
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.4,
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
    rows = list(reversed(data["comparisons"]))
    new_ops = {
        "steiner_tree (|T|=8)",
        "bellman_ford",
        "greedy_coloring",
        "find_cycle",
        "max_flow (Dinic+MinCut)",
        "k_shortest_paths (K=5)",
        "max_weight_matching",
    }

    labels = [r["operator"] for r in rows]
    speedups = [float(r["speedup"]) for r in rows]
    tg_ms = [float(r["tidegraph_ms"]) for r in rows]
    base_ms = [float(r["baseline_ms"]) for r in rows]
    colors = [TEAL if r["operator"] in new_ops else HERO for r in rows]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16.2 * CM, 9.6 * CM),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.42},
    )

    y = np.arange(len(rows))
    ax1.barh(y, speedups, height=0.66, color=colors, edgecolor="none", zorder=3)
    ax1.axvline(1.0, color="#B64342", linestyle="--", linewidth=0.8, zorder=2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, color=INK)
    ax1.set_xscale("log")
    ax1.set_xlim(0.85, 34.0)
    ax1.set_xlabel("同进程 Release 加速比 (Baseline / TideGraph, 对数坐标)", color=INK)
    ax1.set_title("(a) 17 项同口径算子相对 rustworkx-core / petgraph 加速比", pad=6, color=INK)
    ax1.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)

    for yi, sp in zip(y, speedups, strict=True):
        ax1.text(
            sp * 1.05,
            yi,
            f"{sp:.2f}x",
            va="center",
            ha="left",
            fontsize=6.6,
            fontweight="bold",
            color=INK,
        )

    # Panel (b): Selected absolute latency pairs on 100K / 50K / 20K graphs (ms)
    pick_names = [
        "k_core",
        "steiner_tree (|T|=8)",
        "bellman_ford",
        "greedy_coloring",
        "mst",
        "bridges",
        "astar",
        "betweenness_centrality",
    ]
    picked = [next(r for r in data["comparisons"] if r["operator"] == name) for name in reversed(pick_names)]
    y2 = np.arange(len(picked))
    h = 0.34
    ax2.barh(
        y2 + h / 2,
        [r["baseline_ms"] for r in picked],
        height=h,
        color=BASE,
        label="rustworkx-core / petgraph",
        zorder=3,
    )
    ax2.barh(
        y2 - h / 2,
        [r["tidegraph_ms"] for r in picked],
        height=h,
        color=HERO_NEW,
        label="TideGraph 原生 64B CSR",
        zorder=3,
    )
    short_labels = [
        r["operator"]
        .replace("_centrality", "")
        .replace(" (|T|=8)", "")
        for r in picked
    ]
    ax2.set_yticks(y2)
    ax2.set_yticklabels(short_labels, color=INK)
    ax2.set_xlabel("中位数执行延迟 (ms, 越短越快)", color=INK)
    ax2.set_title("(b) 代表性图论与组合优化算子绝对耗时对比", pad=6, color=INK)
    ax2.set_xlim(0, 580)
    ax2.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    ax2.legend(loc="lower right", frameon=False, fontsize=6.6)

    for yi, r in zip(y2, picked, strict=True):
        ax2.text(
            r["tidegraph_ms"] + 6.0,
            yi - h / 2,
            f"{r['tidegraph_ms']:.1f} ms",
            va="center",
            ha="left",
            fontsize=6.2,
            color=HERO,
            fontweight="bold",
        )

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    SVG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_OUT, bbox_inches="tight")
    fig.savefig(SVG_OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {PDF_OUT} and {SVG_OUT}")


if __name__ == "__main__":
    main()
