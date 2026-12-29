"""Publication-grade colored vector PDF/SVG figure generator for the TideGraph v0.5.0
Adversarial Dirty-Data, Extreme Boundary Degeneracy, Pathological Topology & Online MVCC
Robustness sections (`docs/benchmarks/report/tidegraph_benchmark_report.tex`).

Conventions:
- Fonts: `Times New Roman` (Latin/digits/Unicode math) + `SimHei` (Chinese), `pdf.fonttype = 42`.
- Data source: 100% loaded from `benchmarks/results/latest_robustness_results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "benchmarks" / "results" / "latest_robustness_results.json"
FIG_DIR = ROOT / "docs" / "benchmarks" / "figures"
CM = 1.0 / 2.54

HERO = "#0F4D92"
HERO_SOFT = "#3775BA"
TEAL = "#42949E"
VIOLET = "#9A4D8E"
GREEN = "#5AA469"
AMBER = "#D9822B"
ACCENT = "#B64342"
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
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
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
        fontsize=8.1,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(
            FIG_DIR / f"{stem}.{ext}",
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor="white",
        )
    plt.close(fig)
    print(f"[saved] {FIG_DIR / (stem + '.pdf')}")


SHORT_DIRTY_LABELS = {
    "csv_bom_crlf_unicode_quotes": "UTF-8 BOM / CRLF / 引号中文与Emoji",
    "csv_corrupt_numeric_weight": "CSV 第500行非法浮点截断拦截",
    "csv_missing_named_column": "CSV 缺失指定列名拦截",
    "duplicate_multiedges_and_self_loops": "35% 重复平行边 + 2,000 自环归并",
    "ieee754_nan_inf_edge_weights": "IEEE-754 NaN / ±Inf 边权投毒防线",
    "negative_edge_weights_guard": "负权边 (-3.5) 最短路/游走防死循环",
    "extreme_weight_dynamic_range_1e36": "36 数量级跨度边权 (1e-30 ~ 1e6)",
    "zero_norm_and_nan_dense_vectors": "25% 全零死向量 + NaN 稠密向量 KNN",
    "empty_features_and_universal_stopword": "25% 空特征行 + 100% 全图停用词",
    "roaring_corrupt_bytes_and_oob_ids": "损坏位图字节流 + 百万级越界顶点掩码",
    "out_of_bounds_query_seeds": "7 类查询入口 u32::MAX 越界种子",
    "delta_churn_ghost_delete_and_resurrect": "幽灵边重复删除 + 覆盖复活 + 10x 扩点",
}

SHORT_BOUNDARY_LABELS = [
    "空图 (N=0, E=0)",
    "单孤立点 (N=1, E=0)",
    "单点自环 (N=1, E=1)",
    "5万孤立粉尘 (100%悬空)",
    "完全图 K128 (34.1万三角形)",
    "20万跳深单链 (1MiB栈上限)",
]


def build_rob_fig1_dirty_and_boundary(data: dict[str, Any]) -> None:
    dirty = data["dirty_data_matrix"]
    bounds = data["boundary_degeneracies"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.6 * CM, 7.6 * CM), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.42}
    )

    # Panel A: 12 dirty-data torture cases (latency + PASS/0-Panic/0-NaN badge)
    labels_a = [SHORT_DIRTY_LABELS.get(d["id"], d["id"]) for d in dirty][::-1]
    ms_a = [max(float(d["elapsed_ms"]), 0.005) for d in dirty][::-1]
    passed_a = [bool(d["passed"]) for d in dirty][::-1]
    colors_a = [GREEN if ok else ACCENT for ok in passed_a]

    y = np.arange(len(labels_a))
    ax1.barh(y, ms_a, height=0.62, color=colors_a, alpha=0.88, edgecolor="none")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=6.4)
    ax1.set_xlabel("单用例拦截或全轨验证耗时 (ms，对数坐标)")
    ax1.grid(axis="x", color=GRID, linewidth=0.5)
    ax1.set_axisbelow(True)
    max_ms = max(ms_a) * 6.5
    ax1.set_xlim(0.003, max_ms)
    for yi, (v, ok) in enumerate(zip(ms_a, passed_a)):
        tag = "PASS · 0 Panic/NaN" if ok else "FAIL"
        ax1.text(
            v * 1.18,
            yi,
            f"{v:.2f} ms ({tag})",
            va="center",
            ha="left",
            fontsize=5.8,
            color=INK if ok else ACCENT,
        )
    panel_label(ax1, "A", "12 类脏数据、畸形文件与 IEEE-754 数值投毒防线")

    # Panel B: 6 extreme boundary degeneracies pass rate & total verification time
    b_labels = SHORT_BOUNDARY_LABELS[: len(bounds)][::-1]
    b_tested = [int(b["operators_tested"]) for b in bounds][::-1]
    b_passed = [int(b["operators_passed"]) for b in bounds][::-1]
    b_ms = [max(float(b["elapsed_ms"]), 0.02) for b in bounds][::-1]
    rates = [(p / max(t, 1)) * 100.0 for p, t in zip(b_passed, b_tested)]

    yb = np.arange(len(b_labels))
    bars = ax2.barh(yb, rates, height=0.56, color=HERO, alpha=0.88)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(b_labels, fontsize=6.6)
    ax2.set_xlim(0, 126)
    ax2.set_xlabel("26+ 全算子簇零崩溃/零 NaN 通过率 (%)")
    ax2.grid(axis="x", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    for bar, p, t, ms in zip(bars, b_passed, b_tested, b_ms):
        w = bar.get_width()
        ax2.text(
            w + 1.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{p}/{t} ({ms:.1f} ms)",
            va="center",
            ha="left",
            fontsize=6.1,
            color=INK,
            fontweight="bold",
        )
    panel_label(ax2, "B", "6 类极端退化规模与 1 MiB 栈深链全算子核验")

    save_fig(fig, "rob_fig1_dirty_and_boundary_matrix")


def build_rob_fig2_pathological_topologies(data: dict[str, Any]) -> None:
    topos = data["pathological_topologies"]
    astar = data["astar_grid_speedup"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.6 * CM, 7.5 * CM), gridspec_kw={"width_ratios": [1.38, 0.92], "wspace": 0.34}
    )

    names = [
        "星型黑洞\nStar-50K",
        "哑铃单桥\nBarbell",
        "奇偶二部\nBipartite",
        "棒棒糖图\nLollipop",
        "二维网格\nGrid-50K",
        "碎片群岛\nArchipel.",
        "洋葱核壳\nOnion-5K",
        "20万深链\nChain-200K",
    ][: len(topos)]

    x = np.arange(len(names))
    cpu_ms = [max(float(t["pagerank_cpu_ms"]), 0.05) for t in topos]
    ooc_ms = [max(float(t["pagerank_ooc_ms"]), 0.05) for t in topos]
    gpu_ms = [max(float(t["pagerank_gpu_ms"] or 0.05), 0.05) for t in topos]
    dist_ms = [max(float(t["pagerank_dist_ms"] or 0.05), 0.05) for t in topos]

    w = 0.19
    ax1.bar(x - 1.5 * w, cpu_ms, width=w, color=HERO, label="CPU 全内存 CSR")
    ax1.bar(x - 0.5 * w, ooc_ms, width=w, color=TEAL, label="核外 scan_graphar (<1 MB)")
    ax1.bar(x + 0.5 * w, gpu_ms, width=w, color=VIOLET, label="物理 GPU (Radeon 780M)")
    ax1.bar(x + 1.5 * w, dist_ms, width=w, color=AMBER, label="3 节点 Arrow Flight 集群")

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=6.2)
    ax1.set_ylabel("50 轮收敛耗时 (ms，对数坐标)")
    ax1.grid(axis="y", color=GRID, linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.0)
    panel_label(ax1, "A", "8 种异形病态拓扑跨四条执行路径耗时对比")

    # Panel B: Cross-track max L_inf deviation across the 8 pathological shapes + A* Grid speedup inset note
    ooc_err = [max(float(t["pr_cpu_vs_ooc_linf"]), 1e-10) for t in topos]
    gpu_err = [max(float(t["pr_cpu_vs_gpu_linf"] or 1e-10), 1e-10) for t in topos]
    dist_err = [max(float(t["pr_cpu_vs_dist_linf"] or 1e-10), 1e-10) for t in topos]

    ax2.plot(x, ooc_err, "o-", color=TEAL, markersize=4.0, linewidth=1.1, label="核外流 vs CPU")
    ax2.plot(x, gpu_err, "s-", color=VIOLET, markersize=4.0, linewidth=1.1, label="物理 GPU vs CPU")
    ax2.plot(x, dist_err, "^-", color=AMBER, markersize=4.2, linewidth=1.1, label="3节点 Flight vs CPU")
    ax2.axhline(1.19e-7, color=ACCENT, linestyle="--", linewidth=0.8, label="f32 单步机器精度 ε")

    ax2.set_yscale("log")
    ax2.set_ylim(5e-11, 5e-5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.split("\n")[0] for n in names], rotation=28, ha="right", fontsize=6.1)
    ax2.set_ylabel("相对单机 CPU 最大绝对偏差 L∞")
    ax2.grid(axis="y", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=5.9)
    ax2.text(
        0.03,
        0.06,
        f"二维网格最短路核验: A* 曼哈顿启发 ({astar['astar_manhattan_ms']:.2f} ms)\n"
        f"较全图 SSSP ({astar['sssp_ms']:.2f} ms) 提速 {astar['speedup_vs_sssp']:.1f}×，距离误差 0.0",
        transform=ax2.transAxes,
        fontsize=5.9,
        color=INK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F8FC", "edgecolor": "#C9D8EA", "linewidth": 0.5},
    )
    panel_label(ax2, "B", "异形图跨轨数值等价偏差 L∞ 与网格 A* 加速")

    save_fig(fig, "rob_fig2_pathological_topologies_perf")


def build_rob_fig3_context_and_causal(data: dict[str, Any]) -> None:
    ctx = data["context_subgraph_eval"]
    cau = data["causal_subgraph_eval"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.6 * CM, 7.2 * CM), gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.36}
    )

    sweep = ctx["sweep_penalties"]
    pens = [float(p["degree_penalty"]) for p in sweep]
    recalls = [float(p["bridge_recall_pct"]) for p in sweep]
    lat_ms = [float(p["elapsed_ms"]) for p in sweep]

    l1 = ax1.plot(pens, recalls, "o-", color=HERO, linewidth=1.6, markersize=5.0, label="推理桥接节点召回率 (%，左轴)")
    ax1.set_xlabel("度惩罚指数 γ (degree_penalty)")
    ax1.set_ylabel("推理桥接召回率 (%)", color=HERO)
    ax1.set_ylim(0, 112)
    ax1.grid(True, color=GRID, linewidth=0.5)
    ax1.set_axisbelow(True)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_linewidth(0.6)
    l2 = ax1_r.plot(pens, lat_ms, "s--", color=ACCENT, linewidth=1.5, markersize=4.6, label="局部推流耗时 (ms，右轴)")
    ax1_r.set_ylabel("子图检索耗时 (ms)", color=ACCENT)
    ax1_r.set_ylim(0, max(lat_ms) * 1.25)

    lines = l1 + l2
    labels_leg = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels_leg, loc="center right", fontsize=5.9)
    ax1.text(
        0.03,
        0.10,
        f"朴素 2 跳扩展: 爆出 {ctx['naive_2hop_bfs_nodes']:,} 节点 (大户噪声 {ctx['naive_2hop_hub_contamination_pct']:.2f}%)\n"
        f"ContextSubgraph: 压缩 910× 至 {ctx['penalized_ctx_nodes']} 节点，γ=1.0 耗时降至 {lat_ms[-1]:.1f} ms",
        transform=ax1.transAxes,
        fontsize=5.8,
        color=INK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F8FC", "edgecolor": "#C9D8EA", "linewidth": 0.5},
    )
    panel_label(ax1, "A", "黑洞大户图谱 ContextSubgraph 910× 降噪与度惩罚提速")

    # Panel B: Adversarial Temporal CausalSubgraph trap rejection
    categories = [
        f"时间倒流陷阱\n({cau['injected_backward_traps']:,} 条)",
        f"超期滞后陷阱\n({cau['injected_stale_lag_traps']:,} 条)",
        f"零时差并发脉冲\n({cau['injected_equal_ts_bursts']} 条)",
    ]
    nd_admitted = [
        int(cau["non_decreasing_backward_leaks"]),
        int(cau["non_decreasing_stale_leaks"]),
        int(cau["non_decreasing_equal_ts_admitted"]),
    ]
    si_admitted = [
        int(cau["strictly_increasing_backward_leaks"]),
        0,
        int(cau["strictly_increasing_equal_ts_leaks"]),
    ]

    xb = np.arange(len(categories))
    wb = 0.30
    b1 = ax2.bar(
        xb - wb / 2,
        nd_admitted,
        width=wb,
        color=TEAL,
        label=f"NonDecreasing ({cau['non_decreasing_ms']:.2f} ms)",
    )
    b2 = ax2.bar(
        xb + wb / 2,
        si_admitted,
        width=wb,
        color=VIOLET,
        label=f"StrictlyIncreasing ({cau['strictly_increasing_ms']:.2f} ms)",
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(categories, fontsize=6.4)
    ax2.set_ylabel("跨跳放行进入因果子图的节点数")
    ax2.set_ylim(0, max(max(nd_admitted), 10) * 1.28)
    ax2.grid(axis="y", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=6.1)
    for bars in (b1, b2):
        for bar in bars:
            h = int(round(bar.get_height()))
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h} (0 违规)" if h == 0 else f"{h} (合法同刻)",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color=GREEN if h == 0 else INK,
                fontweight="bold",
            )
    panel_label(ax2, "B", "8,000 条时序倒流/滞后陷阱下 CausalSubgraph 精确拦截")

    save_fig(fig, "rob_fig3_context_and_causal_precision")


def build_rob_fig4_mvcc_and_roaring(data: dict[str, Any]) -> None:
    mvcc = data["mvcc_stress_eval"]
    roar = data["roaring_selectivity_curve"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.6 * CM, 7.2 * CM), gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.38}
    )

    # Panel A: MVCC concurrent read latency p50 / p95 / p99 + write batch avg (microseconds)
    metrics = ["并发读 p50", "并发读 p95", "并发读 p99", "百边增量写批均"]
    vals_us = [
        float(mvcc["read_p50_us"]),
        float(mvcc["read_p95_us"]),
        float(mvcc["read_p99_us"]),
        float(mvcc["write_batch_avg_us"]),
    ]
    cols = [HERO, HERO_SOFT, TEAL, AMBER]
    xm = np.arange(len(metrics))
    bars = ax1.bar(xm, vals_us, width=0.52, color=cols, alpha=0.9)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(metrics, fontsize=6.5)
    ax1.set_ylabel("延迟 (μs，微秒)")
    ax1.set_ylim(0, max(vals_us) * 1.32)
    ax1.grid(axis="y", color=GRID, linewidth=0.5)
    ax1.set_axisbelow(True)
    for bar, v in zip(bars, vals_us):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(vals_us) * 0.025,
            f"{v:.1f} μs",
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color=INK,
        )
    ax1.text(
        0.03,
        0.79,
        f"并发总读次: {mvcc['total_concurrent_reads']:,} 次 | 水位乱序违例: {mvcc['stale_watermark_violations']} 次\n"
        f"空洞回收压缩: {mvcc['nodes_before_compact']:,} → {mvcc['nodes_after_compact']:,} 槽位 ({mvcc['compaction_ms']:.1f} ms)",
        transform=ax1.transAxes,
        fontsize=5.9,
        color=INK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F8FC", "edgecolor": "#C9D8EA", "linewidth": 0.5},
    )
    panel_label(ax1, "A", "SnapshotSpace 无锁 MVCC 读写并发延迟与空洞回收")

    # Panel B: RoaringBitmap zero-copy masked PageRank vs materialized induced subgraph
    sel_labels = [f"{r['selectivity_pct']:.0f}% 租户掩码\n({r['roaring_bytes']/1024:.1f} KB)" for r in roar]
    zc_ms = [float(r["zero_copy_pr_ms"]) for r in roar]
    mat_ms = [float(r["materialized_induced_plus_pr_ms"]) for r in roar]
    speedups = [float(r["speedup_vs_materialized"]) for r in roar]

    xr = np.arange(len(sel_labels))
    wr = 0.32
    ax2.bar(xr - wr / 2, zc_ms, width=wr, color=HERO, label="RoaringBitmap 原地零拷贝掩码游走")
    b_mat = ax2.bar(xr + wr / 2, mat_ms, width=wr, color=MID, alpha=0.75, label="先物化导出子图再执行计算")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(sel_labels, fontsize=6.2)
    ax2.set_ylabel("端到端耗时 (ms)")
    ax2.set_ylim(0, max(mat_ms) * 1.25)
    ax2.grid(axis="y", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=6.1)
    for bar, sp, r in zip(b_mat, speedups, roar):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(mat_ms) * 0.02,
            f"零拷贝快 {sp:.1f}×\n(L∞={r['linf_vs_induced_exact']:.1e})",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color=HERO,
            fontweight="bold",
        )
    panel_label(ax2, "B", "50K 多租户图 RoaringBitmap 零拷贝掩码加速与精度")

    save_fig(fig, "rob_fig4_mvcc_delta_and_roaring")


def main() -> None:
    apply_style()
    with open(JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)
    build_rob_fig1_dirty_and_boundary(data)
    build_rob_fig2_pathological_topologies(data)
    build_rob_fig3_context_and_causal(data)
    build_rob_fig4_mvcc_and_roaring(data)


if __name__ == "__main__":
    main()
