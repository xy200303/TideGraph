"""Resident execution, working sets and paired local Flight measurements."""

import json
import numpy as np
from .plots import plt


def execution_panels(chapters, root, en):
    chap = {c.key: c for c in chapters}
    suffix = ".en" if en else ""
    out = root / "figures"

    def t(zh, english):
        return english if en else zh

    C = ["#235e9f", "#B84E31", "#137E78", "#705596", "#637487"]
    col = "#192f46"
    mm = 1 / 25.4
    plt.rcParams.update(
        {
            "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
            "font.size": 7.7,
            "axes.edgecolor": "#91a2ad",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.labelsize": 7.05,
            "ytick.labelsize": 7.05,
            "text.color": col,
            "xtick.color": col,
            "ytick.color": col,
            "axes.labelcolor": col,
            "axes.axisbelow": True,
            "grid.color": "#dce4e9",
            "grid.linewidth": 0.46,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    def head(a, letter, title):
        a.set_title(
            letter + "   " + title,
            loc="left",
            pad=7.4,
            fontweight="bold",
            fontsize=8.6,
            color="#1b3a5c",
        )

    def done(fig, name):
        fig.savefig(out / (name + suffix + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)

    def setup(h, ws):
        f, axes = plt.subplots(
            1,
            len(ws),
            figsize=(162 * mm, h * mm),
            gridspec_kw={"width_ratios": ws},
            layout="constrained",
        )
        f.get_layout_engine().set(w_pad=0.045, h_pad=0.035, wspace=0.085)
        return f, axes

    d = chap["gpu"].rows
    traversal = [
        next(row for row in d if row[0] == op) for op in ("bfs", "sssp", "wcc")
    ]
    f, (a, b) = setup(52, [1, 1.06])
    head(a, "A", t("三种图遍历任务的常驻耗时", "Resident traversal times"))
    for j, device in enumerate(["CPU", "GPU · wgpu"]):
        a.bar(
            np.arange(3) + 0.34 * (j - 0.5),
            [r[1 + j] for r in traversal],
            width=0.32,
            color=C[j],
            label=device,
            zorder=2,
        )
        for x, r in enumerate(traversal):
            a.text(
                x + 0.34 * (j - 0.5),
                r[1 + j] + 1.3,
                f"{r[1 + j]:.1f}",
                ha="center",
                fontsize=6.9,
            )
    a.set_ylim(0, 54)
    a.set_xticks(range(3), ["BFS", "SSSP", "WCC"])
    a.set_ylabel(t("耗时中位数 (ms)", "Median time (ms)"))
    a.legend(loc="upper left", handlelength=1.1)
    a.grid(axis="y")
    head(b, "B", t("八个算子的 CPU / GPU 耗时比", "CPU / GPU time by task"))
    b.axvline(1, lw=0.9, color=C[4], ls="--")
    order = sorted(d, key=lambda r: -r[-1])
    for i, r in enumerate(order):
        x = r[-1]
        j = int(x > 1)
        b.hlines(i, 1, x, color=C[j], lw=2)
        b.scatter([x], i, s=22, color=C[j], marker="os"[j], zorder=3)
        b.text(
            x + 0.06 if j else x - 0.045,
            i,
            f"{x:.2f}",
            ha="left" if j else "right",
            va="center",
            fontsize=6.9,
        )
    b.set_xlim(-0.02, 1.79)
    b.set_yticks(
        range(8),
        [
            {"pagerank": "PageRank", "eigenvector": "Eigenvector", "katz": "Katz"}.get(
                r[0], r[0].upper()
            )
            for r in order
        ],
    )
    b.invert_yaxis()
    b.grid(axis="x")
    b.set_xticks([0, 0.5, 1, 1.5])
    b.set_xlabel(t("比值大于 1 表示 GPU 用时较短", "Ratios above 1 favor the GPU"))
    done(f, "devices")
    f, (a, b) = setup(47, [1.02, 1])
    cache = json.loads((root / "bfs_cache.json").read_text())["cases"]
    score = json.loads((root / "pagerank.json").read_text())["cases"]
    head(a, "A", t("BFS 访问顺序与缓存策略", "Access order and BFS caching"))
    for i, (key, label) in enumerate(
        [
            ("window", t("固定窗口", "Window")),
            ("lru", "LRU"),
            ("auto", t("自动", "Auto")),
        ]
    ):
        y = [
            next(
                r["p50_ms"]
                for r in cache
                if r["strategy"] == "graphar_" + key and r["case_id"] == case
            )
            for case in ["ordered", "revisit"]
        ]
        a.bar(np.arange(2) + (i - 1) * 0.23, y, 0.205, color=C[i], label=label)
        for j, v in enumerate(y):
            a.text(j + (i - 1) * 0.23, v + 6.1, f"{v:.0f}", fontsize=6.7, ha="center")
    a.set_xticks([0, 1], [t("顺序访问", "Ordered"), t("跨块回访", "Revisited")])
    a.set_ylim(0, 294)
    a.grid(axis="y")
    a.set_ylabel(t("GraphAr 中位耗时 (ms)", "GraphAr median (ms)"))
    a.legend(handlelength=1.2, loc="upper left")
    head(b, "B", t("PageRank 状态分页的耗时分布", "PageRank state placement"))
    for i, st in enumerate(["resident", "paged_scores", "paged"]):
        ys = np.array(
            next(
                x["samples_ms"]
                for x in score
                if x["case_id"] == "striped" and x["strategy"] == st
            )
        )
        lo, mid, hi = np.percentile(ys, [25, 50, 75])
        violin = b.violinplot(ys, [i], showextrema=False, widths=0.72)
        for m in violin["bodies"]:
            m.set_facecolor(C[i])
            m.set_alpha(0.18)
            m.set_edgecolor(C[i])
            m.set_linewidth(0.65)
        b.scatter(
            i + 0.24 * np.sin(np.arange(len(ys)) * 2.4),
            ys,
            s=6,
            edgecolors="none",
            color=C[i],
            alpha=0.79,
        )
        b.plot([i, i], [lo, hi], c=col, lw=2.2)
        b.scatter(i, mid, s=22, marker="_", c=col, lw=1.4, zorder=5)
    b.set_xticks(
        range(3),
        [
            t("常驻", "Resident"),
            t("分数分页", "Scores paged"),
            t("完全分页", "Both paged"),
        ],
    )
    b.set_ylabel(t("逐次耗时 (ms)", "Time per run (ms)"))
    b.grid(axis="y")
    b.set_ylim(bottom=0)
    done(f, "cache")
    d = chap["mount"].rows
    r = json.loads((root / "study/mount.json").read_text())
    f, (a, b, c) = setup(61, [1.03, 1, 0.99])
    head(a, "A", t("调用耗时随实例数变化", "Time by worker count"))
    head(b, "B", t("三实例下的五轮配对", "Five paired runs"))
    head(c, "C", t("协调端发送量", "Coordinator payload"))
    for i, n in enumerate([t("分片发送", "Shipped"), t("共享直读", "Direct")]):
        for ax, idx in [(a, 1), (c, 2)]:
            ax.plot(
                [2, 3, 4],
                [row[idx] for row in d[i::2]],
                "o-" if not i else "s--",
                color=C[2 * i],
                markersize=4.2,
                lw=1.45,
                label=n,
            )
            ax.set_xticks([2, 3, 4])
            ax.set_xlim(1.77, 4.23)
            ax.grid(axis="y")
            ax.set_xlabel(t("Worker 数量", "Workers"))
    a.set_ylim(0, 934)
    a.set_ylabel(t("中位耗时 (ms)", "Median time (ms)"))
    a.legend(loc="upper left", handlelength=1.15)
    c.set_yscale("log")
    c.set_ylim(0.001, 100)
    c.set_yticks(
        [0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"]
    )
    c.set_ylabel(t("发送量 (MiB，对数轴)", "Sent (MiB, log scale)"))
    for j in range(1, 6):
        y = [
            next(
                x["time_ms"]
                for x in r
                if x["run"] == j and x["workers"] == 3 and x["direct"] == k
            )
            for k in (False, True)
        ]
        b.plot([0, 1], y, color="#93a8b6", lw=1)
        for i in range(2):
            b.scatter(
                i,
                y[i],
                s=18,
                c=C[2 * i],
                marker="os"[i],
                zorder=4,
                edgecolor="white",
                linewidth=0.3,
            )
    b.set_xticks([0, 1], [t("分片发送", "Shipped"), t("共享直读", "Direct")])
    b.set_xlim(-0.27, 1.27)
    b.set_ylim(130, 725)
    b.set_ylabel(t("每轮实测 (ms)", "Run time (ms)"))
    b.grid(axis="y")
    done(f, "exchange")
