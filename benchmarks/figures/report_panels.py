"""Paired views for the ten-chapter report. All timings come from the archived study."""

import numpy as np
from matplotlib.ticker import ScalarFormatter
from .report_choices import choices
from .plots import plt, CM
from .paper_plots import panel, COLORS, MARKS, INK, paper_style


def charts(chapters, out):
    paper_style()
    rows = {c.key: c.rows for c in chapters}
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.3,
        }
    )

    def pair(a, b, h=6.9):
        fig, axes = plt.subplots(1, 2, figsize=(17 * CM, h * CM), layout="constrained")
        fig.get_layout_engine().set(wspace=0.08)
        for ax, letter, title in zip(axes, "ab", [a, b]):
            panel(ax, letter, title)
        return fig, axes

    def export(fig, key):
        fig.savefig(out / ("study_" + key + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)

    def lines(ax, x, series, ylabel, xlabel, log=False):
        for i, (name, vals) in enumerate(series):
            ax.plot(
                x,
                vals,
                marker=MARKS[i],
                color=COLORS[i],
                label=name,
                ms=4.4,
                lw=1.25,
                markeredgecolor="white",
                markeredgewidth=0.4,
                ls=["-", "--", ":", "-."][i],
            )
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        if len(series) > 1:
            ax.legend(frameon=False, loc="best")

    def compare(ax, labels, a, b, names, xlabel, log=True):
        y = np.arange(len(labels))
        if log:
            ax.set_xscale("log")
        else:
            ax.set_xlim(left=0)
        for i, (lo, hi) in enumerate(zip(a, b)):
            ax.plot([lo, hi], [i, i], lw=1.15, c="#94a4ac")
        for i, xs in enumerate([a, b]):
            ax.scatter(
                xs,
                y,
                marker=MARKS[i],
                color=COLORS[i],
                s=20,
                edgecolor="white",
                lw=0.4,
                label=names[i],
                zorder=4,
            )
        ax.set_yticks(y, labels)
        ax.set_ylim(len(labels) - 0.5, -1.65)
        ax.grid(axis="x")
        ax.set_xlabel(xlabel)
        ax.legend(loc="upper left", ncol=2, frameon=False)

    def ratios(ax, labels, xs, caption):
        ax.axvline(1, color=INK, lw=0.7, ls="--")
        ax.set_xscale("log")
        ax.set_yticks(range(len(xs)), labels)
        ax.invert_yaxis()
        for i, x in enumerate(xs):
            j = int(x < 1)
            ax.hlines(i, 1, x, color=COLORS[j], lw=1.9)
            ax.scatter([x], [i], color=COLORS[j], s=20, marker=MARKS[j], zorder=2)
        ax.set_xlabel(caption)
        ax.set_ylim(len(xs) - 0.5, -0.5)
        ax.grid(axis="x")

    fig, (a, b) = pair("Open an existing graph", "Run on an open graph")
    data = rows["ingestion"]
    use = [data[i] for i in [0, 2, 3, 4, 5]]
    for i, (_, _, lo, med, hi) in enumerate(use):
        a.plot([lo, hi], [i, i], "|-", color=COLORS[0], ms=5)
        a.scatter(med, i, c=COLORS[0], s=18)
    a.set_yticks(range(5), ["CSV", "Edges", "IPC", "GraphAr full", "GraphAr lazy"])
    a.set_xscale("log")
    a.invert_yaxis()
    a.set_xlabel("Time (ms, log scale)")
    a.grid(axis="x")
    data = rows["graphar"][1:]
    compare(
        b,
        ["Two hops", "PageRank", "WCC"],
        [r[1] for r in data],
        [r[2] for r in data],
        ["Resident", "Lazy"],
        "Time (ms, log scale)",
    )
    export(fig, "io")

    fig, (a, b) = pair("Time to build a graph", "Recovery of exact neighbours")
    data = rows["build_gpu"]
    lines(
        a,
        [float(r[0]) / 1000 for r in data],
        [
            (name, [r[j] for r in data])
            for j, name in enumerate(["MinHash CPU", "MinHash GPU", "Exact IDF"], 1)
        ],
        "Time (ms)",
        "Vertices (thousands)",
        True,
    )
    data = rows["minhash"]
    lines(
        b,
        [float(r[0]) for r in data],
        [(name, [r[j] for r in data]) for j, name in [(4, "Recall"), (5, "Precision")]],
        "Fraction",
        "Threshold",
    )
    b.set_ylim(-0.05, 1.08)
    export(fig, "build")

    for left, right, key, h in [
        ("bfs", "sssp", "paths", 7.55),
        ("wcc", "scc", "components", 7.6),
        ("pagerank", "ppr", "scores", 7.4),
    ]:
        items = [
            next(c for c in chapters if c.key == "op_" + op) for op in (left, right)
        ]
        data = [{r[0]: r[1:] for r in c.rows} for c in items]
        names = list(dict.fromkeys(n for d in data for n in d))
        names.sort(
            key=lambda n: (
                2
                if n.startswith("Flight")
                else 0
                if n.startswith(("TG CPU", "TG wgpu", "petgraph"))
                else 1
            )
        )
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(17 * CM, h * CM),
            layout="constrained",
            sharex=True,
            sharey=True,
        )
        for i, (ax, c, values) in enumerate(zip(axes, items, data)):
            panel(ax, "ab"[i], c.title)
            ax.set_xscale("log")
            for k, n in enumerate(names):
                if k % 2 == 0:
                    ax.axhspan(k - 0.5, k + 0.5, color="#f1f5f7", zorder=0)
                if n not in values:
                    continue
                _, lo, med, hi = values[n]
                j = (
                    2
                    if "wgpu" in n
                    else 3
                    if "Flight" in n
                    else 0
                    if n.startswith("TG")
                    else 4
                )
                ax.plot([lo, hi], [k, k], "|-", lw=1.1, ms=5, color=COLORS[j])
                ax.scatter(med, k, s=21, color=COLORS[j], marker=MARKS[j], zorder=3)
            ax.set_xlabel("Time (ms, log scale)")
            ax.grid(axis="x")
        axes[0].set_yticks(range(len(names)), names)
        axes[0].set_ylim(len(names) - 0.5, -0.5)
        export(fig, key)

    fig, (a, b) = pair("Sampled betweenness", "Community recovery", 7.05)
    data = rows["brandes"]
    lines(
        a,
        [int(r[0]) for r in data],
        [
            (name, [r[j] for r in data])
            for j, name in [(4, "Spearman"), (5, "Recall at 50")]
        ],
        "Rank metric",
        "Source vertices",
    )
    a.set_xscale("log", base=2)
    a.set_xticks([8, 32, 128, 512, 2000])
    a.xaxis.set_major_formatter(ScalarFormatter())
    point = next(r for r in data if int(r[0]) == 256)
    a.annotate(
        f"{round(50 * point[5])}/50",
        xy=(256, point[5]),
        xytext=(0, -33),
        ha="center",
        textcoords="offset points",
        color=INK,
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": INK},
    )
    data = rows["communities"]
    lines(
        b,
        [float(r[0]) for r in data],
        [
            (name, [r[j] for r in data])
            for j, name in [(1, "Leiden"), (2, "CPM"), (4, "LPA")]
        ],
        "Adjusted Rand index",
        "Mixing parameter",
    )
    for ax in a, b:
        ax.set_ylim(0.45, 1.045)
    export(fig, "quality")

    fig, (a, b) = pair("Four-term MPLE", "Negative sampling", 6.85)
    data = rows["ergm_scale"]
    lines(
        a,
        [float(r[0]) for r in data],
        [("Sampled", [r[4] for r in data]), ("Full", [r[5] for r in data])],
        "Time (ms)",
        "Vertices",
        True,
    )
    a.set_xscale("log")
    data = rows["ergm_ratio"]
    lines(
        b,
        [float(r[0]) for r in data],
        [("Error", [r[4] for r in data])],
        "Maximum coefficient deviation",
        "Negatives per observed edge",
    )
    b.set_xticks([2, 5, 10, 20, 40])
    b.axhline(0.05, color=INK, lw=0.65, ls=(0, (3, 3)))
    b.text(40, 0.053, "0.05", ha="right", fontsize=7)
    for row in data:
        ratio, deviation = int(row[0]), row[4]
        if ratio >= 10:
            b.annotate(
                f"{deviation:.3f}",
                (ratio, deviation),
                xytext=(1, 10 if ratio == 10 else 7),
                textcoords="offset points",
                ha="right" if ratio == 40 else "center",
                fontsize=7,
                color=COLORS[0],
            )
    export(fig, "models")

    fig, (a, b) = pair("petgraph", "rustworkx-core", 8.6)
    for ax, name in [(a, "petgraph"), (b, "rustworkx")]:
        data = [
            r
            for r in rows["native1"] + rows["native2"]
            if r[3] == name and r[5] is not None and r[0] != "max_flow"
        ]
        data.sort(key=lambda r: r[5])
        ratios(
            ax,
            [r[0].replace("_", " ") for r in data],
            [r[5] for r in data],
            "Reference time / TG time",
        )
        ax.set_xlim(0.1, 20)
        ax.set_xticks(
            [0.1, 0.5, 1, 2, 5, 10, 20], ["0.1", "0.5", "1", "2", "5", "10", "20"]
        )
    export(fig, "native")

    fig, (a, b) = pair("Resident and on-demand wgpu", "PageRank by topology", 7.5)
    for ax, rs, col1, col2, names in [
        (a, rows["gpu"], 2, 3, ["Resident", "GraphAr"]),
        (b, rows["topologies"], 4, 6, ["CPU", "wgpu"]),
    ]:
        compare(
            ax,
            [r[0] for r in rs],
            [r[col1] for r in rs],
            [r[col2] for r in rs],
            names,
            "Time (ms, log scale)",
        )
    export(fig, "topology")

    fig, (a, b) = pair("Subgraph selection", "Snapshot read latency", 6.35)
    data = rows["roaring"]
    lines(
        a,
        [float(r[0]) for r in data],
        [
            (name, [r[j] for r in data])
            for j, name in [(3, "Mask"), (4, "Build + PageRank")]
        ],
        "Time (ms)",
        "Selected vertices (%)",
        True,
    )
    data = rows["mvcc"]
    b.bar(
        [r[0] for r in data], [r[1] / 1000 for r in data], color=COLORS[0], width=0.52
    )
    b.set_ylabel("Read time (ms)")
    b.set_xlabel("Percentile")
    b.grid(axis="y")
    export(fig, "updates")

    choices(rows, pair, export)
