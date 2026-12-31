"""Vector figures for the paper and the website, using the same individual trials."""

from pathlib import Path
import numpy as np

from .plots import CM, plt, apply_style
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter

# Blue, amber, purple, teal and charcoal stay paired with a marker or label.
COLORS = ("#10679c", "#d07516", "#93498d", "#008578", "#535c66", "#ba4f40")
MARKS = ("o", "s", "^", "D", "v", "P")
ROUTES = ("cpu", "lazy", "wgpu", "inproc", "igraph")
NAMES = ("CPU", "IPC", "GPU", "2 partitions", "igraph")
INK = "#1d2631"


def paper_style():
    apply_style()
    plt.rcParams.update(
        {
            "font.family": ["Arial", "DejaVu Sans", "SimHei"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.axisbelow": True,
            "axes.labelpad": 3,
            "axes.linewidth": 0.5,
            "lines.linewidth": 1,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "grid.linewidth": 0.4,
            "grid.color": "#dce1e6",
            "savefig.facecolor": "white",
            "svg.hashsalt": "TideGraph060",
        }
    )


def panel(ax, letter, title):
    ax.set_title(title, loc="left", fontweight="normal", pad=6)
    ax.text(
        -0.005,
        1.0,
        letter,
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=8,
        fontweight="bold",
        clip_on=False,
        bbox={"facecolor": "none", "edgecolor": "none", "pad": 0},
    ).set_transform(
        ax.transAxes
        + plt.matplotlib.transforms.ScaledTranslation(
            -4 / 72, 5 / 72, ax.figure.dpi_scale_trans
        )
    )


def save(fig, dest: Path):
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(dest.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


def trials(ax, samples, names, colors=COLORS):
    # Offset only the categorical axis. Keep measured coordinates and outliers intact.
    for i, values in enumerate(samples):
        low, med, high = np.percentile(values, [25, 50, 75])
        y = (np.arange(len(values)) * 7 % len(values) + 0.5) / len(values) - 0.5
        ax.scatter(
            values, i + 0.44 * y, facecolors="none", edgecolors=colors[i], lw=0.50, s=9
        )
        ax.plot([low, high], [i, i], color=colors[i], lw=2.5, solid_capstyle="butt")
        ax.plot(med, i, "|", color=INK, markersize=6, mew=1.1)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.45, -0.55)
    ax.set_xlim(0, max(max(v) for v in samples) * 1.06)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x")
    ax.set_xlabel("Time (ms)")


def pairplot(ax, names, series, labels, log=False):
    y = np.arange(len(names))
    if log:
        ax.set_xscale("log")
    else:
        ax.set_xlim(0, max(map(max, series)) * 1.07)
    ax.grid(axis="x")
    ax.hlines(y, np.minimum(*series), np.maximum(*series), lw=1, color="#929da5")
    for k, v in enumerate(series):
        ax.scatter(v, y, s=19, marker=MARKS[k], c=COLORS[k], label=labels[k], zorder=3)
    ax.set_yticks(y, names)
    ax.set_ylim(len(names) - 0.45, -0.95)
    ax.legend(ncol=2, loc="upper right")
    ax.set_xlabel("Median time (ms, log scale)" if log else "Median time (ms)")


def python_figure(d, dest):
    fig, ((a, b), (c, e)) = plt.subplots(
        2, 2, figsize=(16.1 * CM, 10.2 * CM), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.075, h_pad=0.05, wspace=0.045, hspace=0.075)
    for ax, op, letter, title in [
        (a, "bfs", "a", "Breadth-first search"),
        (b, "pagerank", "b", "PageRank"),
    ]:
        panel(ax, letter, title)
        trials(ax, [d[op]["cases"][k]["samples_ms"] for k in ROUTES], NAMES)
    panel(c, "c", "PageRank latency distribution")
    deadline_ms = 20
    c.axvline(deadline_ms, color=INK, lw=0.65, ls=(0, (3, 3)), zorder=1)
    for i, k in enumerate(ROUTES):
        x = np.sort(d["pagerank"]["cases"][k]["samples_ms"])
        c.step(
            np.r_[0, x, 120],
            np.r_[0, np.arange(1, len(x) + 1) / len(x), 1],
            where="post",
            color=COLORS[i],
            linewidth=1,
            marker=MARKS[i],
            ms=2.4,
            markevery=[4, 8, 12],
            label=f"{NAMES[i]}  {np.count_nonzero(x <= deadline_ms)}/{len(x)}",
        )
    c.set(xlim=(0, 120), ylim=(0, 1.05), xlabel="Time (ms)", ylabel="Observed fraction")
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    c.grid(axis="y")
    c.legend(
        loc="lower right",
        fontsize=6,
        facecolor="white",
        frameon=True,
        framealpha=1,
        edgecolor="none",
        title=f"Within {deadline_ms} ms",
        title_fontsize=6.3,
        bbox_to_anchor=(0.79, 0),
    )
    panel(e, "d", "PageRank time and error")
    e.set_yscale("log")
    e.set_xlim(0, 115)
    e.set_ylim(1e-13, 8e-5)
    e.axhline(1e-5, color=INK, lw=0.7, ls=(0, (4, 3)))
    e.text(112, 1.45e-5, "Error limit", ha="right", va="bottom", fontsize=6.5)
    for i, (k, (dx, dy)) in enumerate(
        zip(ROUTES, [(-3, -12), (12, 0), (-3, 10), (8, -14), (-10, 10)])
    ):
        v = d["pagerank"]["cases"][k]
        xy = (v["p50_ms"], v["max_error"])
        e.scatter(
            *xy,
            color=COLORS[i],
            marker=MARKS[i],
            s=16,
            zorder=3,
            edgecolors="white",
            lw=0.35,
        )
        e.annotate(
            NAMES[i],
            xy,
            xytext=(dx, dy),
            ha="center" if i != 1 else "left",
            va="center",
            textcoords="offset points",
            fontsize=6.4,
            arrowprops=dict(arrowstyle="-", lw=0.45, color=INK),
        )
    e.set_xlabel("Median time (ms)")
    e.set_ylabel("Maximum L1 error")
    save(fig, dest)


def matrix(ax, values, xnames, ynames, fmt=".3g", maxval=None):
    cmap = LinearSegmentedColormap.from_list(
        "sequential", ["#f2f7fa", "#a4d8d3", "#448ea7", "#10496a"]
    )
    img = ax.imshow(values, cmap=cmap, aspect="auto", vmin=0, vmax=maxval)
    for (i, j), v in np.ndenumerate(values):
        color = "white" if img.norm(v) > 0.63 else INK
        ax.text(j, i, format(v, fmt), ha="center", va="center", color=color)
    ax.set_xticks(range(len(xnames)), xnames)
    ax.set_yticks(range(len(ynames)), ynames)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for i in range(1, len(xnames)):
        ax.axvline(i - 0.5, lw=1.3, color="white")
    for i in range(1, len(ynames)):
        ax.axhline(i - 0.5, lw=1.3, color="white")


def native_figure(key, rows, dest):
    pairs = {(r["case_id"], r["strategy"]): r for r in rows}

    def med(k, s):
        return pairs[k, s]["p50_ms"]

    fig, axes = plt.subplots(1, 2, figsize=(16.1 * CM, 4.65 * CM), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.085, h_pad=0.07, wspace=0.075)
    if key == "bfs_cache":
        for ax, letter, prefix, title in zip(
            axes, "ab", ["ipc", "graphar"], ["Arrow IPC", "GraphAr"]
        ):
            panel(ax, letter, title + "  (ms)")
            values = [
                [med(k, prefix + "_" + p) for p in ("window", "lru", "auto")]
                for k in ("ordered", "revisit")
            ]
            matrix(ax, values, ["Window", "LRU", "Auto"], ["Ordered", "Revisit"])
    elif key == "pagerank":
        for ax, letter, case in zip(axes, "ab", ["ordered", "striped"]):
            panel(ax, letter, case.capitalize() + " targets")
            trials(
                ax,
                [
                    pairs[case, k]["samples_ms"]
                    for k in ("resident", "paged_scores", "paged")
                ],
                ["Resident", "Scores paged", "Both paged"],
            )
    elif key == "mst":
        for ax, letter, path in zip(axes, "ab", ["resident", "ipc"]):
            panel(ax, letter, "Resident" if path == "resident" else "Arrow IPC")
            series = [
                [
                    med(k, path + "_" + p)
                    for k in ("attachment_16384", "random_65536", "light_chain_65536")
                ]
                for p in ("kruskal", "boruvka")
            ]
            pairplot(
                ax, ["Tree", "Random", "Light chain"], series, ["Kruskal", "Borůvka"]
            )
            ax.set_xlim(0, 260)
    elif key == "operator_cost":
        names = ["Balanced", "Skewed", "Single"]
        for ax, letter, s in zip(axes, "ab", ["all_pairs", "bucket_by"]):
            panel(
                ax, letter, "All pairs" if s == "all_pairs" else "Bucketed candidates"
            )
            trials(
                ax,
                [
                    pairs[k, s]["samples_ms"]
                    for k in ("uniform_16", "skewed_16", "single")
                ],
                names,
            )
    elif key == "sbm":
        for ax, letter, k in zip(axes, "ab", ["six", "hub"]):
            panel(ax, letter, "Six vertices" if k == "six" else "Hub")
            for i, s in enumerate(["resident", "ipc", "graphar"]):
                r = pairs[k, s]
                ax.plot([r["p50_ms"], r["p95_ms"]], [i, i], c=COLORS[i], lw=1.2)
                ax.scatter([r["p50_ms"]], [i], s=19, c=COLORS[i])
                ax.plot(r["p95_ms"], i, "|", color=INK, ms=6)
            ax.set_xscale("log")
            ax.set_yticks(range(3), ["Resident", "IPC", "GraphAr"])
            ax.set_ylim(2.5, -0.5)
            ax.set_xlabel("Time (ms, log scale)")
            ax.grid(axis="x")
    else:
        raise ValueError(key)
    save(fig, dest)
