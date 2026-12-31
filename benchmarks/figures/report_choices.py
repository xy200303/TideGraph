"""Figures for cost, target accuracy and same-input cross-library measurements."""

import json
import hashlib
from pathlib import Path

import numpy as np
from matplotlib.ticker import ScalarFormatter, PercentFormatter
from .plots import plt, CM
from .paper_plots import COLORS, panel, INK

LIBS = ("TG", "NetworKit", "igraph", "rustworkx", "SciPy", "NetworkX")
OPS = ("BFS", "SSSP", "WCC", "SCC", "K-core", "Triangles", "Cuts", "Bridges", "MSF")


def read_cross(root, rev, native):
    data = json.loads((root / "cross_library.json").read_text(encoding="utf8"))
    script = Path(__file__).parents[1] / "suites" / "cross_library.py"
    digest = hashlib.sha256(script.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if (data["revision"], data["native_sha256"], data["script_sha256"]) != (
        rev,
        native,
        digest,
    ):
        raise ValueError("Cross-library measurement provenance mismatch")
    if (
        data["rounds"] != 11
        or data["nodes"] != 10000
        or set(data["threads"].values()) != {"1"}
    ):
        raise ValueError("Cross-library measurement parameters differ")
    graphs = data["graphs"]
    if (
        set(graphs) != {"hubs", "ring"}
        or graphs["hubs"]["edge_sha256"] == graphs["ring"]["edge_sha256"]
    ):
        raise ValueError("Two distinct graph inputs required")
    total = 0
    for graph in graphs.values():
        if graph["edges"] != 38200 or set(graph["tasks"]) != set(OPS):
            raise ValueError("Incomplete topology comparison")
        for row in graph["tasks"].values():
            times = row["ms"]
            if (
                not {"TG", "NetworkX"} <= times.keys() <= set(LIBS)
                or len(row["orders"]) != 11
                or any(sorted(o) != sorted(times) for o in row["orders"])
                or len(row["reference_sha256"]) != 64
            ):
                raise ValueError("Invalid library coverage")
            for vals in times.values():
                if len(vals) != 11 or not np.all(np.isfinite(vals)) or min(vals) <= 0:
                    raise ValueError("Invalid cross-library sample")
                total += len(vals)
    if total != 946:
        raise ValueError("Missing cross-library samples")
    return graphs


def cross_rows(graph):
    for name in OPS:
        by_lib = graph["tasks"][name]["ms"]
        yield [name] + [
            f"{np.median(by_lib[k]):.3f}" if k in by_lib else "—" for k in LIBS
        ]


def cross_figure(graphs, out):
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(17 * CM, 8.9 * CM),
        sharey=True,
        gridspec_kw={"width_ratios": [1.22, 1]},
        layout="constrained",
    )
    panel(a, "a", "Fastest peer / TG  ·  median times")
    panel(b, "b", "Paired ratios  ·  middle 50%")
    for ax in [a, b]:
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2, 4, 8, 16])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlim(0.39, 18)
        ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
        ax.grid(axis="x")
        ax.axvline(1, color=INK, lw=0.9, ls="--")
        for j in range(0, len(OPS), 2):
            ax.axhspan(j - 0.49, j + 0.49, color="#f1f5f8", zorder=-1)
        ax.set_xlabel("Time ratio (log scale)")
    a.set_yticks(range(len(OPS)), OPS)
    a.set_ylim(len(OPS) - 0.5, -0.55)
    b.tick_params(axis="y", length=0)
    for i, name in enumerate(OPS):
        vals = []
        for j, (kind, label) in enumerate([("hubs", "Hubs"), ("ring", "Rewired ring")]):
            times = graphs[kind]["tasks"][name]["ms"]
            peer = min(
                (k for k in times if k != "TG"), key=lambda k: np.median(times[k])
            )
            vals.append(np.median(times[peer]) / np.median(times["TG"]))
            q1, m, q3 = np.quantile(
                np.array(times[peer]) / times["TG"], [0.25, 0.5, 0.75]
            )
            y = i + (j - 0.5) * 0.34
            b.plot([q1, q3], [y, y], color=COLORS[j], lw=2.0, solid_capstyle="round")
            b.plot(m, y, marker="os"[j], ms=4.4, color=COLORS[j], mec="white", mew=0.5)
            a.plot(
                vals[-1],
                y,
                marker="os"[j],
                color=COLORS[j],
                mec="white",
                mew=0.6,
                ms=6,
                ls="",
                label=label if not i else None,
                zorder=5,
            )
        a.plot(vals, [i - 0.17, i + 0.17], lw=1.3, color="#758797")
    a.legend(loc="upper right", frameon=True, edgecolor="none", framealpha=1)
    fig.savefig(out / "study_peers.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "study_peers.svg", metadata={"Date": None})
    plt.close(fig)


def choices(rows, pair, export):
    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 6.65 * CM), layout="constrained")
    for ax, letter, r in zip(axes, "abc", [rows["minhash"][i] for i in (0, 2, 3)]):
        n = round(100 * r[5])
        panel(ax, letter, rf"$\tau = {float(r[0]):.2f}$")
        for j in range(100):
            ax.add_patch(
                plt.Rectangle(
                    (j % 10, 9 - j // 10),
                    0.88,
                    0.88,
                    facecolor=COLORS[0] if j < n else "#d8e1e7",
                    lw=0,
                )
            )
        ax.text(
            4.95,
            -0.65,
            f"{n} hits  /  {100 - n} false positives",
            ha="center",
            va="center",
            weight="bold",
            color=COLORS[0],
        )
        ax.text(4.95, -1.68, f"Recall   {r[4]:.1%}", ha="center", va="center")
        ax.set(xlim=(-0.05, 10.05), ylim=(-2.2, 10), aspect="equal")
        ax.axis("off")
    export(fig, "precision_grid")

    fig, axes = pair("Brandes  ·  top 50", "ERGM  ·  sampled MPLE", 7.8)
    for ax, key, target, col, ylabel in zip(
        axes,
        ["brandes", "ergm_ratio"],
        [0.9, 0.05],
        [5, 4],
        ["Recall at 50", "Maximum coefficient difference"],
    ):
        data = rows[key]
        x = np.array([r[2] for r in data])
        y = np.array([r[col] for r in data])
        rank = key == "brandes"
        ok = y >= target if rank else y < target
        best = np.where(ok)[0][x[ok].argmin()]
        if rank:
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_ylim(0.43, 1.07)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.axhspan(0.9, 1.07, color="#e6f3ef")
        else:
            ax.axhspan(0, 0.05, color="#e6f3ef")
            ax.set_ylim(0.005, 0.131)
        ax.set_xlabel("Time (ms, log scale)" if rank else "Median time (ms)")
        ax.set_ylabel(ylabel)
        ax.axhline(target, ls="--", color=COLORS[3], lw=1)
        ax.grid(axis="y")
        ax.plot(x, y, lw=1.2, color=COLORS[0], marker="o", mec="white", mew=0.6, ms=5)
        ax.scatter(
            x[best],
            y[best],
            s=83,
            facecolors="none",
            edgecolors=COLORS[1],
            lw=1.4,
            zorder=3,
        )
        for i, r in enumerate(data):
            off = 9 if i == best else (-13 if rank and i in [0, 8] else 7)
            ax.annotate(
                str(r[0]),
                (x[i], y[i]),
                xytext=(7 if not rank and i == 1 else 0, off),
                textcoords="offset points",
                ha="center",
                fontsize=7.7,
                fontweight="bold" if i == best else "normal",
            )
        ax.margins(x=0.09)
    export(fig, "targets")
