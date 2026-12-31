"""One source of measured values for both XeLaTeX and the public MDX tables."""

import hashlib
import json
import math

from .study_findings import findings
from .plots import CM, plt
import numpy as np
from .paper_plots import COLORS, MARKS, INK, save, panel
from .operator_profiles import profiles
from .study_accuracy import accuracy
from .study_stress import statistics_pages, stress
from .study_tables import DATA, comparison, read


def checked_study(t, revision):
    manifest = read("manifest")
    if manifest["revision"] != revision or any(
        r["exit"] for r in manifest["runs"].values()
    ):
        raise ValueError(
            "A different revision or a failed measurement cannot be published"
        )
    if len(manifest["runs"]) != 8 or set(manifest["digests"]) != {
        n + ".json"
        for n in (
            "performance",
            "native",
            "accuracy",
            "ergm",
            "robustness",
            "parity",
            "mount",
        )
    }:
        raise ValueError("Incomplete evidence")
    for name, expected in manifest["digests"].items():
        if (
            hashlib.sha256(
                (DATA / name).read_text(encoding="utf8").encode()
            ).hexdigest()
            != expected
        ):
            raise ValueError(f"Evidence digest changed: {name}")
    if read("performance")["environment"]["native_sha256"] != manifest["native_sha256"]:
        raise ValueError("Python extension mismatch")
    chapters = [
        *profiles(t),
        *comparison(t),
        *accuracy(t),
        *statistics_pages(t),
        *stress(t),
    ]
    if len({c.key for c in chapters}) != len(chapters):
        raise ValueError("Duplicate section identifier")
    for c in chapters:
        if not c.rows or any(len(row) != len(c.columns) for row in c.rows):
            raise ValueError(c.key)
    return chapters


def value(number):
    if number is None:
        return "—"
    if isinstance(number, float):
        if not math.isfinite(number):
            raise ValueError("Non-finite measurement")
        return f"{number:.5g}"
    return str(number)


def draw(c):
    fig = special(c)
    if fig is not None:
        save(fig, DATA.parent / "figures" / c.key)
        return
    # Every panel uses the same values as its table. Never replace missing values by zero.
    rows = c.rows
    if c.key == "backend":
        rows = [r for r in rows if r[0].endswith(("matched", "rows"))]

    series = [i for i in c.plot if any(r[i] is not None for r in rows)]
    vals = [r[i] for r in rows for i in series if r[i] is not None]
    if not vals:
        raise ValueError(c.key)
    log = min(vals) > 0 and max(vals) / min(vals) > 30
    height = min(7.7, max(4.65, 2.05 + 0.405 * len(rows)))
    fig, ax = plt.subplots(figsize=(16.1 * CM, height * CM), layout="constrained")
    if log:
        ax.set_xscale("log")
    elif min(vals) >= 0:
        ax.set_xlim(-max(vals) * 0.015 if max(vals) else -0.01, max(vals) * 1.08 or 1)
    for j in range(0, len(rows), 2):
        ax.axhspan(j - 0.5, j + 0.5, color="#f6f8f9", zorder=0)
    for pos, idx in enumerate(series):
        pairs = [
            (r[idx], k + (pos - (len(series) - 1) / 2) * min(0.16, 0.74 / len(series)))
            for k, r in enumerate(rows)
            if r[idx] is not None
        ]
        x, y = zip(*pairs)
        color = COLORS[pos]
        if len(series) == 1:
            ax.hlines(y, min(vals) * 0.9 if log else 0, x, color=color, lw=1)
        ax.scatter(
            x,
            y,
            marker="os^Dvx"[pos],
            s=12,
            color=color,
            label=c.columns[idx],
            zorder=3,
        )
    ax.set_yticks(range(len(rows)), [str(row[0]).replace("_", " ") for row in rows])
    ax.set_ylim(len(rows) - 0.48, -0.52)
    ax.grid(axis="x", color="#ced8df", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("log scale" if log else "linear scale", fontsize=7)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=len(series),
        columnspacing=1.2,
    )
    base = DATA.parent / "figures" / c.key
    save(fig, base)


def markdown(t, chapters, base):
    insights = findings(t)
    lines = []
    for group, items in sections(t, chapters):
        lines.extend(["## " + group, ""])
        for c in items:
            svg = f"{base}figures/{c.key}.svg"
            lines.extend(
                [
                    "### " + c.title,
                    "",
                    c.introduction,
                    "",
                    f"[![{c.title}]({svg})]({svg})",
                    "",
                    "| " + " | ".join(c.columns) + " |",
                    "| --- |" + " ---: |" * (len(c.columns) - 1),
                ]
            )
            for row in c.rows:
                lines.append(
                    "| "
                    + " | ".join(value(x).replace("|", "&#124;") for x in row)
                    + " |"
                )
            lines.extend(
                [
                    "",
                    insights[c.key],
                    "",
                    c.note,
                    "",
                    f"[{t('原始记录', 'Evidence')} · {c.file}.json]({base}study/{c.file}.json)",
                    "",
                ]
            )
    return lines


def publish_index(t, chapters, tables):
    files = [c.key for c in chapters]
    files.extend(
        "resources_" + key
        for key in ("paths", "components", "scale", "rss", "first", "gpu", "rustworkx")
    )
    index = {"charts": files, "sources": sorted(p.name for p in DATA.glob("*.json"))}
    entries = [
        (c.key, "study/" + c.file + ".json")
        for _, group in sections(t, chapters)
        for c in group
    ]
    entries.extend((v[0], v[0] + ".json") for v in tables)
    entries.extend((kind, "cross_library.json") for kind in ("hubs", "ring"))
    from .resource_panels import REAL, SCALE

    entries.extend((key, "resources.json") for key in (*REAL, *SCALE))
    index["experiments"] = {
        f"S{i}": {"key": key, "source": path}
        for i, (key, path) in enumerate(entries, 1)
    }
    (DATA.parent / "index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf8"
    )


def sections(t, chapters):
    """Keep the data index and website in the same order."""
    items = {c.key: c for c in chapters}
    groups = [
        (t("图导入与存储", "Graph ingestion and storage"), "ingestion graphar"),
        (
            t("相似图构建", "Graph construction"),
            "jaccard cosine similarity build_gpu minhash",
        ),
        (t("遍历与路径", "Traversal and paths"), "op_bfs op_sssp paths"),
        (
            t("连通性与图结构", "Connectivity and structure"),
            "op_wcc op_scc op_k_core op_triangles op_mst discrete",
        ),
        (
            t("排名与中心度", "Ranking and centrality"),
            "op_pagerank op_ppr op_eigenvector op_katz op_hits brandes spectral1 spectral2",
        ),
        (
            t("社区发现与统计网络分析", "Community detection and network statistics"),
            "op_leiden op_louvain op_lpa communities modularity ergm_oracle ergm_scale ergm_ratio precision",
        ),
        (t("原生算法对照", "Native algorithm comparisons"), "native1 native2"),
        (
            t("子图、快照与掩码", "Subgraphs, snapshots and masks"),
            "context temporal mvcc roaring",
        ),
        (
            t("异常输入与拓扑敏感性", "Invalid inputs and topology sensitivity"),
            "dirty degenerate topologies topology_cpu",
        ),
        (
            t("跨库与跨后端综合分析", "Cross-library and backend analysis"),
            "overview analytics100 analytics10 gpu gpu_errors flight traffic mount inproc flight_errors backend",
        ),
    ]
    for name, keys in groups:
        yield name, [items.pop(key) for key in keys.split()]
    if items:
        raise ValueError(f"Unassigned results: {list(items)}")


def special(c):
    rows = c.rows
    if c.key == "similarity":
        fig, axes = plt.subplots(
            1, 2, figsize=(16.1 * CM, 6.1 * CM), layout="constrained", sharex=True
        )
        for i, (ax, part, title) in enumerate(
            zip(axes, [rows[:4], rows[4:]], ["Jaccard", "Cosine"])
        ):
            panel(ax, "ab"[i], title)
            xs = [row[-1] * 1e7 for row in part]
            labels = [
                r[0][2:]
                .replace("_", " ")
                .replace("flight ring3", "Flight 3")
                .replace("dist tcp3", "Flight 3")
                .replace("gpu wgpu", "wgpu")
                for r in part
            ]
            ax.hlines(range(len(part)), 0, xs, color=COLORS[i], lw=1.4)
            ax.scatter(xs, range(len(part)), s=20, marker=MARKS[i], color=COLORS[i])
            ax.set_yticks(range(len(part)), labels)
            ax.set_ylim(len(part) - 0.45, -0.55)
            ax.set_xticks([0, 2, 4, 6, 8])
            ax.set_xlim(-0.4, 8.4)
            ax.set_xlabel(r"Maximum absolute error ($\times 10^{-7}$)")
            ax.grid(axis="x")
        return fig
    if c.key == "mount":
        fig, axes = plt.subplots(
            1, 2, figsize=(16.1 * CM, 5.1 * CM), layout="constrained"
        )
        for i, (ax, title) in enumerate(
            zip(axes, ["PageRank (ms)", "Coordinator send (MiB)"])
        ):
            panel(ax, "ab"[i], title if i == 0 else title + ", log scale")
            if i == 1:
                # Logarithmic dots keep both the metadata and partition payloads visible.
                ax.set_yscale("log")
                ax.set_ylim(0.001, 1000)
                ax.set_xlim(1.7, 4.3)
                ax.set_xticks([2, 3, 4])
                for j, name in enumerate(["Shipped", "Direct"]):
                    ax.plot(
                        [2, 3, 4],
                        [x[2] for x in rows[j::2]],
                        marker=MARKS[j],
                        color=COLORS[j],
                        label=name,
                        ms=4,
                    )
                ax.set_xlabel("Workers")
                ax.grid(axis="y")
                ax.legend(ncol=2, loc="upper center")
                continue
            for j, name in enumerate(["Shipped", "Direct"]):
                ax.bar(
                    np.arange(3) + (j - 0.5) * 0.36,
                    [x[1 + i] for x in rows[j::2]],
                    width=0.35,
                    label=name,
                    color=COLORS[j],
                    hatch="" if j == 0 else "///",
                    edgecolor="white",
                    lw=0.4,
                )
            ax.set_xticks(range(3), [2, 3, 4])
            ax.set_xlabel("Workers")
            ax.set_ylim(0, max(x[1 + i] for x in rows) * 1.35)
            ax.grid(axis="y")
            ax.legend(ncol=2)
        return fig
    if c.key.startswith("op_"):
        # Whiskers are observed ranges. Interquartile boxes would overstate small samples.
        fig, ax = plt.subplots(
            figsize=(16.1 * CM, (2.2 + 0.44 * len(rows)) * CM), layout="constrained"
        )
        log = max(r[4] for r in rows) > 30 * min(r[2] for r in rows)
        if log:
            ax.set_xscale("log")
        else:
            ax.set_xlim(0, max(r[4] for r in rows) * 1.07)
        for i, (name, n, low, med, high) in enumerate(rows):
            idx = (
                2
                if "wgpu" in name
                else 3
                if "Flight" in name
                else 0
                if name.startswith("TG")
                else 4
            )
            ax.hlines(i, low, high, color=COLORS[idx], lw=1)
            ax.plot([low, high], [i, i], "|", c=COLORS[idx], ms=4, mew=0.6)
            ax.scatter([med], [i], s=16, color=COLORS[idx], marker=MARKS[idx], zorder=3)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_xlabel("Time (ms, log scale)" if log else "Time (ms)")
        ax.grid(axis="x")
        return fig
    if c.key in (
        "communities",
        "modularity",
        "brandes",
        "minhash",
        "build_gpu",
        "ergm_scale",
        "ergm_ratio",
        "roaring",
        "context",
        "jaccard",
        "paths",
        "mvcc",
    ):
        fig, ax = plt.subplots(figsize=(16.1 * CM, 5.55 * CM), layout="constrained")
        names = [r[0] for r in rows]
        discrete = c.key == "mvcc"
        xs = list(range(len(rows))) if discrete else list(map(float, names))
        indices = c.plot
        for j, col in enumerate(indices):
            pairs = [(x, r[col]) for x, r in zip(xs, rows) if r[col] is not None]
            if not pairs:
                continue
            x, y = zip(*sorted(pairs))
            ax.plot(
                x,
                y,
                marker=MARKS[j],
                ms=4,
                color=COLORS[j],
                lw=1,
                label=c.columns[col],
                markeredgewidth=0.35,
                markeredgecolor="white",
                ls=("-", "--", ":", "-.")[j % 4],
            )
        if discrete:
            ax.set_xticks(xs, names)
        if c.key in ("ergm_scale", "brandes", "ergm_ratio"):
            ax.set_xscale("log")
            ax.set_xticks(xs, names)
        if c.key in ("build_gpu", "jaccard", "ergm_scale", "roaring") and all(
            r[i] is None or r[i] > 0 for r in rows for i in indices
        ):
            ax.set_yscale("log")
        if c.key in ("communities", "modularity", "minhash", "brandes"):
            ax.set_ylim(
                min(-0.035, min(r[i] for r in rows for i in indices) - 0.02), 1.04
            )
        ax.grid(axis="y")
        ax.set_xlabel(c.columns[0])
        ax.set_ylabel(
            {
                "communities": "Adjusted Rand index",
                "modularity": "Modularity",
                "brandes": "Rank metric",
                "minhash": "Fraction",
                "context": "Share (%)",
                "paths": "Distance error",
                "mvcc": "Latency (µs)",
                "ergm_ratio": "Time (ms)",
            }.get(c.key, "Time (ms)")
        )
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(indices))
        return fig
    if c.key in ("analytics100", "flight", "gpu", "topologies"):
        fig, ax = plt.subplots(
            figsize=(16.1 * CM, (1.8 + len(rows) * 0.42) * CM), layout="constrained"
        )
        columns = [i for i in range(1, len(c.columns)) if i in c.plot]
        values = np.array(
            [[r[i] if r[i] is not None else np.nan for i in columns] for r in rows]
        )
        # Ratios apply only to the fill. The annotations retain absolute milliseconds.
        keep = np.isfinite(values).any(axis=1)
        values = values[keep]
        scale = np.log2(values / np.nanmin(values, axis=1)[:, None])
        ax.imshow(
            scale, cmap="Blues", aspect="auto", vmin=0, vmax=max(np.nanmax(scale), 1)
        )
        for (y, x), v in np.ndenumerate(values):
            ax.text(
                x,
                y,
                "—" if not np.isfinite(v) else f"{v:.3g}",
                ha="center",
                va="center",
                color="white" if scale[y, x] > 0.59 * max(np.nanmax(scale), 1) else INK,
                fontsize=6.7,
            )
        ax.set_xticks(range(len(columns)), [c.columns[i] for i in columns])
        ax.set_yticks(
            range(len(values)),
            [r[0].replace("_", " ") for r, k in zip(rows, keep) if k],
        )
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("Time (ms)   ·   shading: log2(time / row minimum)")
        return fig
    return None
