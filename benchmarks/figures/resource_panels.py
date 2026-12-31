"""Cross-library tables and figures for the two reports and benchmark pages."""

import hashlib
import json
import math
from statistics import median
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from .plots import plt, CM
from .paper_plots import COLORS, MARKS, INK, panel, save, paper_style

REAL = ("ca-GrQc", "facebook_combined", "citationCiteseer", "web-Google", "roadNet-CA")
TITLES = ("GrQc", "Facebook", "CiteSeer", "Google", "Road-CA")
SCALE = ("1M", "10M", "100M")
LIBS = ("TG", "SciPy", "NetworKit", "igraph", "rustworkx")
OPS = ("BFS", "SSSP", "WCC", "SCC")
RX_TASKS = ("Degree", "K-core", "Cuts", "Bridges", "MSF")
EXTRA = ("TG", "igraph", "NetworKit", "rustworkx", "SciPy", "NetworkX")
LINKS = (
    "https://snap.stanford.edu/data/ca-GrQc.html",
    "https://snap.stanford.edu/data/ego-Facebook.html",
    "https://sparse.tamu.edu/DIMACS10/citationCiteseer",
    "https://snap.stanford.edu/data/web-Google.html",
    "https://snap.stanford.edu/data/roadNet-CA.html",
)
MIB = 2**20


def check_resources(root, revision, native):
    data = json.loads((root / "resources.json").read_text(encoding="utf8"))
    cases = data["cases"]
    if data["revision"] != revision or set(cases) != set(REAL + SCALE):
        raise ValueError("Inconsistent resource benchmark revision or inputs")
    if set(data["driver_sha256"]) != {
        "inputs.py",
        "run.py",
        "worker.py",
        "extended.py",
        "archive.py",
    }:
        raise ValueError("Incomplete experiment code digests")
    for name, digest in data["driver_sha256"].items():
        driver = Path(__file__).parents[1] / "suites" / "resource_study" / name
        if (
            hashlib.sha256(driver.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != digest
        ):
            raise ValueError(f"Changed driver {driver}")
    for case, v in cases.items():
        runs = v["runs"]
        if case != v["input"]["name"] or not all(
            len(v["input"][k]) == 64 for k in ("indptr_sha256", "indices_sha256")
        ):
            raise ValueError("Invalid input provenance")
        for lib in LIBS:
            if set(runs[lib]["tasks"]) != set(OPS):
                raise ValueError((case, lib))
        if runs["rustworkx"]["version"] != "0.18.1":
            raise ValueError("Unexpected rustworkx version")
        if case in SCALE[:2]:
            if not v["gpu_memory"] or not all(
                k in runs for k in ("TG-GPU", "TG-lazy", "SciPy-map")
            ):
                raise ValueError("Missing memory samples")
            for lib, expected in [
                ("TG-GPU", {"BFS", "SSSP", "WCC"}),
                ("TG-lazy", {"BFS", "WCC"}),
                ("SciPy-map", {"BFS", "WCC"}),
            ]:
                if set(runs[lib]["tasks"]) != expected:
                    raise ValueError("Incomplete measurements for " + lib)
            if not any(a + b > 0 for _, a, b in v["gpu_memory"]):
                raise ValueError("No GPU allocations observed")
        if case in SCALE and v["input"]["arcs"] != int(case[:-1]) * 10**6:
            raise ValueError("Wrong graph size")
        for lib, run in runs.items():
            if lib.startswith("TG") and run["native_sha256"] != native:
                raise ValueError(lib)
            if (
                run["load_ms"] <= 0
                or not math.isfinite(run["load_ms"])
                or len(run["load_io"]) != 4
            ):
                raise ValueError("Invalid load measurements")
            if run["end"]["peak_rss"] < run["ready"]["rss"]:
                raise ValueError("Broken high-water mark")
            for name, t in run["tasks"].items():
                if t["check"] != runs["TG"]["tasks"][name]["check"]:
                    raise ValueError(f"{case} {lib} {name} disagrees with reference")
                if len(t["samples"]) != 3 or any(
                    a["ms"] <= 0 or not math.isfinite(a["ms"])
                    for a in [t["warmup"], *t["samples"]]
                ):
                    raise ValueError(f"{case} {lib} {name} incomplete")
        if case in REAL[:2]:
            extra = v["extra"]
            if extra["native_sha256"] != native or len(extra["tasks"]) != 8:
                raise ValueError("Missing structure comparison")
            if extra["rx"] != runs["rustworkx"]["version"] or any(
                not {"TG", "rustworkx"}.issubset(extra["tasks"][op]["ms"])
                for op in RX_TASKS
            ):
                raise ValueError("Inconsistent rustworkx paired sample")
            for task, res in extra["tasks"].items():
                if len(res["orders"]) != 5 or any(
                    sorted(o) != sorted(res["ms"]) for o in res["orders"]
                ):
                    raise ValueError("Incomplete randomized rounds")
                for lib, ms in res["ms"].items():
                    err = res["max_abs"][lib]
                    limit = 1e-6 if task in ("Degree", "PageRank", "Clustering") else 0
                    if (
                        len(ms) != 5
                        or not all(math.isfinite(x) and x > 0 for x in ms)
                        or not 0 <= err <= limit
                    ):
                        raise ValueError((case, task, lib))
    return cases


def p50(case, lib, op):
    return median(v["ms"] for v in case["runs"][lib]["tasks"][op]["samples"])


def rows(cases):
    for kind, names, titles, operations in (
        ("paths", REAL, TITLES, OPS[:2]),
        ("connect", REAL, TITLES, OPS[2:]),
        ("scale", SCALE, SCALE, OPS),
    ):
        for case, label in zip(names, titles):
            for op in operations:
                yield kind, [label, op, *[p50(cases[case], lib, op) for lib in LIBS]]
    for name, label in zip(REAL[:2], TITLES):
        for op, res in cases[name]["extra"]["tasks"].items():
            yield (
                "extra",
                [
                    label,
                    op,
                    *[median(res["ms"][k]) if k in res["ms"] else None for k in EXTRA],
                ],
            )
    for task in RX_TASKS:
        values = []
        for name in REAL[:2]:
            rx, tg = paired_times(cases[name], task)
            delta = rx - tg
            values.extend([float(min(delta)), float(median(delta)), float(max(delta))])
        yield "rx", [task, *values]
    for name, label in zip(REAL + SCALE, TITLES + SCALE):
        yield (
            "peak",
            [
                label,
                *[cases[name]["runs"][lib]["end"]["peak_rss"] / MIB for lib in LIBS],
            ],
        )
    for lib in LIBS:
        run = cases["100M"]["runs"][lib]
        loaded = run["load_ms"] / 1000
        first = run["tasks"]["BFS"]["warmup"]["ms"] / 1000
        later = p50(cases["100M"], lib, "BFS") / 1000
        yield (
            "costs",
            [lib, loaded, first, later, loaded + first, loaded + first + 9 * later],
        )
    for name in SCALE[:2]:
        for lib in ["TG", "TG-lazy", "SciPy", "SciPy-map", "TG-GPU"]:
            case = cases[name]
            run = case["runs"][lib]
            yield (
                "routes",
                [
                    name,
                    lib,
                    run["load_ms"],
                    run["tasks"]["BFS"]["warmup"]["ms"],
                    p50(case, lib, "BFS"),
                    p50(case, lib, "WCC"),
                    run["end"]["peak_rss"] / MIB,
                ],
            )

    for lib in LIBS:
        r = cases["100M"]["runs"][lib]
        calls = [x for t in r["tasks"].values() for x in [t["warmup"], *t["samples"]]]
        yield (
            "io",
            [
                lib,
                r["load_io"][0] / MIB,
                sum(x["io"][0] for x in calls) / MIB,
                r["load_io"][2] / MIB,
                sum(x["io"][2] for x in calls) / MIB,
            ],
        )
    for label in SCALE[:2]:
        c = cases[label]
        times = [p50(c, k, op) for op in ("SSSP", "WCC") for k in ("TG", "TG-GPU")]
        peak = np.max(c["gpu_memory"], axis=0) / MIB
        yield "gpu", [label, peak[1], peak[2], *times]


def table_body(cases, kind, places=3):
    records = []
    prev = None
    for key, vals in rows(cases):
        if key != kind:
            continue
        label = vals[0]
        if key not in ("peak", "costs", "io", "gpu", "rx") and prev != label:
            if prev:
                records.append(r"\midrule")
            prev = label
        best = min((x for x in vals if isinstance(x, (int, float))), default=None)
        cells = []
        for val in vals:
            if val is None:
                cells.append("---")
            elif isinstance(val, str):
                cells.append(val)
            else:
                x = f"{val:.{places}f}"
                cells.append(
                    r"\textbf{" + x + "}"
                    if key not in ("routes", "costs", "io", "gpu", "rx") and val == best
                    else x
                )
        records.append(" & ".join(cells) + r"\\")
    return "\n".join(records)


def pair(height):
    f, axes = plt.subplots(1, 2, figsize=(17 * CM, height * CM), layout="constrained")
    f.get_layout_engine().set(wspace=0.055)
    return f, axes


def empirical_figures(cases, out):
    fig, axes = pair(7.2)
    for ax, letter, op, label in zip(
        axes, "ab", OPS[:2], ["Minimum hops", "Weighted distance"]
    ):
        panel(ax, letter, label)
        for i, lib in enumerate(LIBS):
            for j, case in enumerate(REAL):
                y = j + (i - 2) * 0.165
                values = [
                    v["ms"] for v in cases[case]["runs"][lib]["tasks"][op]["samples"]
                ]
                ax.plot([min(values), max(values)], [y, y], color=COLORS[i], lw=1.6)
                ax.scatter(
                    median(values),
                    y,
                    marker=MARKS[i],
                    s=18,
                    color=COLORS[i],
                    edgecolor="white",
                    linewidth=0.4,
                    zorder=4,
                    label=lib if j == 0 else None,
                )
        ax.set_yticks(range(5), TITLES)
        ax.set_xscale("log")
        ax.set(xlabel="Time (ms, log scale)", ylim=(4.55, -0.53), xlim=(0.18, 6100))
        ax.grid(axis="x")
    axes[0].legend(loc="upper right", frameon=False)
    save(fig, out / "resources_paths")

    fig, axes = pair(7.25)
    for ax, letter, task in zip(axes, "ab", OPS[2:]):
        panel(ax, letter, task + "   /   ms")
        arr = np.array([[p50(cases[name], lib, task) for lib in LIBS] for name in REAL])
        heat = np.log2(arr / arr.min(axis=1, keepdims=True))
        ax.imshow(
            heat,
            cmap=LinearSegmentedColormap.from_list(
                "elapsed", ["#eff6fa", "#84bdd4", "#1c5986"]
            ),
            aspect="auto",
            vmin=0,
            vmax=3.5,
        )
        for (i, j), val in np.ndenumerate(arr):
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.9,
                color="white" if heat[i, j] > 2.55 else INK,
                weight="bold" if heat[i, j] == 0 else "normal",
            )
        ax.set_xticks(range(len(LIBS)), LIBS, fontsize=6.1)
        ax.set_yticks(range(len(REAL)), TITLES)
        ax.tick_params(length=0)
        for edge in ax.spines.values():
            edge.set_visible(False)
    save(fig, out / "resources_components")


def paired_times(case, op):
    times = case["extra"]["tasks"][op]["ms"]
    return np.array(times["rustworkx"]), np.array(times["TG"])


def rustworkx_figure(cases, out):
    fig, axes = pair(9)
    panel(axes[0], "a", "Distance and components")
    panel(axes[1], "b", "Undirected graphs")
    for i, op in enumerate(OPS):
        ratios = [
            p50(cases[k], "rustworkx", op) / p50(cases[k], "TG", op)
            for k in REAL + SCALE
        ]
        axes[0].scatter(
            ratios,
            np.arange(len(ratios)) + (i - 1.5) * 0.17,
            color=COLORS[i],
            marker=MARKS[i],
            s=14,
            label=op,
        )
    axes[0].set_yticks(range(8), TITLES + SCALE)
    axes[0].set_ylim(9.25, -0.55)
    axes[0].axhline(4.5, lw=0.5, color="#b6c4ca")
    for i, case in enumerate(REAL[:2]):
        for j, op in enumerate(RX_TASKS):
            rx, tg = paired_times(cases[case], op)
            x = rx / tg
            y = j + (i - 0.5) * 0.32
            axes[1].plot([min(x), max(x)], [y, y], lw=1, color=COLORS[i])
            axes[1].scatter(
                median(x),
                y,
                color=COLORS[i],
                marker=MARKS[i],
                s=21,
                label=TITLES[i] if j == 0 else None,
            )
    axes[1].set_yticks(range(5), RX_TASKS)
    axes[1].set_ylim(5.62, -0.48)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Elapsed time ratio   (rustworkx / TG)")
        ax.grid(axis="x")
        ax.axvline(1, lw=0.85, ls="--", color=INK, zorder=1)
        ticks = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
        if ax is axes[0]:
            while ax.get_xlim()[1] > ticks[-1]:
                ticks.append(2 * ticks[-1])
        else:
            ticks = ticks[:-1]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_xlim(0.19, ticks[-1] * 1.23)
        ax.legend(
            loc="lower right",
            ncol=2,
            frameon=False,
            columnspacing=0.65,
            handletextpad=0.15,
        )
    save(fig, out / "resources_rustworkx")


def render_resources(cases, root):
    paper_style()
    out = root / "figures"
    lines = []
    for key, places in (
        ("paths", 3),
        ("costs", 2),
        ("scale", 2),
        ("extra", 3),
        ("rx", 3),
        ("peak", 1),
        ("routes", 2),
        ("io", 2),
        ("gpu", 2),
    ):
        lines.append(
            r"\newcommand{\resource"
            + key
            + "}{%\n"
            + table_body(cases, key, places)
            + "%\n}"
        )
    (root / "resource-tables.tex").write_text("\n".join(lines) + "\n", encoding="utf8")

    empirical_figures(cases, out)
    rustworkx_figure(cases, out)

    fig, axes = plt.subplots(2, 2, figsize=(17 * CM, 9.6 * CM), layout="constrained")
    for ax, letter, task in zip(axes.ravel(), "abcd", OPS):
        panel(ax, letter, task if task != "BFS" else "Minimum hops")
        for i, lib in enumerate(LIBS):
            ax.plot(
                range(3),
                [p50(cases[k], lib, task) for k in SCALE],
                lw=1.1,
                marker=MARKS[i],
                mec="white",
                mew=0.4,
                ms=4,
                color=COLORS[i],
                label=lib,
            )
        ax.set_xticks(range(3), SCALE)
        ax.set_yscale("log")
        ax.set_ylabel("Time (ms, log)")
        ax.grid(axis="y", which="major")
    axes[0, 0].legend(
        loc="lower right",
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handlelength=1.3,
        columnspacing=0.6,
    )
    save(fig, out / "resources_scale")

    fig, axes = pair(7.6)
    for ax, letter, step, title in zip(
        axes, "ab", ["ready", "end"], ["After loading", "Peak working set"]
    ):
        panel(ax, letter, title)
        for i, lib in enumerate(LIBS):
            series = []
            for k in SCALE:
                r = cases[k]["runs"][lib]
                series.append(
                    (r["ready"]["rss"] - r["base"]["rss"]) / cases[k]["input"]["arcs"]
                    if step == "ready"
                    else r["end"]["peak_rss"] / MIB
                )
            ax.plot(
                range(3),
                series,
                color=COLORS[i],
                marker=MARKS[i],
                ms=4.6,
                linewidth=1.2,
                label=lib,
            )
        ax.set_xticks(range(3), SCALE)
        ax.set_xlabel("Stored arcs")
        ax.set_ylabel(
            "RSS increase (bytes / arc)" if step == "ready" else "Peak (MiB, log scale)"
        )
        if step == "end":
            ax.set_yscale("log")
        else:
            ax.legend(loc="center", frameon=False, ncol=2, fontsize=6.5)
        ax.grid(axis="y")
    save(fig, out / "resources_rss")

    fig, axes = pair(6.9)
    for ax, letter, k in zip(axes, "ab", SCALE[:2]):
        panel(ax, letter, k + " arcs")
        paths = ["TG", "TG-lazy", "SciPy", "SciPy-map", "TG-GPU"]
        yy = np.arange(len(paths))
        for i, lib in enumerate(paths):
            t = cases[k]["runs"][lib]
            first = t["tasks"]["BFS"]["warmup"]["ms"]
            loaded = t["load_ms"]
            later = p50(cases[k], lib, "BFS")
            ax.plot([first, later], [i, i], color="#9caab4", lw=1.1)
            for j, (v, name) in enumerate(
                [(loaded, "Open"), (first, "First"), (later, "Warm")]
            ):
                ax.scatter(
                    v,
                    i + (0.18 if j == 0 else 0),
                    marker=MARKS[j],
                    color=COLORS[j],
                    s=19,
                    zorder=4,
                    label=name if not i else None,
                )
        ax.set_xscale("log")
        ax.set_yticks(yy, paths)
        ax.set_ylim(5.25, -0.45)
        ax.set_xlabel("Time (ms, log scale)")
        ax.grid(axis="x")
        ax.legend(
            loc="lower center",
            frameon=False,
            ncol=3,
            columnspacing=0.3,
            handletextpad=0.1,
        )
    save(fig, out / "resources_first")
    fig, axes = pair(6.8)
    for ax, letter, k in zip(axes, "ab", SCALE[:2]):
        panel(ax, letter, k + " arcs")
        series = np.array(cases[k]["gpu_memory"])
        x = (series[:, 0] - series[0, 0]) / 1000
        for j, label in enumerate(["Dedicated", "Shared"]):
            ax.step(
                x,
                series[:, 1 + j] / MIB,
                where="post",
                label=label,
                color=COLORS[j],
                lw=1.4,
            )
        ax.set_ylabel("GPU process memory (MiB)")
        ax.set_xlabel("Since first GPU sample (s)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
    axes[0].legend(loc="best", frameon=False)
    save(fig, out / "resources_gpu")


def site_resources(t, cases, base):
    link = t(
        "原始计时、内存记录和校验摘要",
        "Raw timings, memory samples and validation digests",
    )
    yield "## " + t(
        "真实网络、规模扩展与资源利用", "Real graphs, scaling and resource use"
    )
    yield ""
    yield t(
        "每张图、每个库单独启动进程。CPU 线程上限设为 1，每项预热一次后测三次。记录从 Python 调用到结果返回的耗时，表中给出中位数。首列短名依次代表以下五个公开数据集。",
        "One process per graph and library. We set CPU thread counts to one and measured three calls after one warmup. Times include returning results to Python. The five public datasets appear in the following order.",
    )
    yield ""
    yield " · ".join(f"[{name}]({url})" for name, url in zip(TITLES, LINKS))
    yield ""
    yield f"[{link}]({base}resources.json)"
    yield ""
    yield t(
        "保留网页链接方向，其余图对称展开，去重并去自环。出度最大的节点为起点，并列取最小编号。BFS 比较完整跳数向量，SciPy 调用无权 Dijkstra。加权最短路使用合成边权 1 + ((u XOR v) mod 8)。分量按每组最小节点编号对齐。",
        "Google links retain direction. Other graphs use both orientations. We removed loops and duplicates. The lowest ID of maximum out-degree is the source. BFS compares full hop vectors with unweighted Dijkstra in SciPy. Weighted paths use 1 + ((u XOR v) mod 8). Partitions are canonicalized by smallest vertex.",
    )
    yield ""
    yield t(
        "rustworkx 0.18.1 以每批 25 万条边构造 PyDiGraph。BFS 包括将 digraph_bfs_layers 返回的各层节点写入跳数向量。加权 Dijkstra 通过 float 回调取权。距离映射和分量集合在计时结束后按节点编号对齐，用于校验。",
        "rustworkx 0.18.1 builds PyDiGraph in batches of 250,000 arcs. BFS timing includes filling a hop vector from digraph_bfs_layers. Weighted Dijkstra reads edge costs through float. We align distance maps and component collections by vertex ID after timing for verification.",
    )
    yield ""
    yield t(
        "Google 上 TG 返回跳数比 SciPy 少用约 220 ms。按合成边权求最短距离时，SciPy 少用约 75 ms。路网中两者的加权查询仅相差约 9 ms。下表将两种距离分开。",
        "TG saves about 220 ms against SciPy for Google hop counts. With the synthetic weights, SciPy saves about 75 ms. The weighted gap for Road-CA is only about 9 ms. The two distance tasks are reported separately.",
    )
    yield ""
    specs = [
        (
            "paths",
            "paths",
            t("真实网络的距离查询（ms）", "Distances on public graphs (ms)"),
        ),
        (
            "connect",
            "components",
            t("弱连通与强连通（ms）", "Weak and strong components (ms)"),
        ),
        (
            "extra",
            None,
            t("无向网络上的八项对照（ms）", "Eight undirected comparisons (ms)"),
        ),
        (
            "scale",
            "scale",
            t("百万至亿边（ms）", "One million to 100 million arcs (ms)"),
        ),
        ("peak", "rss", t("进程峰值工作集（MiB）", "Peak process working set (MiB)")),
        ("routes", "first", t("首次与重复调用（ms）", "First and warm calls (ms)")),
    ]
    for key, plot, title in specs:
        yield "### " + title
        yield ""
        if plot:
            yield f"![{title}]({base}figures/resources_{plot}.svg)"
            yield ""
        if key == "connect":
            yield t(
                "CiteSeer 上 igraph 的 SCC 首次调用为 389.06 ms，后续中位数为 18.19 ms。TG 对应为 89.75 和 98.71 ms。只求一次与反复查询会得出不同的选择。",
                "For CiteSeer SCC, igraph took 389.06 ms on first use and 18.19 ms at the warm median. TG took 89.75 and 98.71 ms. The preferred library changes with query count.",
            )
            yield ""
        if key == "extra":
            yield t(
                "在 GrQc 和 Facebook 上转回无向简单图，预热一次，随机交错测量五轮。度、聚类系数和 PageRank 逐点最大绝对误差上限为 10⁻⁶。其余结果检查离散结构和最小森林总权重。横线表示未测。",
                "GrQc and Facebook use simple undirected graphs. One warmup, five shuffled rounds. Maximum absolute error must stay below 10⁻⁶ on degree, clustering and PageRank. Other checks cover discrete outputs and total forest weight. Dashes mark missing trials.",
            )
            yield ""
        if key == "scale":
            yield t(
                "固定每个节点 20 条出边，四个强分量依次单向连接。十万节点的主性能图另行测量。",
                "Each vertex has 20 outgoing arcs. Four strong components are linked in one direction. The main 100K graph is a separate experiment.",
            )
            yield ""
        if key == "peak":
            yield t(
                "亿边输入的 TG 和 SciPy 建图后增量分别约为 8.61 和 8.21 字节/邻接项。整轮峰值相差约 873 MiB，TG 较低。",
                "Post-load working set growth on 100M arcs was about 8.61 bytes per arc for TG and 8.21 for SciPy. Across all four tasks TG peaked about 873 MiB lower.",
            )
            yield ""
        if key == "routes":
            yield t(
                "从文件开始，按加载时间加首次调用、再累加后续中位时间估算，亿边图上的一次跳数查询以 SciPy 较快。TG 在第三次同源查询时收回加载差价。以下两档还比较预先准备的 IPC 和映射 CSR。",
                "For 100M arcs, load plus the first hop query favors SciPy. Adding subsequent medians puts TG ahead on the third query from the same vertex. The smaller cases below include prepared IPC and mapped CSR.",
            )
            yield ""
        if key == "peak":
            yield t(
                "Windows 峰值工作集覆盖解释器、输入转换、图结构、计算结果与核验。亿边测试中 igraph 分十批建图。rustworkx 加载后净增 24.83 字节/邻接项。其峰值为 3,584 MiB，在建图阶段出现。",
                "Windows peak working set includes imports, graph conversion, output and validation. On 100M arcs igraph builds one graph in ten batches. rustworkx added 24.83 bytes per arc and reached its peak of 3,584 MiB during loading.",
            )
            yield ""
        if key == "scale":
            yield t(
                "亿边档的重复调用中，TG 的跳数查询与强连通分量最快。加权路径以 SciPy 的 7.75 秒最短。igraph 的弱连通首次调用 10.80 秒，后续中位数为 0.41 秒。",
                "On 100M arcs, TG leads on warm hop queries and SCC. SciPy leads on weighted paths at 7.75 seconds. For WCC, igraph took 10.80 seconds on first use and 0.41 seconds at the warm median.",
            )
            yield ""
        if key == "extra":
            yield t(
                "Facebook 上只求局部聚类系数，igraph 用时 24.15 ms，TG 为 33.42 ms。要逐点三角形数时，igraph 需先列举再计数，用时 1,014 ms，TG 直接返回计数与聚类统计，用时 30.62 ms。",
                "For Facebook clustering, igraph took 24.15 ms versus 33.42 ms for TG. For per-node triangles, igraph enumeration and tallying took 1,014 ms. TG returned counts together with clustering in 30.62 ms.",
            )
            yield ""
        headers = ["Graph", "Task", *LIBS]
        if key == "extra":
            headers = ["Graph", "Task", *EXTRA]
        if key == "peak":
            headers = ["Graph", *LIBS]
        if key == "routes":
            headers = [
                "Graph",
                "Path",
                "Open",
                "First hops",
                "Warm hops",
                "WCC",
                "Peak MiB",
            ]
        yield "| " + " | ".join(headers) + " |"
        yield "| --- |" + " ---: |" * (len(headers) - 1)
        for k, values in rows(cases):
            if key != k:
                continue
            yield (
                "| "
                + " | ".join(
                    v if isinstance(v, str) else "—" if v is None else f"{v:.3f}"
                    for v in values
                )
                + " |"
            )
        yield ""
    yield "### " + t(
        "rustworkx 与 TG 的任务差异", "Task selection with rustworkx and TG"
    )
    yield ""
    yield f"![rustworkx / TG]({base}figures/resources_rustworkx.svg)"
    yield ""
    yield t(
        "时间比大于 1 表示 TG 耗时较短。左图取独立进程中各自的中位数相除。右图按同一轮配对，点是五轮时间比的中位数，线段是最小值到最大值。两张图的最小生成森林均由 rustworkx 更快返回。Facebook 上它每轮节省 15.025 至 17.878 ms。同一张图上改求核数，TG 每轮节省 16.303 至 22.135 ms。",
        "Ratios above 1 favor TG. The left panel divides the two medians from separate processes. The right panel shows the median and range of five within-round ratios. rustworkx returns minimum spanning forests sooner on both graphs. On Facebook it saves 15.025 to 17.878 ms per round. Computing core numbers on the same graph saves 16.303 to 22.135 ms per round with TG.",
    )
    yield ""
    yield "### " + t("GPU 进程显存与文件读取", "GPU process memory and file reads")
    yield ""
    yield f"![GPU]({base}figures/resources_gpu.svg)"
    yield ""
    yield t(
        "TG-GPU 显式执行 wgpu，按进程采样专用和共享显存。千万边档的加权最短路，TG CPU 为 678 ms，wgpu 为 484 ms，SciPy 为 439 ms。TG-lazy 打开 IPC，SciPy-map 映射 CSR。预先生成文件的耗时单列在测试范围之外。进程读取计数和整机物理读盘计数分别保留在归档里。",
        "TG-GPU explicitly uses wgpu. Dedicated and shared memory are sampled per process. For weighted paths at 10M, TG CPU took 678 ms, wgpu 484 ms and SciPy 439 ms. TG-lazy opens IPC and SciPy-map maps CSR arrays prepared before timing. The archive separates process reads and system-wide physical disk traffic.",
    )
    yield ""
    yield "| Graph | Dedicated MiB | Shared MiB | Process read MiB (TG / SciPy) |"
    yield "| --- | ---: | ---: | ---: |"
    for case in SCALE[:2]:
        c = cases[case]
        peak = np.max(c["gpu_memory"], axis=0) / MIB
        rd = [c["runs"][x]["load_io"][0] / MIB for x in ("TG", "SciPy")]
        yield f"| {case} | {peak[1]:.2f} | {peak[2]:.2f} | {rd[0]:.2f} / {rd[1]:.2f} |"
    yield ""
