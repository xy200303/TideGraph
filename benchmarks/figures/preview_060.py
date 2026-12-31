"""Regenerate the two 0.6.0 reports and site from the archived measurements."""

import json
import math
from .resource_panels import check_resources, render_resources, site_resources
from .report_choices import read_cross, cross_rows, LIBS
from .preview_tex import legends, report
from .study_render import checked_study, markdown, publish_index
from .study_tables import ms, read as study_read
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/benchmarks/0.6.0"
SITE = ROOT / "website/src"
REV = "2f1a6d41a78cc5bb2bdab9ef9c5838aad4d170ee"
LINK = "https://github.com/xy200303/TideGraph"
SUITES = {"bfs_cache": 12, "pagerank": 6, "mst": 12, "sbm": 6, "operator_cost": 6}
ROUTES = ("cpu", "lazy", "wgpu", "inproc", "igraph")
MACHINE = "AMD Ryzen 7 H 255 · Radeon 780M · 47.3 GiB · Windows x64"


def check(condition, name):
    if not condition:
        raise ValueError(f"Invalid benchmark evidence: {name}")


def read(name, n):
    data = json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))
    check(
        data["revision"] == REV
        and data["warmups"] == 3
        and data["samples_per_case"] == n
        and data["rayon_num_threads"] == "8",
        name,
    )
    return data


def verify(case, n):
    vs = sorted(case["samples_ms"])
    check(len(vs) == n and all(math.isfinite(v) and v > 0 for v in vs), "durations")
    for q in (50, 95):
        check(case[f"p{q}_ms"] == vs[math.ceil(q * n / 100) - 1], f"p{q}")


def evidence():
    native = {}
    for suite, size in SUITES.items():
        d = read(suite, 31)
        check(
            d["verified"]
            and not d["dirty"]
            and not d["debug_assertions"]
            and d["operator"] == suite
            and d["unit"] == "ms",
            suite,
        )
        rows = d["cases"]
        check(
            len(rows) == len({(r["case_id"], r["strategy"]) for r in rows}) == size,
            suite,
        )
        inputs = {}
        for row in rows:
            verify(row, 31)
            check(
                inputs.setdefault(row["case_id"], row["input_sha256"])
                == row["input_sha256"],
                suite,
            )
        native[suite] = rows
    py = read("python", 15)
    check((py["nodes"], py["edges"], py["seed"]) == (32768, 262144, 60811), "graph")
    for op in ("ipc", "bfs", "pagerank"):
        keys = ("full", "lazy") if op == "ipc" else ROUTES
        group = py[op]
        check(
            set(group["cases"]) == set(keys)
            and len(group["rounds"]) == 15
            and all(sorted(r) == sorted(keys) for r in group["rounds"]),
            op,
        )
        for case in group["cases"].values():
            verify(case, 15)
            check(0 <= case["max_error"] <= (1e-5 if op == "pagerank" else 0), op)
    checks = json.loads((OUT / "checks.json").read_text(encoding="utf8"))
    check(
        checks["revision"] == REV and checks["native_sha256"] == py["native_sha256"],
        "check build",
    )
    cases = checks["results"]
    for k in ("NaN", "infinity", "endpoint", "indptr", "indices", "source"):
        check(cases[k] == "InvalidArgumentError", k)
    check(cases["GPU SCC"] == "BackendUnsupportedError", "explicit GPU")
    for k, n, components in (
        ("isolates", 4, 4),
        ("chain", 65536, 65536),
        ("cycle", 65536, 1),
        ("star", 65536, 65536),
    ):
        check(cases[k] == {"bfs_matches": n, "scc_count": components}, k)
    return native, py


def chapters(native, py, en):
    def t(zh, english):
        return english if en else zh

    def ms(op, case, strategy):
        row = next(
            c for c in native[op] if c["case_id"] == case and c["strategy"] == strategy
        )
        return f"{row['p50_ms']:.3f} ms"

    def pair(op, case, a, b):
        return ms(op, case, a) + " → " + ms(op, case, b)

    names = {
        "cpu": t("常驻 CPU", "Resident CPU"),
        "lazy": t("按需 IPC · CPU", "Lazy IPC · CPU"),
        "inproc": t("进程内双分区", "Two local partitions"),
        "wgpu": "GPU · wgpu",
        "igraph": "python-igraph",
    }
    stories = [
        (
            "bfs_cache",
            t("BFS 怎样受访问顺序影响", "When a BFS revisits a block"),
            t(
                "在 8,192 个节点中只连一条 127 边的路径。每块 512 行，顺序组读完一个块再前进，回访组轮流访问 16 块，共轮转 8 次。每次清空解码缓存，保留系统页缓存。",
                "A 127-edge path spans 16 blocks of 512 rows. Ordered traversal visits eight rows before leaving a block. Revisit cycles over the blocks eight times. The decoded cache starts empty each call. OS pages stay warm.",
            ),
            t(
                "对照固定窗口与 LRU，GraphAr 回访组的中位耗时为 ",
                "Switching from a window to LRU on GraphAr revisits gives ",
            )
            + pair("bfs_cache", "revisit", "graphar_window", "graphar_lru")
            + t(
                "。顺序读时，固定窗口反而比 LRU 快约 10 ms。选择缓存策略前，先检查查询是否经常回到读过的块。",
                ". For ordered reads the fixed window saved about 10 ms over LRU. Check how often queries revisit a block before choosing a cache.",
            ),
        ),
        (
            "pagerank",
            t("PageRank 的状态分页成本", "Paging PageRank state"),
            t(
                "三种策略都按需读 IPC。8,193 个节点，阻尼 0.875，固定 4 轮。resident 将迭代状态留在内存，paged_scores 将分数分页，paged 还会分页存放累加器。回调复制结果计入耗时。",
                "All cases read lazy IPC. Run four iterations on 8,193 nodes at damping 0.875. Only the state policy changes. Keep it resident, page the scores, or page both scores and accumulators. Timing includes the output callback copy.",
            ),
            t(
                "在目标分散的 striped 组，常驻状态到完全分页的中位耗时为 ",
                "On striped destinations, resident to fully paged state gives ",
            )
            + pair("pagerank", "striped", "resident", "paged")
            + t(
                "。各组均读 68 块。在分散目标上，只将分数分页可将中位耗时控制在约 15 ms，比同时将累加器分页省约 31 ms。",
                ". All read 68 blocks. Paging only scores held the scattered median near 15 ms, saving roughly 31 ms over paging both vectors.",
            ),
        ),
        (
            "mst",
            t("同一拓扑，边权改变了算法表现", "Edge weights change the MST ranking"),
            t(
                "固定 65,536 节点的拓扑，分别生成随机权重和低权链。另用 16,384 节点的已知生成树检验结果。轮换调用顺序，按用户指定的算法执行。",
                "Keep the 65,536-node topology fixed and vary the weights. A separate 16,384-node fixture has a known tree. Each round rotates the order of explicitly selected algorithms.",
            ),
            t(
                "常驻输入从 Kruskal 换为 Borůvka，随机权组为 ",
                "Resident Kruskal to Borůvka on random weights gives ",
            )
            + pair("mst", "random_65536", "resident_kruskal", "resident_boruvka")
            + t("，低权链为 ", ". With a light chain it gives ")
            + pair("mst", "light_chain_65536", "resident_kruskal", "resident_boruvka")
            + t(
                "。权重分布改变了算法的先后次序。IPC 的 Kruskal 记录一次整图物化，Borůvka 为零次。",
                ". The weight pattern reverses the order. IPC Kruskal records one full materialization. Borůvka records none.",
            ),
        ),
        (
            "sbm",
            t("已知分组的连边概率估计", "Estimating block probabilities"),
            t(
                "在无向简单图上拟合 SBM。小图有 6 个节点和 2 组，枢纽图有 16,384 个节点和 8 组。计时包含绑定成员关系和解析极大似然求解，排除文件导出。",
                "Fit an SBM on simple undirected graphs. Six vertices form two groups in the small case. The hub graph has 16,384 vertices in eight groups. Timing covers membership binding and analytic MLE, excluding file export.",
            ),
            t(
                "枢纽图从常驻到按需 IPC 的中位耗时为 ",
                "On the hub graph, moving from resident to lazy IPC gives ",
            )
            + pair("sbm", "hub", "resident", "ipc")
            + t(
                "。中位数约翻倍，P95 却从 0.93 升至 4.98 ms。若在固定分组上反复拟合，保留常驻图可以缩短尾部延迟。",
                ". Median time doubled while P95 rose from 0.93 to 4.98 ms. Keeping the graph resident reduces tail latency for repeated fits on fixed groups.",
            ),
        ),
        (
            "operator_cost",
            t("分桶何时值得做", "When bucketing pays off"),
            t(
                "2,048 个事件按时间递增，每行最多连接同组中紧随其后的 4 个事件。比较全对枚举与按组筛选。计时包含候选准备和 CSR 组装。边数列为构图输出。",
                "For 2,048 time-ordered events, select up to four later events in the same group. Compare all pairs with bucketed candidates, including setup and CSR assembly. The edge column counts output edges.",
            ),
            t(
                "均匀 16 桶从全对到分桶为 ",
                "For 16 balanced buckets, all pairs to bucketed gives ",
            )
            + pair("operator_cost", "uniform_16", "all_pairs", "bucket_by")
            + t(
                "。单桶仍需检查大量候选。先看分组分布，再决定是否建索引。逐行核验邻居与权重。",
                ". A single bucket still leaves most candidates. Inspect the group distribution before indexing. Neighbors and weights are verified row by row.",
            ),
        ),
    ]
    results = []
    for key, op in (("ipc", "IPC"), ("bfs", "BFS"), ("pagerank", "PageRank")):
        for name, c in py[key]["cases"].items():
            err = f"{c['max_error']:.2e}" if key == "pagerank" else "0"
            results.append([op, name if key == "ipc" else names[name], *timing(c), err])
    yield (
        "python",
        t("从打开图到返回结果", "Opening a graph and returning results"),
        t(
            "32,768 个节点，每行有 8 个不同的出邻居。环保证全图可达，部分行指向节点 0。种子 60811。IPC 每块 4,096 行，打开时间不含随后的验证遍历。算子使用已打开的图，计入 Python 返回结果。",
            "32,768 nodes with eight distinct successors each. A cycle ensures reachability and extra links favor node zero. Seed 60811. IPC blocks span 4,096 rows. Open time excludes the verification traversal. Operators use open graphs and include result delivery.",
        ),
        [
            t("操作", "Task"),
            t("路径", "Path"),
            "P50 ms",
            "P95 ms",
            t("最大误差", "Max error"),
        ],
        results,
        t(
            "若以 20 ms 为限，PageRank 的常驻 CPU、GPU 和双分区分别有 15、14 和 10 次按时完成。BFS 从 0 出发，逐点对照 SciPy 无权最短路。PageRank 对照双精度迭代，报告最大全列 L1 误差。TG 阻尼 0.85，最多 100 轮，容差 1e-7。igraph 使用 PRPACK。各路径每轮随机排序，预热 3 轮，采样 15 轮。P95 即最慢一次。",
            "At 20 ms, 15 CPU, 14 GPU and 10 two-partition PageRank trials finished in time. BFS from 0 matches SciPy hop counts. PageRank reports the maximum L1 error against a double-precision iteration. TG uses damping 0.85, 100 iterations at most and tolerance 1e-7. igraph uses PRPACK. Random order each round, three warmups and 15 timed rounds. P95 is the slowest observation.",
        ),
    )
    for key, title, intro, note in stories:
        yield (
            key,
            title,
            intro,
            [
                t("样本", "Case"),
                t("策略", "Strategy"),
                t("边数", "Edges"),
                "P50 ms",
                "P95 ms",
            ],
            [
                [r["case_id"], r["strategy"], f"{r['edges']:,}", *timing(r)]
                for r in native[key]
            ],
            note,
        )


def timing(c):
    return [f"{c['p50_ms']:.4f}", f"{c['p95_ms']:.4f}"]


def generate(native, py, en):
    def t(zh, english):
        return english if en else zh

    suffix = ".en" if en else ""
    pdf = f"report{suffix}.pdf"
    notes = legends(t)
    headline = t("图计算性能实测", "Graph performance study")
    title = t("TideGraph 0.6.0 正式版", "TideGraph 0.6.0 release")
    study = checked_study(t, REV)
    cross = read_cross(OUT, REV, py["native_sha256"])
    resources = check_resources(OUT, REV, py["native_sha256"])
    tables = list(chapters(native, py, en))
    if not en:
        publish_index(t, study, tables)
        render_resources(resources, OUT)
    sub = t(
        "五张公开网络及百万至亿边合成图对照 TG、NetworKit、igraph、SciPy 与 rustworkx。另列 petgraph、NetworkX、NumPy 与 scikit-learn 对照。涵盖构图、常驻和按需图分析、物理 GPU、回环 Flight、统计推断及异常输入。双机扩展仍待验收。",
        "Five public graphs and up to 100 million synthetic arcs. Compare TG, NetworKit, igraph, SciPy and rustworkx, with separate comparisons for petgraph, NetworkX, NumPy and scikit-learn. The study covers construction, resident and lazy graphs, physical GPU, loopback Flight, inference and stress cases. Multi-host acceptance is pending.",
    )
    protocol = t(
        "主横评使用 8 个 Rayon 线程。真实网络、规模与资源横评使用单线程配置。各项测量次数见原始记录，时间单位为毫秒。扩展实验另用 15 次 Python、31 次 Rust 计时，均预热 3 次，P95 取升序第 15、30 项。不同规模与返回值的任务分开解读。",
        "Main comparisons use eight Rayon threads. Real-world, scale and resource tests use single-thread CPU settings. Individual trial counts are recorded with the measurements. Times are milliseconds. Supplementary trials use three warmups and 15 Python or 31 Rust samples, taking P95 at ranks 15 and 30. Compare like workloads and return types.",
    )
    date = max(
        [py["date_utc"][:10]]
        + [r["ended_utc"][:10] for r in study_read("manifest")["runs"].values()]
    )
    toolchain = study_read("performance")["environment"]["versions"]
    versions = f"Python {py['python']} · igraph {py['igraph']} · NumPy {py['numpy']} · SciPy {py['scipy']} · rustworkx {toolchain['rustworkx']} · NetworKit {resources['1M']['runs']['NetworKit']['version']} · petgraph {toolchain['petgraph']} · NetworkX {toolchain['networkx']} · scikit-learn {toolchain['scikit_learn']}"
    identity = t(
        f"本报告随 0.6.0 正式版发布。实测引擎为发布前的提交 {REV[:10]}，当时的包清单标记为 {py['package_version']}。复现实验请检出该提交。",
        f"This report accompanies the 0.6.0 release. Measurements used the earlier engine commit {REV[:10]}, whose package metadata reads {py['package_version']}. Check out that commit to reproduce the results.",
    )
    base = "/benchmarks/0.6.0/"
    method = t("采样方法", "Sampling")
    link = f"{LINK}/tree/{REV}"
    md = [
        "---",
        f'title: "{title} · {headline}"',
        f'description: "{sub}"',
        "---",
        "",
        f"[{t('技术报告', 'Technical report')} (PDF)]({base}{pdf}) · "
        f"[{t('实测源码', 'Measured source')}]({link}) · "
        f"[{t('历史报告', 'Archive')} 0.5.7](/benchmarks/0.5.7/report.pdf)",
        "",
        f"[{t('评测清单与复现', 'Coverage and reproduction')}]({base}README.md) · "
        f"[{t('版本与文件摘要', 'Run manifest')}]({base}study/manifest.json) · "
        f"[{t('独立对拍记录', 'Parity tests')}]({base}study/parity.json)",
        "",
        f"## {method}",
        "",
        f"{date} UTC · {MACHINE}",
        "",
        versions,
        "",
        identity,
        "",
        protocol,
        "",
        t(
            "算子页中的点为中位数，横线覆盖实测最小值至最大值。n 为计时次数。TG CPU 和 wgpu 从 Rust 调用，TG Python 与其他 Python 库保留结果返回成本。Flight 后的数字表示本机 Worker 数，GAR 表示 GraphAr 输入。不同的校验图单独注明，三 Worker 核验不外推至其他规模。",
            "Operator plots show medians and observed ranges across n trials. TG CPU and wgpu use Rust. TG Python and Python peers include result delivery. Flight numbers denote local worker counts. GAR denotes GraphAr input. Validation uses separate graphs and the three-worker checks apply only to that configuration.",
        ),
        "",
    ]
    md.extend(site_resources(t, resources, base))
    md.extend(
        [
            "## " + t("六库同图计时", "Six libraries on identical graphs"),
            "",
            t(
                "两张图各 10,000 个节点、38,200 条输入边。CPU 单线程配置，图准备完成后预热两轮，每轮随机排列各库，计时 11 轮。表中为 Python 调用中位数（ms），横线表示未测。每次返回后与 NetworkX 核对。",
                "Each graph has 10,000 vertices and 38,200 input edges. Single-thread CPU settings, two warmups and eleven measured rounds in shuffled order after graph preparation. Tables show median Python call times in ms. Dashes mark unmeasured cells. Each output was checked against NetworkX.",
            ),
            "",
            f"![{t('最快对照库与 TG 的耗时比', 'Fastest peer time divided by TG time')}]({base}figures/study_peers.svg)",
            "",
            t(
                "左图比较中位耗时，右图按轮配对并标出四分位区间。比值超过 1 时 TG 较快。两图的最小生成森林都以 igraph 最快，分别比 TG 少约 5.02 和 4.35 ms。三角形任务中 igraph 先列出三角形再按节点计数，TG 直接返回逐点计数及聚类统计。",
                "Left, ratio of medians. Right, paired medians and interquartile ranges. Ratios above one favor TG. For minimum spanning forests igraph saved 5.02 and 4.35 ms over TG. For per-node counts igraph enumerated triangles before counting them. TG returned counts with clustering statistics.",
            ),
            "",
            f"[{t('逐次计时与核验摘要', 'Raw timings and checks')}]({base}cross_library.json) · [{t('数据索引', 'Data index')}]({base}index.json)",
            "",
        ]
    )
    for kind, label in (
        ("hubs", t("优先连接图", "Preferential attachment")),
        ("ring", t("重连环格图", "Rewired ring lattice")),
    ):
        md.extend(
            [
                "### " + label,
                "",
                "| Task | " + " | ".join(LIBS) + " |",
                "| --- |" + " ---: |" * len(LIBS),
            ]
        )
        md.extend("| " + " | ".join(row) + " |" for row in cross_rows(cross[kind]))
        md.append("")
    md.extend(markdown(t, study, base))
    md.extend(
        [
            "## "
            + t(
                "工作集与输入分布的补充实验",
                "Supplemental working set and input experiments",
            ),
            "",
        ]
    )
    for key, heading, intro, cols, rows, note in tables:
        svg = f"{base}figures/{key}.svg"
        md.extend(
            [
                f"### {heading}",
                "",
                intro,
                "",
                f"[![{heading}]({svg})]({svg})",
                "",
                notes[key],
                "",
                "| " + " | ".join(cols) + " |",
                "| --- | --- | ---: | ---: | ---: |",
                *["| " + " | ".join(row) + " |" for row in rows],
                "",
                note,
                "",
                f"[{t('逐次样本', 'Raw timings')} · {key}.json]({base}{key}.json)",
                "",
            ]
        )
    edges = t("异常输入与退化拓扑", "Invalid input and degenerate graphs")
    failures = t(
        "NaN、无穷权重、越界端点、错误的 CSR 尾指针、越界邻居和非法 BFS 起点均返回 InvalidArgumentError。显式请求 GPU 执行 SCC 返回 BackendUnsupportedError。",
        "NaN and infinite weights, invalid endpoints, an inconsistent final CSR pointer, an invalid neighbor and an invalid BFS source all raised InvalidArgumentError. Explicit GPU SCC raised BackendUnsupportedError.",
    )
    topology = t(
        "CPU 上逐点核验从节点 0 出发的最短跳数和强连通分量总数。4 个孤立节点产生 4 个分量。65,536 节点的单向链和外向星各产生 65,536 个分量，首尾相接的单向环仅产生 1 个分量。这些正确性检查不计时。",
        "CPU checks cover every BFS distance from node 0 and the SCC count. Four isolated vertices produced four components. A directed chain and an outward star of 65,536 vertices each produced 65,536 components. Closing the chain into a directed cycle reduced the count to one. These checks are untimed.",
    )
    md.extend(
        [
            f"## {edges}",
            "",
            failures,
            "",
            topology,
            "",
            f"[{t('核验记录', 'Checks')} · checks.json]({base}checks.json)",
            "",
        ]
    )
    repeat = t("复现与适用范围", "Reproduction and limits")
    limits = t(
        "同一设备上，驱动、后台负载、文件缓存和 CPU 频率都会影响耗时。小数位用于核对样本，不表示测量精度。GPU 指定 wgpu，未测试 CUDA。igraph 返回距离与排名的实现和停止条件不同。请用业务数据重复实验后再选择执行路径。",
        "Drivers, host load, file caching and CPU frequency affect results. Extra digits aid cross-checks, not precision. The GPU path explicitly requests wgpu. CUDA was not tested. igraph uses different implementations and stopping criteria. Repeat with representative inputs before choosing a path.",
    )
    steps = t(
        "横评使用 8 个 Rayon 线程，BLAS 上限为 8 线程，扩展小图对照使用 1 个 BLAS 线程。按复现文档从独立目录运行各套件。用清单验证源码、输入与结果摘要。",
        "Use eight Rayon threads and a BLAS limit of eight for the long study. The supplemental small graph uses one BLAS thread. Run in an isolated directory and verify the manifest and input digests.",
    )
    md.extend(
        [
            f"## {repeat}",
            "",
            steps,
            "",
            limits,
            "",
            f"[{t('复现步骤与原始数据', 'Reproduction and data')}]({base}README.md)",
            "",
        ]
    )
    md.extend(
        [
            "## " + t("结论", "Conclusion"),
            "",
            t(
                "在 10 万节点图上，常驻 CPU 的 PageRank 中位耗时低于 GPU，单源最短路则以 GPU 用时较短。BFS 的回访实验与生成树的边权实验都表明，输入分布会改变执行策略的相对表现。",
                "On the 100K graph, resident CPU took less time on PageRank while GPU took less time on SSSP. BFS block reuse and spanning tree edge weights changed the relative performance of the strategies.",
            ),
            "",
        ]
    )
    (SITE / f"content/docs/evaluation/benchmarks{suffix}.mdx").write_text(
        "\n".join(md), encoding="utf8"
    )
    report(en, pdf, tables, py, study, cross)


def main():
    native, py = evidence()
    summary = {"revision": REV}
    analytics = study_read("performance")["python_competitors"]["w4_analytics_100k"]
    for op in ("sssp", "scc"):
        summary[op] = {key: ms(row[op]) for key, row in analytics.items()}
    checked_study(lambda zh, en: zh, REV)
    (SITE / "data/preview.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    for en in (False, True):
        generate(native, py, en)


if __name__ == "__main__":
    main()
