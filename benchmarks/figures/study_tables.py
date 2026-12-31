"""Build the long-form comparison tables from the dedicated 0.6.0 measurements."""

from dataclasses import dataclass
import json
import math
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "docs/benchmarks/0.6.0/study"


def read(key):
    return json.loads((DATA / f"{key}.json").read_text(encoding="utf8"))


def ms(item):
    if item is None:
        return None
    if "hot_cached" in item:
        return ms(item["hot_cached"])
    samples = item["samples_ms"]
    if len(samples) != item["runs"] or not all(
        math.isfinite(x) and x > 0 for x in samples
    ):
        raise ValueError(item)
    median = statistics.median(samples)
    if not math.isclose(median, item["median_ms"], rel_tol=1e-10):
        raise ValueError("Invalid median")
    return median


@dataclass
class Chapter:
    key: str
    file: str
    title: str
    introduction: str
    columns: list
    rows: list
    plot: tuple
    note: str


def comparison(t):
    d = read("performance")
    r = d["rust"]
    competitors = d["python_competitors"]
    a = r["w1_ingestion_100k"]
    b = competitors["w1_ingestion_100k"]
    rust = r["w4_analytics_100k"]
    cpu = rust["tidegraph_cpu"]
    gpu = rust["tidegraph_gpu_wgpu"]
    py = competitors["w4_analytics_100k"]
    methods = (
        "pagerank",
        "ppr",
        "eigenvector",
        "katz",
        "hits",
        "bfs",
        "sssp",
        "wcc",
        "scc",
        "k_core",
        "triangles",
        "lpa",
        "leiden",
        "louvain",
        "mst",
        "betweenness_k64",
    )
    libs = ("tg_python", "igraph", "rustworkx", "scipy_csgraph", "networkx")

    def times(op, data, engines):
        return [ms(data.get(key, {}).get(op)) for key in engines]

    small = competitors["w4_analytics_10k"]
    sdk = py["tg_python"]
    sample = ["pagerank", "bfs", "sssp", "scc", "wcc", "k_core"]
    rows = [[op, ms(cpu[op]), *times(op, py, libs[:3])] for op in sample]
    check = sdk["validation"]
    yield Chapter(
        "overview",
        "performance",
        t("横评概览与读表方法", "Reading the head-to-head results"),
        t(
            "同一份 10 万节点有向边表分别交给各库。核心数值是调用耗时中位数，单位为毫秒。Rust 调用与返回 Python 对象的开销不同。优先在同一语言入口之间比较。",
            "Each library receives the same 100,000-vertex edge list. Values are median milliseconds per call. Compare within a language first. Native Rust calls and Python object delivery have different costs.",
        ),
        ["Task", "TG Rust", "TG Python", "igraph", "rustworkx"],
        rows,
        (1, 2, 3, 4),
        t(
            f"对照 igraph，TG Python 的 BFS 距离逐点相同，SSSP 全列在容差内，PageRank 全列 L1 误差为 {check['pagerank_l1']:.3g}。空白项表示未测或无对应实现。小样本只用于描述本机表现。",
            f"Against igraph, all TG Python BFS distances match, all SSSP distances meet tolerance and PageRank L1 error is {check['pagerank_l1']:.3g}. Dashes denote missing runs or unsupported operations. Small samples describe this host only.",
        ),
    )

    loaders = [
        (name, a[key])
        for name, key in [
            ("TG CSV directed", "tidegraph_import_csv_directed"),
            ("TG CSV undirected", "tidegraph_import_csv_undirected"),
            ("TG edges", "tidegraph_import_edges_mem"),
            ("TG IPC", "tidegraph_import_ipc_mmap"),
            ("TG GraphAr full", "tidegraph_import_graphar"),
            ("TG GraphAr lazy", "tidegraph_scan_graphar_lazy"),
            ("petgraph edges", "petgraph_from_edges_mem"),
        ]
    ]
    loaders += [(key.replace("_", " "), item) for key, item in b.items()]
    yield Chapter(
        "ingestion",
        "performance",
        t("载入一百万条边的成本", "Importing a million edges"),
        t(
            f"输入有 {a['num_nodes']:,} 个顶点、{a['num_directed_edges']:,} 条有向边。无向 CSR 展开为 {a['num_undirected_csr_edges']:,} 项。CSV 和 GraphAr 分别占 {a['csv_size_mb']:.2f} 和 {a['graphar_size_mb']:.2f} MiB。",
            f"{a['num_nodes']:,} nodes and {a['num_directed_edges']:,} directed edges yield {a['num_undirected_csr_edges']:,} undirected CSR entries. CSV and GraphAr occupy {a['csv_size_mb']:.2f} and {a['graphar_size_mb']:.2f} MiB on disk.",
        ),
        ["Loader", "n", "Min ms", "P50 ms", "Max ms"],
        [[n, x["runs"], x["min_ms"], ms(x), x["max_ms"]] for n, x in loaders],
        (3,),
        t(
            f"CSR 数组和 petgraph 节点边切片分别为 {a['tidegraph_csr_ram_mb']:.2f} 和 {a['petgraph_adj_ram_mb']:.2f} MiB。按需挂载时运行时主存额度净增 {a['tidegraph_scan_reserved_bytes']:,} 字节。三者都不等于进程 RSS。挂载耗时不含后续解码。",
            f"CSR columns span {a['tidegraph_csr_ram_mb']:.2f} MiB and petgraph node and edge slices {a['petgraph_adj_ram_mb']:.2f} MiB. Lazy mount added {a['tidegraph_scan_reserved_bytes']:,} bytes to runtime reservations. These are distinct from RSS. Mounting excludes later decoding.",
        ),
    )

    sparse = r["w2_jaccard_powerlaw"]
    scipy = {x["num_nodes"]: x for x in competitors["w2_scipy_jaccard_powerlaw"]}
    rows = []
    for x in sparse:
        n = x["num_nodes"]
        y = scipy.get(n, {})
        rows.append(
            [
                str(n),
                ms(x["encode_idf"]),
                ms(x["build_jaccard_idf_cpu"]),
                ms(x["build_jaccard_unweighted_cpu"]),
                ms(y.get("scipy_gemm_only")),
                ms(y.get("scipy_full_jaccard_topk")),
                x["kept_edges_idf"],
            ]
        )
    yield Chapter(
        "jaccard",
        "performance",
        t("幂律特征上的 Jaccard 构图", "Jaccard on skewed features"),
        t(
            "每行最多保留 32 条边，阈值 0.35。分别计时 IDF 编码、加权构图及无权构图。SciPy 单列稀疏矩阵乘法和过滤后计数。40K 仅测 TG 的 IDF 构图和 MinHash。",
            "Top-32 at threshold 0.35. IDF encoding, weighted construction and plain construction are timed separately. SciPy reports sparse multiplication and a filtered count. At 40K only TG IDF construction and MinHash are timed.",
        ),
        ["Nodes", "Encode", "TG IDF", "TG plain", "SpGEMM", "SciPy count", "IDF edges"],
        rows,
        (2, 3, 5),
        t(
            f"20K 的 SciPy 乘积数组有 {scipy[20000]['raw_gemm_nnz']:,} 项，占 {scipy[20000]['raw_gemm_ram_mb']:.2f} MiB。TG 的 Top-K 堆按容量估算约 {sparse[2]['topk_workspace_mb']:.2f} MiB。SciPy 的 20K 单次测量止于计数。",
            f"At 20K the SciPy product has {scipy[20000]['raw_gemm_nnz']:,} entries ({scipy[20000]['raw_gemm_ram_mb']:.2f} MiB). TG heap capacity is estimated at {sparse[2]['topk_workspace_mb']:.2f} MiB. The single SciPy 20K run counts matches without emitting a graph.",
        ),
    )

    c = r["w3_cosine_knn_20k_d256"]
    sk = competitors["w3_cosine_knn_20k_d256"]
    rows = [
        ["TG load", ms(c["load_vectors"]), None],
        ["TG CPU", ms(c["tidegraph_cosine_knn_cpu"]), c["kept_edges"]],
        ["TG wgpu", ms(c["tidegraph_cosine_knn_gpu_wgpu"]), None],
        ["NumPy", ms(sk["numpy_openblas_full_gemm"]), sk["numpy_kept_edges"]],
        [
            "scikit-learn",
            ms(sk["sklearn_nearest_neighbors_njobs_all"]),
            sk["sklearn_kept_edges"],
        ],
    ]
    yield Chapter(
        "cosine",
        "performance",
        t("余弦近邻与稠密矩阵成本", "Cosine search and dense storage"),
        t(
            "20,000 个 256 维向量共用一份二进制输入。TG 单列加载与归一化时间。NumPy 调用包含归一化、稠密相乘和局部选择，scikit-learn 使用 brute 和所有可用作业线程。",
            "20,000 vectors of dimension 256 share a binary fixture. TG loading and normalization are separate. NumPy includes normalization, dense product and partial selection. scikit-learn uses brute force with all available jobs.",
        ),
        ["Path", "P50 ms", "Kept edges"],
        rows,
        (1,),
        t(
            f"NumPy 的方阵按形状计算占 {sk['numpy_dense_matrix_ram_mb']:.1f} MiB，另有选择索引等开销。TG 返回图，两个对照只统计过滤后条目。边数一致不足以证明邻居相同，精度部分另用独立数据核对。",
            f"NumPy's dense matrix alone accounts for {sk['numpy_dense_matrix_ram_mb']:.1f} MiB by shape, excluding selection indexes. TG returns a graph and the baselines count passing entries. Separate fixtures check the neighbors.",
        ),
    )

    rows = []
    for op in methods:
        pet = rust["petgraph_rust"].get(
            {"sssp": "sssp_dijkstra", "scc": "scc_tarjan"}.get(op, op)
        )
        rows.append([op, ms(cpu.get(op)), ms(pet), *times(op, py, libs)])
    yield Chapter(
        "analytics100",
        "performance",
        t("10 万节点的图分析横评", "Analytics at 100,000 vertices"),
        t(
            "每列均为实测毫秒。PageRank 和 PPR 按边权运行。TG 的迭代上限和容差与 igraph 的 PRPACK 求解过程不同。NetworkX 的 PageRank 按节点数缩放停止条件。",
            "All measured values are milliseconds. PageRank and PPR use edge weights. TG iteration limits and tolerance differ from igraph PRPACK. NetworkX scales its stopping criterion by vertex count.",
        ),
        ["Task", "TG Rust", "petgraph", "TG Py", "igraph", "rx", "SciPy", "NX"],
        rows,
        (3, 4, 5, 6, 7),
        t(
            "rx 为 rustworkx，NX 为 NetworkX。BFS 可能返回顺序、距离或前驱。三角形一行包含局部聚类系数与全局传递性，Leiden 与 LPA 也有不同的停止条件。不得把这些列汇总成一个倍数。",
            "rx denotes rustworkx and NX denotes NetworkX. BFS may return order, distances or predecessors. The triangle row includes local clustering and transitivity. Leiden and LPA differ in stopping rules. No aggregate multiplier is meaningful.",
        ),
    )

    rows = [
        [
            op,
            ms(r["w4_analytics_10k"].get(op)),
            *times(op, small, ("tg_python", "igraph", "rustworkx", "networkx")),
        ]
        for op in (
            "pagerank",
            "bfs",
            "sssp",
            "wcc",
            "scc",
            "k_core",
            "triangles",
            "leiden",
            "louvain",
        )
    ]
    bc = competitors["w4_betweenness_exact_2k"]
    rows.append(
        [
            "Brandes 2K",
            ms(r["w4_betweenness_exact_2k"]["exact_brandes"]),
            *[ms(bc[k]) for k in ("tg_python", "igraph", "rustworkx", "networkx")],
        ]
    )
    yield Chapter(
        "analytics10",
        "performance",
        t("万节点横评与精确介数", "10K comparisons and exact betweenness"),
        t(
            "前九行使用同一张万节点图。最后一行使用 2,000 节点有向图，全源计算无权介数。igraph 返回未归一化结果，其他列采用各自归一化约定。",
            "The first nine rows share a 10K graph. The last uses a 2K directed graph for unweighted all-source betweenness. igraph returns raw scores. Other columns use their normalization conventions.",
        ),
        ["Task", "TG Rust", "TG Py", "igraph", "rustworkx", "NetworkX"],
        rows,
        (2, 3, 4, 5),
        t(
            f"同一张 2K 图的 TG 64 源抽样中位耗时为 {ms(r['w4_betweenness_exact_2k']['sampled_k64']):.3f} ms。抽样精度和成本另表报告。Leiden 和 Louvain 分行列出，避免将两种算法并作一个对照。",
            f"TG sampled 64 sources in {ms(r['w4_betweenness_exact_2k']['sampled_k64']):.3f} ms on the same 2K graph. Sampling accuracy is reported separately. Leiden and Louvain have distinct rows.",
        ),
    )

    w = r["w5_ring_and_ooc"]
    matching = read("accuracy")["combinatorial"]["subgraph_2hop_ooc_vs_mem"]
    rows = [
        [
            "Open",
            ms(a["tidegraph_import_graphar"]),
            ms(a["tidegraph_scan_graphar_lazy"]),
        ],
        [
            "2-hop",
            ms(w["in_memory_2hop_subgraph"]),
            ms(w["disk_scanned_2hop_subgraph"]),
        ],
    ]
    rows += [
        [op, ms(cpu[op]), ms(rust["tidegraph_ooc_scan"][op])]
        for op in ("pagerank", "wcc")
    ]
    yield Chapter(
        "graphar",
        "performance",
        t("GraphAr 全量与按需访问", "Full and lazy GraphAr access"),
        t(
            f"两跳查询以 0 和 1024 为起点，按需结果返回 {w['subgraph_2hop_nodes']:,} 个节点和 {w['subgraph_2hop_edges']:,} 个 CSR 项。打开和算法分开计时，系统文件缓存保持热态。",
            f"Two hops from 0 and 1024 return {w['subgraph_2hop_nodes']:,} nodes and {w['subgraph_2hop_edges']:,} CSR entries on the lazy path. Opening and algorithms are timed separately with warm system caches.",
        ),
        ["Task", "Resident ms", "Lazy ms"],
        rows,
        (1, 2),
        t(
            f"独立校验图上两跳子图边集 F1 为 {matching['f1']:.5g}，共有边最大权重差为 {matching['weight_max_abs_linf']:.3g}。只有打开一行比较两种 GraphAr 导入。算子行比较常驻图与按需 GraphAr 图。迭代求解可能多次读取相同分片，反复全图计算时需要把这部分时间算进去。",
            f"Two-hop edge F1 was {matching['f1']:.5g} with a maximum shared edge weight difference of {matching['weight_max_abs_linf']:.3g} on the validation graph. Only the opening row compares two GraphAr imports. Operator rows use an already resident graph or a lazy GraphAr graph. Repeated scans can dominate iterative jobs.",
        ),
    )

    native = read("native")
    for num, part in enumerate((native[:10], native[10:]), 1):
        rows = []
        for x in part:
            bms = ms(x.get("comparison"))
            tg = ms(x["tidegraph"])
            rows.append(
                [
                    x["operator"].split(" (")[0],
                    x["graph"].split("(")[-1].split(",")[0],
                    tg,
                    x.get("baseline", "—").split("::")[0],
                    bms,
                    bms / tg if x["comparable"] else None,
                ]
            )
        yield Chapter(
            "native" + str(num),
            "native",
            t(f"Rust 同进程横评 {num}", "Same-process Rust benchmarks " + str(num)),
            t(
                "同一 release 可执行文件内复用同一份生成边表。TG 显式使用 CPU，对照 rustworkx-core 和 petgraph。图在计时外生成。每例预热一次、测量五次。比值为对照耗时除以 TG 耗时。",
                "One release executable constructs both libraries' graphs from the same fixture outside timing. TG explicitly uses CPU. Each case warms once and runs five times. Ratio is baseline time divided by TG time.",
            ),
            ["Operation", "N", "TG ms", "Library", "Other ms", "Ratio"],
            rows,
            (2, 4),
            t(
                "启发式着色与 Steiner 树可能得到不同的可行解。有向 DAG 的拓扑排序和环检测验证结构性质。比值描述同一任务的实现耗时。"
                if num == 1
                else "K 条无环路径与第 K 条可重复游走语义不同，保留两项时间并省略倍数。K-truss 与链接预测仅列 TG。最大流两侧求解算法与附加输出不同。",
                "Heuristic coloring and Steiner trees may return different feasible solutions. Ordering and cycle detection check structural properties. Implementations can return different layouts."
                if num == 1
                else "K loopless paths and the Kth walk differ in semantics, so no ratio is shown. K-truss and link prediction are TG only. Max flow differs in solver and auxiliary outputs.",
            ),
        )

    tasks = ("pagerank", "ppr", "eigenvector", "katz", "hits", "bfs", "sssp", "wcc")
    rows = [
        [
            op,
            ms(cpu[op]),
            ms(gpu[op]),
            ms(rust["tidegraph_gpu_ooc_scan"][op]),
            ms(cpu[op]) / ms(gpu[op]),
        ]
        for op in tasks
    ]
    yield Chapter(
        "gpu",
        "performance",
        t("物理 GPU 的常驻与核外执行", "Resident and paged GPU paths"),
        t(
            "同一张十万节点图，显式请求 wgpu。比值为 CPU 中位耗时除以 GPU 常驻中位耗时。比值小于 1 表示 CPU 在这一项用时更短。核外列以按需 GraphAr 作为输入。",
            "Explicit wgpu requests on the 100K graph. Ratio divides CPU median by resident GPU median. Values below one favor CPU. The paged GPU path reads lazy GraphAr.",
        ),
        ["Task", "CPU ms", "GPU ms", "Lazy GPU ms", "Ratio"],
        rows,
        (1, 2, 3),
        t(
            f"首次在此图上运行 GPU PageRank（含上传）耗时 {gpu['pagerank']['cold_upload_plus_exec_ms']:.3f} ms。常驻列使用预热后的缓存。",
            f"The first GPU PageRank on this graph, including upload, took {gpu['pagerank']['cold_upload_plus_exec_ms']:.3f} ms. The resident column uses warm buffers.",
        ),
    )
    rows = [
        [
            str(x["num_nodes"]),
            ms(x["build_minhash_cpu"]),
            ms(x["build_minhash_gpu_wgpu"]),
            ms(x["build_jaccard_idf_cpu"]),
        ]
        for x in sparse
    ]
    yield Chapter(
        "build_gpu",
        "performance",
        t("MinHash 的规模曲线", "Scaling MinHash construction"),
        t(
            "复用同一组幂律输入。分别测量 CPU 和 wgpu 上的 MinHash，并附 IDF 精确构图的 CPU 时间作为工作量参照。各列单位为毫秒。",
            "Reuse the skewed input sweep. Measure MinHash on CPU and wgpu. CPU exact IDF construction gives workload context. Values are in milliseconds.",
        ),
        ["Nodes", "MinHash CPU", "MinHash GPU", "Exact IDF CPU"],
        rows,
        (1, 2, 3),
        t(
            "MinHash 与精确构图保留的边可能不同。比较两个后端的同一实现后，再用阈值实验评估近似误差。",
            "MinHash and exact construction may keep different neighbors. Compare the two backends first, then use the threshold study to evaluate approximation error.",
        ),
    )

    mesh = r["w6_distributed_track"]
    tcp = mesh["tcp_worker_scaling"]
    rows = []
    for key, label, local in [
        ("jaccard_20k", "Jaccard 20K", sparse[2]["build_jaccard_idf_cpu"]),
        ("minhash_20k", "MinHash 20K", sparse[2]["build_minhash_cpu"]),
        ("cosine_knn_10k_d128", "Cosine 10K", mesh["cosine_knn_10k_d128_cpu_baseline"]),
        ("implicit_ppr_20k", "Implicit PPR", mesh["implicit_ppr_20k_cpu_baseline"]),
        ("pagerank_100k_inmem", "PR memory", cpu["pagerank"]),
        (
            "pagerank_100k_graphar_direct",
            "PR GraphAr",
            rust["tidegraph_ooc_scan"]["pagerank"],
        ),
        *[
            (op + "_100k_graphar", op + " GraphAr", rust["tidegraph_ooc_scan"].get(op))
            for op in ["hits", "bfs", "sssp", "wcc"]
        ],
        *[(op + "_100k", op, cpu[op]) for op in ["k_core", "lpa", "triangles"]],
    ]:
        rows.append([label, ms(local), *[ms(x[key]) for x in tcp]])
    yield Chapter(
        "flight",
        "performance",
        t("本机 Flight 的分区成本", "Loopback Flight worker costs"),
        t(
            "在一台机器上分别运行 2、3、4 个 Worker 服务实例。它们共享主机、进程和 CPU。单机列选取对应输入方式的本地计算时间。各列为毫秒。",
            "Two, three and four Worker services share one host, process and CPU. Local times use the corresponding input layout when available. All values are milliseconds.",
        ),
        ["Operation", "Local", "2 workers", "3 workers", "4 workers"],
        rows,
        (1, 2, 3, 4),
        t(
            "所有 Worker 共享主机内存与计算设备。表中耗时包含分区调度、序列化与同步。",
            "Workers share host memory and compute devices. Times include scheduling, serialization and synchronization.",
        ),
    )
    rows = [
        [
            str(x["num_workers"]),
            x["pagerank_100k_inmem_tx_kb"],
            x["pagerank_100k_graphar_direct_tx_kb"],
            x["jaccard_tx_bytes"] / 1024,
            x["cumulative_tx_bytes"] / 1048576,
            x["cumulative_rx_bytes"] / 1048576,
            x["cumulative_messages"],
        ]
        for x in tcp
    ]
    yield Chapter(
        "traffic",
        "performance",
        t("分片读取与实测传输量", "Shard reads and measured transfer"),
        t(
            "前三个传输量按调用平均，单位 KiB。PR RAM 和 PR GAR 对比发送内存数据与使用按需 GraphAr 输入。累计收发量覆盖该 Worker 配置的所有测试操作，单位 MiB。",
            "First three transfer columns are average KiB per call. PR RAM sends in-memory data. PR GAR uses a lazy GraphAr input. Total send and receive MiB cover all operations in the configuration.",
        ),
        ["Workers", "PR RAM", "PR GAR", "Jaccard", "Tx MiB", "Rx MiB", "Messages"],
        rows,
        (1, 2, 3),
        t(
            "本组未配置共享存储根目录。协调端按分区读取并发送分片。发送量来自运行时计数器，未测量网卡和存储端的总字节。",
            "No shared root was configured. The coordinator reads and sends shards. Counters describe application traffic, not NIC or storage I/O.",
        ),
    )
    rows = [
        [
            str(x["num_partitions"]),
            x["pagerank_iters"],
            x["elapsed_ms"],
            x["sparse_boundary_tx_bytes"] / 1048576,
            x["naive_full_broadcast_bytes"] / 1048576,
            x["messages_sent"],
            x["worker_shard_ram_mb"],
        ]
        for x in mesh["inproc_boundary_traffic"]
    ]
    yield Chapter(
        "inproc",
        "performance",
        t("进程内边界交换与广播模型", "Local exchanges and broadcast model"),
        t(
            "将同一张图分成 2、4、8 份。每档执行一次 PageRank。实测的逻辑消息载荷与假设每轮向其他分区广播全部本地分数的模型并列，单位 MiB。",
            "Run PageRank once each with two, four and eight partitions. Compare measured logical payload with a model broadcasting every local score to all other peers in every iteration. Size columns are MiB.",
        ),
        ["P", "Rounds", "ms", "Payload", "Model", "Messages", "CSR / P"],
        rows,
        (3, 4),
        t(
            "广播模型为 (P − 1) × 节点数 × 4 × 迭代次数。末列为整图 CSR 按分区均分的估算，未计负载倾斜、边界副本和工作区。",
            "Broadcast model = (P − 1) × nodes × 4 × iterations. CSR / P is an even-split estimate excluding skew, boundary replicas and working memory.",
        ),
    )

    mounts = read("mount")
    rows = []
    for n in (2, 3, 4):
        for direct in (False, True):
            batch = [v for v in mounts if v["workers"] == n and v["direct"] == direct]
            if sorted(v["run"] for v in batch) != [1, 2, 3, 4, 5] or not all(
                (v["worker_decoded_bytes"] > 0) == direct for v in batch
            ):
                raise ValueError("Incomplete mount comparison")

            def median(k):
                return statistics.median(v[k] for v in batch)

            name = "direct" if direct else "shipped"
            rows.append(
                [
                    f"{n} / {name}",
                    median("time_ms"),
                    median("tx_bytes") / 2**20,
                    median("rx_bytes") / 2**20,
                    median("worker_decoded_bytes") / 2**20,
                    max(v["max_abs_error"] for v in batch),
                ]
            )
    yield Chapter(
        "mount",
        "mount",
        t("GraphAr 分片发送与共享目录直读", "GraphAr shipment and shared reads"),
        t(
            "同机复用同一组 Worker，在相同的十万节点 GraphAr 图上交替运行 PageRank。每条路径预热一次，计时五次。按调用记录耗时、协调端收发量及 Worker 解码量的中位数，并列出相对常驻 CPU 全列误差的最大绝对值。",
            "Alternate PageRank shipment and shared reads on identical workers and a 100K GraphAr fixture. Warm once and time five calls per path. Values are median time, coordinator traffic and worker decoding per call, plus the maximum absolute difference against resident CPU.",
        ),
        ["Workers / input", "P50 ms", "Tx MiB", "Rx MiB", "Decode MiB", "Max abs"],
        rows,
        (1,),
        t(
            "shipped 表示协调端读取并发送分片。direct 通过显式共享根目录让 Worker 读取，要求每次都观察到解码字节。逻辑解码量与物理读取量不同。此处使用同机目录，跨机共享存储仍待验收。",
            "Shipped reads partitions on the coordinator. Direct grants a shared root and requires positive worker decoding on every call. Decoded bytes differ from storage reads. Cross-host shared storage is pending.",
        ),
    )
