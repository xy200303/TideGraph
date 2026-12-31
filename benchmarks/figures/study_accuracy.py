"""Backend, accuracy and statistical tables for the 0.6.0 long-form report."""

from .study_tables import Chapter, read


def accuracy(t):
    data = read("accuracy")
    spectral = data["spectral"]
    comb = data["combinatorial"]
    sim = data["similarity"]
    cross = spectral["cross_backend"]
    dist = spectral["distributed_spectral"]
    comp = spectral["vs_ground_truth"]

    def vec(key, r):
        return [
            key,
            r["max_abs_linf"],
            r["rmse"],
            r["l1_norm"],
            r["spearman_rho"],
            r["top_100_recall"],
        ]

    rows = [
        vec(k.replace("_vs_analytical_f64", " / f64").replace("_vs_", " / "), v)
        for k, v in comp.items()
    ]
    rows.append(vec("implicit PPR / f64", sim["implicit_ppr_vs_analytical_f64"]))
    for i, chunk in enumerate([rows[:10], rows[10:]]):
        yield Chapter(
            "spectral" + str(i + 1),
            "accuracy",
            t(
                ["谱算子与双精度参考值", "中心度与跨库误差"][i],
                [
                    "Spectral calculations vs float64",
                    "Centrality and cross-library errors",
                ][i],
            ),
            t(
                f"谱测试使用 {spectral['num_nodes']} 个节点。PageRank 与 PPR 通过双精度线性方程求解参考值。将特征向量和 HITS 统一归一化后再逐项比较。implicit PPR 使用独立二部图。",
                f"The spectral graph has {spectral['num_nodes']} vertices. Double-precision linear systems give reference PageRank and PPR. Eigenvectors and HITS are normalized before comparison. Implicit PPR uses a separate bipartite graph.",
            ),
            ["Comparison", "Max abs", "RMSE", "L1", "Spearman", "Recall@100"],
            chunk,
            (1, 2),
            t(
                "最大绝对误差定位单个节点上的最大偏差，L1 衡量整列误差。秩相关受并列值影响。参考库使用不同迭代规则时，数值误差与排名差异应分别解读。",
                "Max absolute error captures one vertex. L1 covers the full column. Tied scores affect rank correlation. Read numeric error and ranking differences separately when stopping criteria vary.",
            ),
        )
    rows = [
        [
            str(x["delta"]),
            x["reachability_mismatches"],
            x["max_abs_linf_vs_scipy_f64"],
            x["rmse_vs_scipy_f64"],
        ]
        for x in comb["sssp_delta_sweep"]
    ]
    yield Chapter(
        "paths",
        "accuracy",
        t("最短路与步长敏感性", "Shortest paths and delta sensitivity"),
        t(
            f"在 {comb['num_nodes']} 个节点的组合图上，以 SciPy 双精度 Dijkstra 为基准。逐档核对可达集合，在可达节点上比较距离。A* 代价符合参考值的查询为 {comb['astar_queries_exact']} / {comb['astar_queries_total']}，最大偏差 {comb['astar_max_cost_err']:.3g}。",
            f"Compare reachability and finite distances to SciPy float64 Dijkstra on {comb['num_nodes']} nodes. A* matched reference costs in {comb['astar_queries_exact']} of {comb['astar_queries_total']} queries. Maximum difference was {comb['astar_max_cost_err']:.3g}.",
        ),
        ["Delta", "Reach mismatches", "Max abs", "RMSE"],
        rows,
        (2, 3),
        t(
            f"CPU BFS 一致节点数为 {comb['bfs_exact_match_count']}，核外为 {comb['bfs_ooc_exact_match_count']}。核外 SSSP 最大绝对误差 {comb['sssp_ooc_max_abs_linf']:.3g}。拓扑排序违反边顺序的条目为 {comb['toposort_edge_violations']}。",
            f"BFS matches {comb['bfs_exact_match_count']} nodes on CPU and {comb['bfs_ooc_exact_match_count']} out of core. Paged SSSP max error was {comb['sssp_ooc_max_abs_linf']:.3g}. Topological order violated {comb['toposort_edge_violations']} edges.",
        ),
    )
    rows = [
        [label, comb[k + "_ref"], comb[k + ending]]
        for label, k, ending in [
            ("WCC", "wcc_num_components", "_tg"),
            ("SCC", "scc_num_components", "_tg"),
            ("MST edges", "mst_edge_count", "_tg"),
            ("MST weight", "mst_total_weight", "_tg"),
            ("Triangles", "triangles_total", "_cpu"),
        ]
    ]
    for label, k in [
        ("BFS", "bfs_exact_match_count"),
        ("K-core", "k_core_exact_match_count"),
        ("Triangle rows", "triangles_per_node_exact_matches"),
    ]:
        rows.append([label, comb["num_nodes"], comb[k]])
    yield Chapter(
        "discrete",
        "accuracy",
        t("连通性、生成森林与三角形", "Connectivity, forests and triangles"),
        t(
            f"分量编号可重排，用调整兰德指数比较划分。WCC 的 ARI 为 {comb['wcc_ari']:.6g}，SCC 为 {comb['scc_ari']:.6g}。最小生成森林的总权相对误差为 {comb['mst_weight_rel_err']:.3g}。",
            f"Component IDs may be permuted. Adjusted Rand indices were {comb['wcc_ari']:.6g} for WCC and {comb['scc_ari']:.6g} for SCC. Relative forest weight error was {comb['mst_weight_rel_err']:.3g}.",
        ),
        ["Check", "Reference", "TG"],
        rows,
        (1, 2),
        t(
            f"割点与桥的集合相同标记为 {comb['articulation_points_exact_equal']} 和 {comb['bridges_exact_equal']}。聚类系数均值与传递性的绝对误差分别为 {comb['average_clustering_abs_err']:.3g}、{comb['transitivity_abs_err']:.3g}。末三行比较应核验数与实际一致数。",
            f"Articulation and bridge set agreement flags are {comb['articulation_points_exact_equal']} and {comb['bridges_exact_equal']}. Mean clustering and transitivity absolute errors are {comb['average_clustering_abs_err']:.3g} and {comb['transitivity_abs_err']:.3g}. Last three rows show expected and matching entries.",
        ),
    )

    rows = []
    for prefix, block in [("J", sim["jaccard_parity"]), ("C", sim["cosine_parity"])]:
        for name, item in block.items():
            if isinstance(item, dict) and "f1" in item:
                rows.append(
                    [
                        prefix
                        + " "
                        + name.replace("_vs_", " / ")
                        .replace("cpu_", "")
                        .replace("_oracle", ""),
                        item["precision"],
                        item["recall"],
                        item["f1"],
                        item["weight_max_abs_linf"],
                    ]
                )
    yield Chapter(
        "similarity",
        "accuracy",
        t("精确构图的边集与权重", "Edge sets and weights"),
        t(
            "J 表示 Jaccard，C 表示余弦。分别比较 SIMD、Roaring、核外和分区路径，以及单块和非整除分块。先核对边集，再比较共有边权重。",
            "J denotes Jaccard and C cosine. Compare SIMD, Roaring, paged and partitioned execution, including single and uneven tiles. Compare edge sets first and weights on matched edges second.",
        ),
        ["Pair", "Precision", "Recall", "F1", "Max weight err"],
        rows,
        (1, 2, 3),
        t(
            "历史脚本的 ring3 字段表示本机三个 Flight Worker 的测量标签。通信路径使用对等交换。F1 衡量邻居是否一致，最后一列衡量边权差异。",
            "The raw field ring3 identifies a local three-worker Flight run. Communication uses peer exchange. F1 compares edge sets. The last column compares weights.",
        ),
    )
    rows = [
        [
            str(x["mu"]),
            x["tg_leiden_ari"],
            x["tg_leiden_cpm_ari"],
            x["tg_louvain_ari"],
            x["tg_lpa_ari"],
            x["igraph_leiden_ari"],
            x["nx_louvain_ari"],
        ]
        for x in data["sbm_community"]
    ]
    yield Chapter(
        "communities",
        "accuracy",
        t("已知社区的恢复效果", "Recovering planted communities"),
        t(
            "在同一批已知分组的合成网络上改变混合参数。表中为估计分组与真实分组的调整兰德指数。前四列为 TG。最后两列是 igraph Leiden 与 NetworkX Louvain。",
            "Vary the mixing parameter while retaining planted memberships. Cells are adjusted Rand indices against the planted partition. The first four solvers are TG, followed by igraph Leiden and NetworkX Louvain.",
        ),
        ["Mix", "Leiden", "CPM", "Louvain", "LPA", "igraph", "NX"],
        rows,
        (1, 2, 3, 4, 5, 6),
        t(
            "社区恢复与给定成员关系后估计 SBM 的概率是两种任务。原始记录同时包含互信息、模块度和部分单次运行时间。随机社区算法需要多种子实验才能评估稳定性。",
            "Inferring memberships differs from fitting SBM probabilities with known labels. Raw data include mutual information, modularity and selected single-run times. Estimating stability requires multiple seeds.",
        ),
    )
    rows = [
        [
            str(x["mu"]),
            x["tg_leiden_q"],
            x["tg_louvain_q"],
            x["igraph_leiden_q"],
            x["nx_louvain_q"],
            x["tg_leiden_ms"],
            x["igraph_leiden_ms"],
        ]
        for x in data["sbm_community"]
    ]
    yield Chapter(
        "modularity",
        "accuracy",
        t("社区模块度与混合参数", "Modularity across mixing parameters"),
        t(
            "前四列为模块度，最后两列为 Leiden 单次调用耗时。已知标签用于评价群落恢复，模块度只描述分组与图结构的关系。",
            "First four series report modularity. The last two record one Leiden call in milliseconds. Modularity describes structure while membership recovery uses planted labels.",
        ),
        ["Mix", "TG Leiden", "TG Louvain", "igraph", "NX", "TG ms", "igraph ms"],
        rows,
        (1, 2, 3, 4),
        t(
            "社区算法的初始化和停止条件不同。单次调用不足以给出稳定的速度排名。",
            "Initializations and stopping rules vary. Single calls cannot establish a stable timing rank.",
        ),
    )
    rows = [
        [
            str(x["k_samples"]),
            x["sample_ratio_pct"],
            x["elapsed_ms"],
            x["max_abs_linf"],
            x["spearman_rho"],
            x["top_50_recall"],
        ]
        for x in spectral["sampled_brandes_curve"]
    ]
    yield Chapter(
        "brandes",
        "accuracy",
        t("抽样 Brandes 的时间与排名", "Sampled Brandes time and ranking"),
        t(
            "在同一无向图上增加源节点数量。以全源结果为参考，分别记录单次耗时、最大绝对误差、秩相关和前 50 个节点的召回率。",
            "Increase the number of sources on one undirected graph. Each row compares a run with all-source results using elapsed time, maximum error, rank correlation and top-50 recall.",
        ),
        ["Sources", "Share %", "ms", "Max abs", "Spearman", "Recall@50"],
        rows,
        (4, 5),
        t(
            "样本由调用者指定。截断位置出现并列分值时，即使数值差异很小，前 50 名集合也可能变化。",
            "The caller selects the sample count. Ties around the cutoff can change top-50 membership even when scores are close.",
        ),
    )

    ops = ["pagerank", "ppr", "eigenvector", "katz", "hits_hubs", "hits_auth"]
    rows = [
        [
            x,
            *[
                cross[x + key]["max_abs_linf"]
                for key in (
                    "_gpu_vs_analytical_f64",
                    "_gpu_ooc_vs_analytical_f64",
                    "_cpu_vs_ooc",
                )
            ],
        ]
        for x in ops
    ]
    yield Chapter(
        "gpu_errors",
        "accuracy",
        t("物理 GPU 与核外数值误差", "GPU and out-of-core errors"),
        t(
            "前两列给出常驻 GPU、按需 GPU 对双精度参考解的最大误差，末列给出常驻 CPU 和核外 CPU 的最大差异。HITS 两种向量分开报告。",
            "The first two columns compare resident and paged GPU results with float64. The final column compares resident and paged CPU. HITS produces two separate vectors.",
        ),
        ["Operator", "GPU / f64", "GPU lazy / f64", "CPU / lazy"],
        rows,
        (1, 2, 3),
        t(
            f"常驻与核外 GPU 的 BFS 一致数为 {comb['bfs_gpu_exact_match_count']}、{comb['bfs_gpu_ooc_exact_match_count']}，WCC ARI 为 {comb['wcc_gpu_ari']:.5g}、{comb['wcc_gpu_ooc_ari']:.5g}，SSSP 最大误差为 {comb['sssp_gpu_max_abs_linf']:.3g}、{comb['sssp_gpu_ooc_max_abs_linf']:.3g}。",
            f"Resident and paged GPU BFS match counts are {comb['bfs_gpu_exact_match_count']} and {comb['bfs_gpu_ooc_exact_match_count']}. WCC ARI is {comb['wcc_gpu_ari']:.5g} and {comb['wcc_gpu_ooc_ari']:.5g}. SSSP max errors are {comb['sssp_gpu_max_abs_linf']:.3g} and {comb['sssp_gpu_ooc_max_abs_linf']:.3g}.",
        ),
    )
    rows = [
        [
            str(x["threshold_tau"]),
            x["exact_ms"],
            x["minhash_cpu_ms"],
            x["minhash_gpu_ms"],
            x["topk_recall_vs_exact"],
            x["topk_precision_vs_exact"],
            x["estimator_bias"],
            x["estimator_rmse"],
            x["cpu_vs_gpu_minhash_f1"],
        ]
        for x in sim["minhash_pareto"]
    ]
    yield Chapter(
        "minhash",
        "accuracy",
        t("MinHash 召回与计算代价", "MinHash recall and cost"),
        t(
            "逐档改变阈值，对照同一特征输入上的精确 Top-K。时间单位为毫秒，精确路径、CPU 近似、GPU 近似分别计时。",
            "Sweep thresholds against exact Top-K on the same feature inputs. Milliseconds are recorded separately for exact, CPU approximate and GPU approximate paths.",
        ),
        ["Tau", "Exact", "CPU", "GPU", "Recall", "Precision", "Bias", "RMSE", "GPU F1"],
        rows,
        (4, 5, 8),
        t(
            "偏差列为估计值减去精确值的均值。最后一列只衡量两个 MinHash 实现的一致程度。两个实现即使一致，也可能一起漏掉精确解的某些邻居。",
            "The last column compares two MinHash implementations. They can agree with each other yet both miss neighbors from the exact solution.",
        ),
    )

    rows = [
        [
            x,
            dist[x + "_dist_vs_analytical_f64"]["max_abs_linf"],
            dist[x + "_dist_vs_cpu"]["max_abs_linf"],
        ]
        for x in ops
    ]
    rows.append(
        [
            "implicit PPR",
            sim["implicit_ppr_dist_vs_analytical_f64"]["max_abs_linf"],
            sim["implicit_ppr_dist_vs_cpu"]["max_abs_linf"],
        ]
    )
    rows.extend(
        [
            [x, dist["degree_" + x + "_dist_vs_f64"]["max_abs_linf"], None]
            for x in ("weighted", "unweighted")
        ]
    )
    yield Chapter(
        "flight_errors",
        "accuracy",
        t("三 Worker 分布式数值核验", "Three-worker numerical checks"),
        t(
            "本机启动三个独立的 Flight 服务实例，在回环 TCP 上运行。两列分别是相对数学参考值和 CPU 实现的最大绝对误差。末两行测量度中心度。",
            "Three Flight server instances run on loopback TCP. Columns show maximum absolute errors against a mathematical reference and the local CPU implementation. The last two rows measure degree centrality.",
        ),
        ["Operator", "Flight / f64", "Flight / CPU"],
        rows,
        (1, 2),
        t(
            f"PageRank 按需 GraphAr 输入 与内存路径的差异为 {dist['pagerank_dist_graphar_vs_dist_mem']['max_abs_linf']:.4g}，断点恢复与不中断执行差异为 {dist['pagerank_dist_ckpt_resume_vs_uninterrupted']['max_abs_linf']:.4g}。",
            f"PageRank max difference was {dist['pagerank_dist_graphar_vs_dist_mem']['max_abs_linf']:.4g} for GraphAr vs memory and {dist['pagerank_dist_ckpt_resume_vs_uninterrupted']['max_abs_linf']:.4g} for resumed vs uninterrupted execution.",
        ),
    )
    rows = [
        [
            "BFS matched",
            comb["bfs_exact_match_count"],
            comb["bfs_dist_exact_match_count"],
            comb["bfs_dist_graphar_exact_match_count"],
        ],
        [
            "SSSP max err",
            comb["sssp_dijkstra_max_abs_linf"],
            comb["sssp_dist_max_abs_linf"],
            comb["sssp_dist_graphar_max_abs_linf"],
        ],
        [
            "WCC ARI",
            comb["wcc_ari"],
            comb["wcc_dist_ari"],
            comb["wcc_dist_graphar_ari"],
        ],
        [
            "K-core matched",
            comb["k_core_exact_match_count"],
            comb["k_core_dist_exact_match_count"],
            comb["k_core_dist_graphar_exact_match_count"],
        ],
        ["Triangles", comb["triangles_total_cpu"], comb["triangles_total_dist"], None],
        [
            "Triangle rows",
            comb["triangles_per_node_exact_matches"],
            comb["triangles_dist_per_node_exact_matches"],
            None,
        ],
        [
            "Transitivity err",
            comb["transitivity_abs_err"],
            comb["transitivity_dist_abs_err"],
            None,
        ],
    ]
    yield Chapter(
        "backend",
        "accuracy",
        t("跨后端离散结果核验", "Discrete backend parity"),
        t(
            "每行采用该算子对应的检验量。同一行内比较常驻 CPU、分区执行和分区使用 GraphAr 输入。图示只抽取相同单位的匹配数。",
            "Each row uses the relevant validation metric across local CPU, partitioned execution and GraphAr inputs. The chart selects matching counts in the same unit.",
        ),
        ["Check", "CPU", "Flight", "GraphAr"],
        rows,
        (1, 2, 3),
        t(
            f"LPA 的分布式标签一致标记为 {comb['lpa_dist_exact_labels']}，模块度差为 {comb['lpa_dist_modularity_abs_diff']:.3g}。分区 MinHash 与 CPU 边集 F1 为 {sim['minhash_dist_tcp3_vs_cpu']['f1']:.5g}。Jaccard 和余弦核验见构图精度表。",
            f"LPA label agreement is {comb['lpa_dist_exact_labels']}. The modularity difference is {comb['lpa_dist_modularity_abs_diff']:.3g}. Distributed MinHash vs CPU edge F1 is {sim['minhash_dist_tcp3_vs_cpu']['f1']:.5g}. See the similarity table for Jaccard and cosine.",
        ),
    )
