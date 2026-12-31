"""Statistical inference and adversarial fixtures in the full study."""

from .study_tables import Chapter, read


def statistics_pages(t):
    d = read("ergm")
    oracle = d["mple_oracle"]
    part = d["partition_1024_oracle"]
    rows = [
        [
            str(x["num_nodes"]),
            x["num_terms"],
            x["total_dyads"],
            x["observed_stat_linf"],
            x["theta_linf"],
            x["se_linf"],
            x["log_pl_abs_err"],
            x["median_ms"],
        ]
        for x in oracle
    ]
    yield Chapter(
        "ergm_oracle",
        "ergm",
        t("ERGM 与穷举参考值", "ERGM against enumerated references"),
        t(
            "对照独立邻接矩阵枚举计算的充分统计量和精确 MPLE。记录每个网络的节点数、项数、可能点对数以及统计量、参数、标准误和对数伪似然的误差。",
            "Compare sufficient statistics and exact MPLE with independent adjacency-matrix enumeration. Rows contain graph size, terms, possible dyads and errors for statistics, parameters, standard errors and log pseudo-likelihood.",
        ),
        ["N", "Terms", "Dyads", "Stat err", "Theta err", "SE err", "Log PL err", "ms"],
        rows,
        (3, 4, 5, 6),
        t(
            f"另外枚举五个节点上的 {part['enumerated_graphs']:,} 张简单无向图。TNT 采样 {part['tnt_sim_draws']:,} 次，最大标准化误差 {part['tnt_max_z_error']:.4g}。MCMLE 参数最大误差 {part['mcmle_theta_linf']:.4g}，桥采样对数似然绝对误差 {part['bridge_log_lik_abs_err']:.4g}。",
            f"Also enumerate {part['enumerated_graphs']:,} simple undirected graphs on five nodes. {part['tnt_sim_draws']:,} TNT draws gave maximum standardized error {part['tnt_max_z_error']:.4g}. MCMLE max parameter error was {part['mcmle_theta_linf']:.4g}. Bridge log-likelihood error was {part['bridge_log_lik_abs_err']:.4g}.",
        ),
    )
    rows = [
        [
            str(x["num_nodes"]),
            x["num_edges"],
            x["total_dyads"],
            x["sampled_dyads"],
            x["sampled_mple_ms"],
            x["exact_mple_ms"],
            x["theta_linf_vs_exact"],
        ]
        for x in d["scaling_4term_curved"]
    ]
    yield Chapter(
        "ergm_scale",
        "ergm",
        t("四项 ERGM 的规模曲线", "Scaling a four-term ERGM"),
        t(
            "比较全点对和抽样 MPLE。规模超过两千节点后只运行抽样拟合。可能点对数描述问题规模，真正参与求解的点对另列。",
            "Compare full and sampled MPLE. Beyond 2,000 nodes only sampled fits run. The number of possible pairs describes problem size. The sample column counts evaluated dyads.",
        ),
        ["N", "Edges", "Possible", "Sample", "Sample ms", "Full ms", "Theta err"],
        rows,
        (4, 5),
        t(
            "2,000 个节点及以下的行同时给出全量与抽样结果。规模更大的行列出抽样时间。稠密设计矩阵的大小按维度估算。",
            "Full and sampled fits are available through 2,000 vertices. Larger rows show sampled times. Dense design sizes are estimated from dimensions.",
        ),
    )
    rows = [
        [
            str(x["neg_sample_ratio"]),
            x["evaluated_dyads"],
            x["median_ms"],
            x["speedup_vs_exact"],
            x["theta_linf_vs_exact"],
        ]
        for x in d["case_control_ratio_convergence_n2000"]
    ]
    yield Chapter(
        "ergm_ratio",
        "ergm",
        t("控制负采样比例", "Varying the negative sample ratio"),
        t(
            "固定 2,000 个节点和模型项，改变每条已观测边对应的负例数量。比较实际求值点对、耗时、精确拟合耗时除以抽样耗时、参数最大绝对差。",
            "Hold 2,000 vertices and model terms fixed. Change the number of negatives per observed edge. Compare evaluated dyads, median time, full divided by sampled time and maximum absolute parameter difference.",
        ),
        ["Ratio", "Dyads", "P50 ms", "Full / sample", "Theta error"],
        rows,
        (2,),
        t(
            f"五节点配分函数另测 MCMLE 耗时 {part['mcmle_median_ms']:.4g} ms，每条仿真链 {part['sim_per_chain_ms']:.4g} ms，每秒 {part['sim_proposals_per_sec']:.4g} 次提案。",
            f"The five-node partition experiment measured {part['mcmle_median_ms']:.4g} ms per MCMLE fit and {part['sim_per_chain_ms']:.4g} ms per simulation chain at {part['sim_proposals_per_sec']:.4g} proposals per second.",
        ),
    )
    rows = [
        [
            x["tier"],
            x["analytics_count"],
            x["kernel_count"],
            x["kernel_count"] + x["analytics_count"],
        ]
        for x in d["precision_census"]
    ]
    yield Chapter(
        "precision",
        "ergm",
        t("算子精度契约清单", "Precision contracts"),
        t(
            "遍历当前构建的分析与构图枚举，按实现声明的精度分类。原始清单同时保留每档具体算子名称。",
            "Enumerate analytics and construction operations in the measured build and group their declared precision. The raw inventory includes individual operator names.",
        ),
        ["Tier", "Analytics", "Build", "Total"],
        rows,
        (1, 2),
        t(
            "清单按 41 个分析算子和 4 个构图算子分别汇总，抽样任务另列样本量。",
            "Counts cover 41 analytics operators and four builders. Sampling experiments also report sample sizes.",
        ),
    )


def stress(t):
    d = read("robustness")

    def status(ok):
        return "Pass" if ok else "Fail"

    categories = {
        "畸形文本输入": "Text",
        "拓扑脏边污染": "Edges",
        "IEEE-754 数值投毒": "IEEE 754",
        "特征矩阵退化": "Features",
        "位图与掩码越界": "Masks",
        "增量变更冲突": "Updates",
    }
    rows = [
        [
            x["id"],
            t(x["category"], categories[x["category"]]),
            status(x["passed"]),
            int(x["panicked"]),
            int(x["nan_or_inf_leaked"]),
            x["elapsed_ms"],
        ]
        for x in d["dirty_data_matrix"]
    ]
    yield Chapter(
        "dirty",
        "robustness",
        t("异常数据与数值输入", "Malformed data and numerical inputs"),
        t(
            "包括 CSV 解析、非有限值、负权、空特征、重复边、位图和索引边界。每个用例按其预期行为判定，具体异常类型和观察记录在数据文件中。",
            "Fixtures cover CSV parsing, non-finite values, negative weights, empty features, duplicate edges, bitmaps and index boundaries. Each has a specified outcome. Raw records include observed details.",
        ),
        ["ID", "Group", "Result", "Panics", "Leaks", "ms"],
        rows,
        (5,),
        t(
            f"整个鲁棒性套件通过 {d['total_cases_passed']} / {d['total_cases_executed']} 项。捕获 panic {d['total_panics']} 次，检测到非有限结果泄漏 {d['total_nan_leaks']} 次。统计范围仅限这些固定测试。",
            f"Across the robustness suite, {d['total_cases_passed']} of {d['total_cases_executed']} checks passed. It recorded {d['total_panics']} panics and {d['total_nan_leaks']} non-finite result leaks. Counts apply to these fixtures.",
        ),
    )
    rows = [
        [
            x["name"].split(" (")[0],
            x["num_nodes"],
            x["num_edges"],
            x["operators_tested"],
            x["operators_passed"],
            x["panics"],
            x["nan_leaks"],
            x["elapsed_ms"],
        ]
        for x in d["boundary_degeneracies"]
    ]
    yield Chapter(
        "degenerate",
        "robustness",
        t("退化图与深链", "Degenerate inputs and deep chains"),
        t(
            "从空图、单点与自环到大规模孤立点、完全图和深链，逐图检查各算子簇。深链在 1 MiB 线程栈上运行。总时间包含多项校验。",
            "Exercise operator groups on empty, singleton, self-loop, disconnected, complete and deep graphs. The deep-chain fixture runs with a 1 MiB thread stack. Elapsed time includes multiple checks.",
        ),
        ["Graph", "N", "Entries", "Tests", "Passed", "Panics", "Leaks", "ms"],
        rows,
        (3, 4),
        t(
            "用时覆盖该图的全部检查，单项遍历与连通性耗时见 S43。",
            "Times cover all checks on each input. See S43 for individual traversal and connectivity times.",
        ),
    )
    cases = d["pathological_topologies"]
    rows = [
        [
            x["name"],
            x["num_nodes"],
            x["num_edges"],
            x["max_degree"],
            x["pagerank_cpu_ms"],
            x["pagerank_ooc_ms"],
            x["pagerank_gpu_ms"],
            x["pagerank_dist_ms"],
        ]
        for x in cases
    ]
    grid = d["astar_grid_speedup"]
    yield Chapter(
        "topologies",
        "robustness",
        t("八类拓扑的 PageRank", "PageRank across eight topologies"),
        t(
            "固定算子，改变图的结构。核外、GPU 和本机 Flight 都以同一图的 CPU 结果为基准。表中四个执行时间均以毫秒计。",
            "Hold the operation fixed and vary topology. Compare paged, GPU and local Flight paths to CPU on each input. Times are in milliseconds.",
        ),
        ["Graph", "N", "Entries", "Max deg", "CPU", "Lazy", "GPU", "Flight"],
        rows,
        (4, 5, 6, 7),
        t(
            f"有 {sum(x['invariant_verified'] for x in cases)} 张图满足各自的不变量。相对 CPU 的最大绝对差分别为核外 {max(x['pr_cpu_vs_ooc_linf'] for x in cases):.3g}，GPU {max(x['pr_cpu_vs_gpu_linf'] for x in cases):.3g}，Flight {max(x['pr_cpu_vs_dist_linf'] for x in cases):.3g}。",
            f"{sum(x['invariant_verified'] for x in cases)} topologies met their invariants. Maximum differences from CPU were {max(x['pr_cpu_vs_ooc_linf'] for x in cases):.3g} paged, {max(x['pr_cpu_vs_gpu_linf'] for x in cases):.3g} GPU and {max(x['pr_cpu_vs_dist_linf'] for x in cases):.3g} Flight.",
        ),
    )
    rows = [
        [
            x["name"],
            *[
                x[k + "_cpu_ms"]
                for k in ("bfs", "sssp", "wcc", "scc", "leiden", "triangles", "kcore")
            ],
        ]
        for x in cases
    ]
    yield Chapter(
        "topology_cpu",
        "robustness",
        t("拓扑对 CPU 算子的影响", "Topology effects on CPU kernels"),
        t(
            "同一组拓扑上的遍历、路径、连通、社区和局部结构测试。各列为毫秒，未执行的项目留空。",
            "Traversal, paths, connectivity, communities and local structure on the same fixtures. Times are in milliseconds. Untested combinations are left blank.",
        ),
        ["Graph", "BFS", "SSSP", "WCC", "SCC", "Leiden", "Tri", "K-core"],
        rows,
        (1, 2, 3, 4),
        t(
            f"网格另测 SSSP {grid['sssp_ms']:.4g} ms、零启发 A* {grid['astar_zero_heuristic_ms']:.4g} ms、曼哈顿启发 A* {grid['astar_manhattan_ms']:.4g} ms，代价相同标记为 {grid['exact_cost_match']}。",
            f"On the grid SSSP took {grid['sssp_ms']:.4g} ms, zero-heuristic A* {grid['astar_zero_heuristic_ms']:.4g} ms and Manhattan A* {grid['astar_manhattan_ms']:.4g} ms. Cost agreement flag was {grid['exact_cost_match']}.",
        ),
    )
    x = d["context_subgraph_eval"]
    rows = [
        [
            str(v["degree_penalty"]),
            v["bridge_recall_pct"],
            v["hub_contamination_pct"],
            v["elapsed_ms"],
        ]
        for v in x["sweep_penalties"]
    ]
    yield Chapter(
        "context",
        "robustness",
        t("上下文子图的度惩罚", "Degree penalties for context extraction"),
        t(
            f"在 {x['total_nodes']:,} 节点图上布置 {x['planted_bridge_nodes']} 个桥接节点。朴素两跳 BFS 触达 {x['naive_2hop_bfs_nodes']:,} 个节点，枢纽噪声占 {x['naive_2hop_hub_contamination_pct']:.3g}%，用时 {x['naive_2hop_ms']:.4g} ms。",
            f"Plant {x['planted_bridge_nodes']} bridges in a {x['total_nodes']:,}-vertex graph. Two-hop BFS reached {x['naive_2hop_bfs_nodes']:,} vertices with {x['naive_2hop_hub_contamination_pct']:.3g}% hub contamination in {x['naive_2hop_ms']:.4g} ms.",
        ),
        ["Penalty", "Recall %", "Hub %", "ms"],
        rows,
        (1, 2),
        t(
            "召回率由已知桥接节点定义。该试验只测子图选择，不包含生成模型、文本检索或最终答题质量。",
            "Recall refers to planted bridges. This measures subgraph selection, excluding language models, text retrieval and downstream answer quality.",
        ),
    )
    y = d["causal_subgraph_eval"]
    z = d["mvcc_stress_eval"]
    rows = [
        [
            "Non-decreasing",
            y["non_decreasing_nodes"],
            y["non_decreasing_backward_leaks"],
            y["non_decreasing_equal_ts_admitted"],
            y["non_decreasing_ms"],
        ],
        [
            "Strictly increasing",
            y["strictly_increasing_nodes"],
            y["strictly_increasing_backward_leaks"],
            y["strictly_increasing_equal_ts_leaks"],
            y["strictly_increasing_ms"],
        ],
    ]
    yield Chapter(
        "temporal",
        "robustness",
        t("时序因果子图", "Temporal reachability"),
        t(
            f"输入包含 {y['injected_backward_traps']} 条逆序陷阱、{y['injected_equal_ts_bursts']} 组同时事件和 {y['injected_stale_lag_traps']} 个超时陷阱。分别测试时间非递减与严格递增。",
            f"Inject {y['injected_backward_traps']} reversed-time traps, {y['injected_equal_ts_bursts']} equal-time bursts and {y['injected_stale_lag_traps']} excessive-lag traps. Test both non-decreasing and strictly increasing paths.",
        ),
        ["Rule", "Nodes", "Reversed", "Equal time", "ms"],
        rows,
        (1, 2, 3),
        t(
            f"同一时间戳在非递减模式合法，严格递增模式下应被排除。非递减路径的超时泄漏为 {y['non_decreasing_stale_leaks']}。",
            f"Equal timestamps are legal only for non-decreasing paths. Excess-lag leaks under the non-decreasing rule totaled {y['non_decreasing_stale_leaks']}.",
        ),
    )
    rows = [[k, z["read_" + k + "_us"]] for k in ("p50", "p95", "p99")]
    yield Chapter(
        "mvcc",
        "robustness",
        t("并发快照读与压实", "Concurrent snapshots and compaction"),
        t(
            f"{z['reader_threads']} 个读线程完成 {z['total_concurrent_reads']:,} 次读取，写入 {z['delta_batches']} 批共 {z['total_delta_mutations']:,} 次增量修改。读延迟单位为微秒，过旧水位违规 {z['stale_watermark_violations']} 次。",
            f"{z['reader_threads']} readers performed {z['total_concurrent_reads']:,} reads during {z['delta_batches']} batches of {z['total_delta_mutations']:,} delta mutations. Read latency is in microseconds. Stale watermark violations totaled {z['stale_watermark_violations']}.",
        ),
        ["Percentile", "Read us"],
        rows,
        (1,),
        t(
            f"每批平均写入 {z['write_batch_avg_us']:.4g} 微秒。压实耗时 {z['compaction_ms']:.4g} ms，节点数由 {z['nodes_before_compact']:,} 变为 {z['nodes_after_compact']:,}，重排空洞标记为 {z['reindexed_holes']}。",
            f"Writes averaged {z['write_batch_avg_us']:.4g} microseconds per batch. Compaction took {z['compaction_ms']:.4g} ms. Node count changed from {z['nodes_before_compact']:,} to {z['nodes_after_compact']:,}. Reindex flag was {z['reindexed_holes']}.",
        ),
    )
    rows = [
        [
            str(v["selectivity_pct"]),
            v["allowed_nodes"],
            v["roaring_bytes"],
            v["zero_copy_pr_ms"],
            v["materialized_induced_plus_pr_ms"],
            v["linf_vs_induced_exact"],
        ]
        for v in d["roaring_selectivity_curve"]
    ]
    yield Chapter(
        "roaring",
        "robustness",
        t("位图过滤和物化子图", "Masks and materialized subgraphs"),
        t(
            "在多个选择率下比较直接读取 Roaring 掩码与先抽取诱导子图再计算 PageRank 的时间。物化列包括子图构建。",
            "Vary selectivity and compare direct Roaring mask traversal with constructing an induced graph and running PageRank. The materialized column includes construction.",
        ),
        ["Share %", "Allowed", "Bytes", "Mask ms", "Build + PR ms", "Max abs"],
        rows,
        (3, 4),
        t(
            "表中构图成本计入第一次调用。反复查询同一个子图时，后续调用可复用已建拓扑。",
            "The first call pays the construction cost. Later queries on the same subgraph can reuse its topology.",
        ),
    )
