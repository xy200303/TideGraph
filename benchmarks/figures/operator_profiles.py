"""Per-operator results. Timings and validation sets retain their own graph sizes."""

from .study_tables import Chapter, read, ms


def profiles(t):
    study = read("performance")
    cpu100 = study["rust"]["w4_analytics_100k"]
    py = study["python_competitors"]["w4_analytics_100k"]
    flights = study["rust"]["w6_distributed_track"]["tcp_worker_scaling"]
    acc = read("accuracy")
    spec = acc["spectral"]
    comb = acc["combinatorial"]
    cross = spec["cross_backend"]
    dist = spec["distributed_spectral"]
    ref = spec["vs_ground_truth"]
    groups = {
        "bfs": ("BFS", "bfs_100k_graphar"),
        "sssp": ("SSSP", "sssp_100k_graphar"),
        "wcc": ("WCC", "wcc_100k_graphar"),
        "scc": ("SCC", None),
        "k_core": ("K-core", "k_core_100k"),
        "triangles": ("Triangles", "triangles_100k"),
        "mst": ("MST", None),
        "pagerank": ("PageRank", "pagerank_100k_inmem"),
        "ppr": ("PPR", None),
        "eigenvector": ("Eigenvector", None),
        "katz": ("Katz", None),
        "hits": ("HITS", "hits_100k_graphar"),
        "lpa": ("LPA", "lpa_100k"),
        "leiden": ("Leiden", None),
        "louvain": ("Louvain", None),
    }
    for op, (title, mesh) in groups.items():
        rows = []

        def add(name, measurement):
            if measurement is None:
                return
            m = measurement.get("hot_cached", measurement)
            rows.append([name, m["runs"], m["min_ms"], ms(m), m["max_ms"]])

        for key, label in [
            ("tidegraph_cpu", "TG CPU"),
            ("tidegraph_ooc_scan", "TG CPU / GraphAr"),
            ("tidegraph_gpu_wgpu", "TG wgpu"),
            ("tidegraph_gpu_ooc_scan", "TG wgpu / GraphAr"),
        ]:
            add(label, cpu100[key].get(op))
        pg_key = {"scc": "scc_tarjan", "sssp": "sssp_dijkstra"}.get(op, op)
        add("petgraph", cpu100["petgraph_rust"].get(pg_key))
        for key, label in [
            ("tg_python", "TG Python"),
            ("igraph", "igraph"),
            ("rustworkx", "rustworkx"),
            ("scipy_csgraph", "SciPy"),
            ("networkx", "NetworkX"),
        ]:
            add(label, py[key].get(op))
        if len(rows) < 5:
            small = study["python_competitors"]["w4_analytics_10k"]
            for key, label in [
                ("tg_python", "TG Python"),
                ("igraph", "igraph"),
                ("rustworkx", "rustworkx"),
                ("networkx", "NetworkX"),
            ]:
                add(label + " 10K", small[key].get(op))
        if mesh:
            for x in flights:
                workers = x["num_workers"]
                add(
                    f"Flight {workers}"
                    + (" / GAR" if mesh.endswith("graphar") else ""),
                    x[mesh],
                )
                if op == "pagerank":
                    add(f"Flight {workers} / GAR", x["pagerank_100k_graphar_direct"])
        if op in ("pagerank", "ppr", "eigenvector", "katz", "hits"):
            note = []
            for metric in ["hits_hubs", "hits_auth"] if op == "hits" else [op]:
                suffix = "_vs_analytical_f64"
                vals = [
                    ref[metric + suffix],
                    cross[metric + "_gpu" + suffix],
                    cross[metric + "_gpu_ooc" + suffix],
                    dist[metric + "_dist" + suffix],
                ]
                errors = " / ".join(f"{v['max_abs_linf']:.3g}" for v in vals)
                note.append(f"{metric.replace('_', ' ')}   {errors}")
            note = (
                t(
                    "在 2,000 节点校验图上，按 CPU、GPU、按需 GPU 和三 Worker Flight 的顺序，列出相对双精度解的最大绝对误差。",
                    "Maximum absolute errors against float64 on the 2,000-node validation graph are ordered by CPU, GPU, paged GPU and three-worker Flight. ",
                )
                + " · ".join(note)
                + "."
            )
        elif op in ("bfs", "sssp", "wcc"):
            vals = []
            for k in ("", "_gpu", "_gpu_ooc", "_dist", "_dist_graphar"):
                if op == "bfs":
                    vals.append(str(comb["bfs" + k + "_exact_match_count"]))
                elif op == "sssp":
                    vals.append(
                        f"{comb['sssp' + (k or '_dijkstra') + '_max_abs_linf']:.3g}"
                    )
                else:
                    vals.append(f"{comb['wcc' + k + '_ari']:.6g}")
            metric = {
                "bfs": t("距离一致的节点数", "number of matching distances"),
                "sssp": t("最大绝对误差", "maximum absolute error"),
                "wcc": t("调整兰德指数", "adjusted Rand index"),
            }[op]
            note = (
                t(
                    f"另在 {comb['num_nodes']:,} 个节点上核对{metric}。CPU、GPU、按需 GPU、三 Worker Flight 和使用 GraphAr 输入的三 Worker Flight 依次为 ",
                    f"On {comb['num_nodes']:,} validation nodes the {metric} for CPU, GPU, paged GPU, three-worker Flight and three-worker Flight with GraphAr input respectively was ",
                )
                + " / ".join(vals)
                + "."
            )
        elif op in ("lpa", "leiden", "louvain"):
            aris = [v["tg_" + op + "_ari"] for v in acc["sbm_community"]]
            note = t(
                f"在已知分组的社区实验中，调整兰德指数为 {min(aris):.4g} 至 {max(aris):.4g}。社区恢复随混合参数变化。不同算法的优化目标和停止条件有差异。",
                f"Adjusted Rand indices on planted communities range from {min(aris):.4g} to {max(aris):.4g} across mixing parameters. Solvers vary in objectives and stopping rules.",
            )
            if op == "lpa":
                err = comb["lpa_dist_modularity_abs_diff"]
                note += t(
                    f"三 Worker 与 CPU 模块度差为 {err:.3g}。",
                    f" The modularity difference for three workers vs CPU is {err:.3g}.",
                )
        else:
            note = {
                "scc": t(
                    f"校验图上，TG 找到 {comb['scc_num_components_tg']} 个强连通分量，参考值为 {comb['scc_num_components_ref']}，调整兰德指数为 {comb['scc_ari']:.6g}。",
                    f"TG found {comb['scc_num_components_tg']} components against {comb['scc_num_components_ref']} in the validation graph. Adjusted Rand index was {comb['scc_ari']:.6g}.",
                ),
                "mst": t(
                    f"校验图上的最小生成森林包含 {comb['mst_edge_count_tg']} 条边，相对参考总权的误差为 {comb['mst_weight_rel_err']:.3g}。",
                    f"The validation forest has {comb['mst_edge_count_tg']} edges. Relative weight error is {comb['mst_weight_rel_err']:.3g}.",
                ),
                "k_core": t(
                    f"CPU 与三 Worker 的核数分别在 {comb['k_core_exact_match_count']} 和 {comb['k_core_dist_exact_match_count']} 个节点上符合参考值，校验图共 {comb['num_nodes']} 个节点。",
                    f"CPU and three workers match reference core numbers for {comb['k_core_exact_match_count']} and {comb['k_core_dist_exact_match_count']} of {comb['num_nodes']} nodes.",
                ),
                "triangles": t(
                    f"校验图中，参考、CPU 与三 Worker 分别计得 {comb['triangles_total_ref']}、{comb['triangles_total_cpu']}、{comb['triangles_total_dist']} 个三角形。igraph 和 rustworkx 的传递性与局部聚类接口返回内容有别。",
                    f"Triangle counts on validation data are {comb['triangles_total_ref']} reference, {comb['triangles_total_cpu']} CPU and {comb['triangles_total_dist']} on three workers. Local clustering and transitivity APIs differ in outputs.",
                ),
            }[op]
        if op == "eigenvector":
            note += t(
                "igraph 在十万节点图上提示部分特征向量值接近零。这张有向图含多个强连通分量。",
                " igraph warned that some entries were near zero on the 100K graph. It is not strongly connected, limiting interpretation of the ranking.",
            )
        graph = (
            t("无向", "undirected")
            if op in ("mst", "lpa", "leiden", "louvain", "triangles", "k_core")
            else t("有向", "directed")
        )
        yield Chapter(
            "op_" + op,
            "performance",
            title,
            t(
                f"未标规模的行使用 10 万节点{graph}图，10K 表示 1 万节点。n 为计时次数，时间单位为毫秒。实测范围从最小值到最大值。",
                f"The {graph} graph has 100,000 nodes unless marked 10K. Sample count n excludes warmup. The range covers the observed minimum and maximum in milliseconds.",
            ),
            ["Implementation", "n", "Min ms", "P50 ms", "Max ms"],
            rows,
            (3,),
            note,
        )
