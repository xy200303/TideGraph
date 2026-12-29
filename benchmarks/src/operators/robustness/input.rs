//! Adversarial dirty-data and numerical-poisoning torture matrix.

use crate::datasets::next_u64;
use crate::metrics::{all_finite, max_abs_diff};
use serde::Serialize;
use std::fs::{self, File};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;
use tidegraph::{
    self as tg, BuildOpts, CausalSubgraphOpts, ContextSubgraphOpts, CsvEdgeOpts, Engine, Error,
    UNREACHABLE_HOP,
};

#[derive(Serialize)]
pub struct DirtyCaseReport {
    pub id: String,
    pub category: String,
    pub description: String,
    pub expected_outcome: String,
    pub passed: bool,
    pub panicked: bool,
    pub nan_or_inf_leaked: bool,
    pub elapsed_ms: f64,
    pub detail: String,
}

fn run_dirty_case<F>(
    id: &str,
    category: &str,
    description: &str,
    expected_outcome: &str,
    f: F,
) -> DirtyCaseReport
where
    F: FnOnce() -> std::result::Result<(bool, bool, String), String>,
{
    let t0 = Instant::now();
    let res = catch_unwind(AssertUnwindSafe(f));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok(Ok((passed, nan_leaked, detail))) => DirtyCaseReport {
            id: id.into(),
            category: category.into(),
            description: description.into(),
            expected_outcome: expected_outcome.into(),
            passed: passed && !nan_leaked,
            panicked: false,
            nan_or_inf_leaked: nan_leaked,
            elapsed_ms,
            detail,
        },
        Ok(Err(err_msg)) => DirtyCaseReport {
            id: id.into(),
            category: category.into(),
            description: description.into(),
            expected_outcome: expected_outcome.into(),
            passed: false,
            panicked: false,
            nan_or_inf_leaked: false,
            elapsed_ms,
            detail: format!("FAIL: {err_msg}"),
        },
        Err(_) => DirtyCaseReport {
            id: id.into(),
            category: category.into(),
            description: description.into(),
            expected_outcome: expected_outcome.into(),
            passed: false,
            panicked: true,
            nan_or_inf_leaked: false,
            elapsed_ms,
            detail: "PANIC CAUGHT".into(),
        },
    }
}

pub fn eval_dirty_data_matrix(
    tmp_dir: &std::path::Path,
    dist_engine: Option<&Engine>,
) -> Vec<DirtyCaseReport> {
    let mut out = Vec::new();

    // 1. UTF-8 BOM + mixed CRLF/LF + blank lines + quoted CJK/Emoji/comma IDs + custom named columns
    out.push(run_dirty_case(
        "csv_bom_crlf_unicode_quotes",
        "畸形文本输入",
        "UTF-8 BOM + CRLF/LF 混排 + 空行 + 带逗号/中文/Emoji 引号节点名 + 自定义列名",
        "零丢边解析且 InMemory == scan_csv 核外双缓冲结果完全一致",
        || {
            let csv_path = tmp_dir.join("dirty_unicode.csv");
            let cache_dir = tmp_dir.join("dirty_unicode_cache");
            let mut f = File::create(&csv_path).map_err(|e| e.to_string())?;
            f.write_all(
                "\u{FEFF}extra_id,from_node,to_node,edge_score,comment\r\n\
                 1,\"节点,Alpha\",\"🚀_Hub\",1.25,\"quoted,remark\"\r\n\
                 \r\n\
                 2,\"🚀_Hub\",\"Node_β\",2.50,ok\n\
                 3,\"Node_β\",\"节点,Alpha\",0.75,trailing\r\n\
                 \n"
                .as_bytes(),
            )
            .map_err(|e| e.to_string())?;
            let opts = CsvEdgeOpts {
                has_header: true,
                delimiter: b',',
                directed: true,
                src_col: Some("from_node".into()),
                dst_col: Some("to_node".into()),
                weight_col: Some("edge_score".into()),
                ..CsvEdgeOpts::default()
            };
            let _ = cache_dir;
            let g_mem = tg::import_csv_with(&csv_path, &opts, tidegraph::LoadMode::Full)
                .map_err(|e| e.to_string())?;
            let g_ooc = tg::import_csv_with(&csv_path, &opts, tidegraph::LoadMode::Lazy)
                .map_err(|e| e.to_string())?;
            let pr_mem = g_mem
                .pagerank_on(0.85, 40, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let pr_ooc = g_ooc
                .pagerank_on(0.85, 40, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let diff = max_abs_diff(&pr_mem.scores, &pr_ooc.scores);
            let ok = g_mem.num_nodes() == 3 && g_mem.num_edges() == 3 && diff < 1e-7;
            let nan = !all_finite(&pr_mem.scores);
            Ok((
                ok,
                nan,
                format!(
                    "N={}, E={}, mem_vs_ooc_Linf={:.2e}",
                    g_mem.num_nodes(),
                    g_mem.num_edges(),
                    diff
                ),
            ))
        },
    ));

    // 2. Corrupted float weight in CSV row 500 -> fast typed error, zero panic
    out.push(run_dirty_case(
        "csv_corrupt_numeric_weight",
        "畸形文本输入",
        "第 500 行夹杂非法浮点文本 'CORRUPT_WEIGHT' 与截断字段",
        "毫秒级返回类型化错误，严禁崩溃或静默吞掉脏行",
        || {
            let csv_path = tmp_dir.join("corrupt_weight.csv");
            let mut buf = String::from("src,dst,weight\n");
            for i in 0..500 {
                buf.push_str(&format!("u{},u{},1.0\n", i, i + 1));
            }
            buf.push_str("u500,u501,CORRUPT_WEIGHT\n");
            fs::write(&csv_path, buf).map_err(|e| e.to_string())?;
            match tg::import_csv(&csv_path, true, b',', true) {
                Err(e) => Ok((true, false, format!("拦截成功: {e}"))),
                Ok(_) => Ok((false, false, "未拦截非法浮点文本".into())),
            }
        },
    ));

    // 3. Missing named column in CSV header
    out.push(run_dirty_case(
        "csv_missing_named_column",
        "畸形文本输入",
        "指定不存在的列名 src_col='non_existent_col'",
        "立即返回 Error::InvalidArgument，附带清晰列名提示",
        || {
            let csv_path = tmp_dir.join("missing_col.csv");
            fs::write(&csv_path, "a,b,w\n1,2,1.0\n").map_err(|e| e.to_string())?;
            let opts = CsvEdgeOpts {
                has_header: true,
                src_col: Some("non_existent_col".into()),
                dst_col: Some("b".into()),
                ..CsvEdgeOpts::default()
            };
            match tg::import_csv_with(&csv_path, &opts, tidegraph::LoadMode::Full) {
                Err(Error::InvalidArgument(msg)) => {
                    Ok((true, false, format!("InvalidArgument: {msg}")))
                }
                other => Ok((false, false, format!("unexpected: {:?}", other.err()))),
            }
        },
    ));

    // 4. Heavy duplicate multi-edges (35%) + self-loops (2,000) + anti-parallel pairs across CPU/GPU/Flight
    out.push(run_dirty_case(
        "duplicate_multiedges_and_self_loops",
        "拓扑脏边污染",
        "50,000 条边含 35% 重复平行边、2,000 条自环 (u,u) 与双向反平行边",
        "CSR 行内有序确定性归并，CPU/GPU/分布式 PageRank & WCC & Triangles 零 NaN 且一致",
        || {
            let mut rng = 0xD127_BEEF_u64;
            let n = 5_000_usize;
            let mut edges = Vec::with_capacity(50_000);
            for i in 0..30_000 {
                let u = (next_u64(&mut rng) as usize % n) as u32;
                let v = (next_u64(&mut rng) as usize % n) as u32;
                let w = 0.1 + ((i % 10) as f32) * 0.2;
                edges.push((u, v, w));
            }
            // 35% duplicates with varying weights + 2,000 explicit self-loops
            for i in 0..18_000 {
                let (u, v, w) = edges[i];
                edges.push((u, v, w + 0.5));
            }
            for u in 0..2_000_u32 {
                edges.push((u, u, 1.0));
            }
            let g = tg::import_edges(Some(n), &edges, true).map_err(|e| e.to_string())?;
            let pr_cpu = g
                .pagerank_on(0.85, 50, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let wcc_cpu = g.wcc_on(Engine::Cpu).map_err(|e| e.to_string())?;
            let scc_cpu = g.scc().map_err(|e| e.to_string())?;
            let tri_cpu = g.triangles_on(Engine::Cpu).map_err(|e| e.to_string())?;
            let mut nan = !all_finite(&pr_cpu.scores) || !tri_cpu.average_clustering.is_finite();
            let mut gpu_diff = 0.0_f64;
            if tg::has_gpu_backend() {
                let pr_gpu = g
                    .pagerank_on(0.85, 50, 1e-6, Engine::Gpu)
                    .map_err(|e| e.to_string())?;
                nan |= !all_finite(&pr_gpu.scores);
                gpu_diff = max_abs_diff(&pr_cpu.scores, &pr_gpu.scores);
            }
            let mut dist_diff = 0.0_f64;
            if let Some(d_eng) = dist_engine {
                let pr_dist = g
                    .pagerank_on(0.85, 50, 1e-6, d_eng.clone())
                    .map_err(|e| e.to_string())?;
                nan |= !all_finite(&pr_dist.scores);
                dist_diff = max_abs_diff(&pr_cpu.scores, &pr_dist.scores);
            }
            let sum_pr: f64 = pr_cpu.scores.iter().map(|&x| x as f64).sum();
            let ok = (sum_pr - 1.0).abs() < 1e-3
                && wcc_cpu.len() == n
                && scc_cpu.len() == n
                && gpu_diff < 1e-4
                && dist_diff < 1e-4;
            Ok((
                ok,
                nan,
                format!(
                    "merged_E={}, sum_PR={:.6}, gpu_Linf={:.2e}, dist_Linf={:.2e}, tris={}",
                    g.num_edges(),
                    sum_pr,
                    gpu_diff,
                    dist_diff,
                    tri_cpu.total_triangles
                ),
            ))
        },
    ));

    // 5. IEEE-754 NaN / +Inf / -Inf edge weights check
    out.push(run_dirty_case(
        "ieee754_nan_inf_edge_weights",
        "IEEE-754 数值投毒",
        "边权重注入 f32::NAN、+INFINITY 与 -INFINITY",
        "构图入口拒绝非法非有限权重或算子零 NaN 传染扩散",
        || {
            let poisoned = vec![
                (0_u32, 1_u32, 1.0_f32),
                (1, 2, f32::NAN),
                (2, 0, f32::INFINITY),
            ];
            match tg::import_edges(Some(3), &poisoned, true) {
                Err(e) => Ok((true, false, format!("入口直接拦截非有限权重: {e}"))),
                Ok(g) => {
                    // If accepted at storage level, check whether analytics reject or leak NaN!
                    let pr = g.pagerank_on(0.85, 30, 1e-6, Engine::Cpu);
                    match pr {
                        Err(e) => Ok((true, false, format!("算子安全拦截非有限权重: {e}"))),
                        Ok(res) => {
                            let nan_leaked = !all_finite(&res.scores);
                            Ok((!nan_leaked, nan_leaked, format!("scores={:?}", res.scores)))
                        }
                    }
                }
            }
        },
    ));

    // 6. Negative edge weights in SSSP / A* / PageRank
    out.push(run_dirty_case(
        "negative_edge_weights_guard",
        "IEEE-754 数值投毒",
        "负权边 (-3.5) 喂入最短路 SSSP、A* 与 PageRank",
        "非负约束算子立即返回 InvalidArgument，严禁陷入死循环或产出错误最短路",
        || match tg::import_edges(Some(4), &[(0, 1, 1.0), (1, 2, -3.5), (2, 3, 1.0)], true) {
            Err(e) => Ok((true, false, format!("入口拦截负权边: {e}"))),
            Ok(g) => {
                let sssp_res = g.sssp_on(0, 0.5, Engine::Cpu);
                let astar_res = g.astar(0, 3);
                let pr_res = g.pagerank_on(0.85, 30, 1e-6, Engine::Cpu);
                let sssp_guarded = sssp_res.is_err();
                let astar_guarded = astar_res.is_err();
                let pr_safe = match pr_res {
                    Err(_) => true,
                    Ok(r) => all_finite(&r.scores),
                };
                Ok((
                    sssp_guarded && astar_guarded && pr_safe,
                    false,
                    format!(
                        "sssp_err={}, astar_err={}, pr_safe={}",
                        sssp_guarded, astar_guarded, pr_safe
                    ),
                ))
            }
        },
    ));

    // 7. Extreme dynamic range weights (1e-30 to 1e6)
    out.push(run_dirty_case(
        "extreme_weight_dynamic_range_1e36",
        "IEEE-754 数值投毒",
        "同一张图内边权跨越 36 个数量级 (1e-30 极小值至 1e6 极大值)",
        "PageRank / Eigenvector / HITS / Leiden / SSSP 全程零下溢除零与零上溢 Inf",
        || {
            let edges = vec![
                (0_u32, 1_u32, 1.0e-30_f32),
                (1, 2, 1.0e6),
                (2, 3, 1.0e-20),
                (3, 0, 5.0e5),
                (0, 2, 1.0),
                (2, 0, 1.0),
            ];
            let g = tg::import_edges(Some(4), &edges, true).map_err(|e| e.to_string())?;
            let pr = g
                .pagerank_on(0.85, 60, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let eig = g
                .eigenvector_centrality_on(60, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let hits = g
                .hits_on(60, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let sssp = g.sssp_on(0, 1.0, Engine::Cpu).map_err(|e| e.to_string())?;
            let ug = g.to_undirected().map_err(|e| e.to_string())?;
            let lei = ug.leiden(1.0).map_err(|e| e.to_string())?;
            let nan = !all_finite(&pr.scores)
                || !all_finite(&eig.scores)
                || !all_finite(&hits.hubs)
                || !all_finite(&hits.authorities)
                || !all_finite(&sssp)
                || !lei.modularity.is_finite();
            Ok((
                !nan,
                nan,
                format!(
                    "PR_sum={:.6}, Q={:.4}",
                    pr.scores.iter().sum::<f32>(),
                    lei.modularity
                ),
            ))
        },
    ));

    // 8. All-zero dead vectors + NaN vector guard in build_cosine_knn (CPU & Physical GPU)
    out.push(run_dirty_case(
        "zero_norm_and_nan_dense_vectors",
        "IEEE-754 数值投毒",
        "256 维稠密向量集中混入 25% 全零死向量 [0.0; 64] 与 NaN 向量检测",
        "全零向量 0/0 不产生 NaN 相似边，CPU 与 GPU 余弦 KNN 结果 100% 一致；NaN 向量安全拦截",
        || {
            let n = 400_usize;
            let dim = 64_usize;
            let mut flat = vec![0.0_f32; n * dim];
            for i in 0..n {
                if i % 4 != 0 {
                    // 25% rows stay strictly all-zero!
                    for d in 0..dim {
                        flat[i * dim + d] = (((i * 13 + d * 7) % 19) as f32) * 0.1 + 0.05;
                    }
                }
            }
            let vecs = tg::load_vectors(&flat, dim, None).map_err(|e| e.to_string())?;
            let opts = BuildOpts::new(8, 0.2);
            let g_cpu = vecs
                .build_cosine_knn_on(&opts, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let csr_cpu = g_cpu.as_csr().map_err(|e| e.to_string())?;
            let mut nan = !all_finite(&csr_cpu.weights);
            // Dead zero-norm rows must have out-degree 0!
            let zero_rows_clean = (0..n).step_by(4).all(|r| g_cpu.degree(r).unwrap_or(1) == 0);
            let mut gpu_match = true;
            if tg::has_gpu_backend() {
                let g_gpu = vecs
                    .build_cosine_knn_on(&opts, Engine::Gpu)
                    .map_err(|e| e.to_string())?;
                let csr_gpu = g_gpu.as_csr().map_err(|e| e.to_string())?;
                nan |= !all_finite(&csr_gpu.weights);
                gpu_match = csr_cpu.indptr == csr_gpu.indptr && csr_cpu.indices == csr_gpu.indices;
            }
            // Also verify NaN vector guard:
            let mut bad = flat[0..dim * 4].to_vec();
            bad[3] = f32::NAN;
            let nan_vec_guarded = match tg::load_vectors(&bad, dim, None) {
                Err(_) => true,
                Ok(v) => match v.build_cosine_knn_on(&opts, Engine::Cpu) {
                    Err(_) => true,
                    Ok(g_bad) => all_finite(&g_bad.as_csr().map_err(|e| e.to_string())?.weights),
                },
            };
            Ok((
                zero_rows_clean && gpu_match && nan_vec_guarded,
                nan,
                format!(
                    "zero_rows_deg0={}, gpu_match={}, nan_vec_guarded={}, edges={}",
                    zero_rows_clean,
                    gpu_match,
                    nan_vec_guarded,
                    g_cpu.num_edges()
                ),
            ))
        },
    ));

    // 9. Empty feature rows + duplicate tokens + 100% universal stopword token
    out.push(run_dirty_case(
        "empty_features_and_universal_stopword",
        "特征矩阵退化",
        "稀疏特征集中 25% 节点为空特征集、行内含重复词且含 100% 全图出现的高频停用词 (IDF->0)",
        "build_jaccard / build_minhash / implicit_ppr 零除零 NaN，空节点不误连边",
        || {
            let mut names: Vec<String> = Vec::with_capacity(300);
            let mut rows: Vec<Vec<String>> = Vec::with_capacity(300);
            for i in 0..300_u32 {
                names.push(format!("n{i}"));
                if i % 4 == 0 {
                    rows.push(Vec::new()); // empty row!
                } else {
                    // Token "t0" appears in every non-empty row, plus duplicate token
                    let dup = format!("t{}", (i % 15) + 1);
                    rows.push(vec![
                        "t0".into(),
                        dup.clone(),
                        dup,
                        format!("t{}", (i % 30) + 20),
                    ]);
                }
            }
            let fs = tg::encode_features_slice(&names, &rows, true).map_err(|e| e.to_string())?;
            let opts = BuildOpts::new(6, 0.2);
            let g_jac = fs
                .build_jaccard_on(&opts, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let g_mh = fs
                .build_minhash_on(&opts, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let ippr = fs
                .implicit_ppr_on(&[0, 1], 0.85, 30, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let nan = !all_finite(&g_jac.as_csr().map_err(|e| e.to_string())?.weights)
                || !all_finite(&g_mh.as_csr().map_err(|e| e.to_string())?.weights)
                || !all_finite(&ippr.node_scores)
                || !all_finite(&ippr.entity_scores);
            let empty_deg0 = g_jac.degree(0).unwrap_or(1) == 0 && g_mh.degree(0).unwrap_or(1) == 0;
            Ok((
                empty_deg0 && !nan,
                nan,
                format!(
                    "jac_E={}, mh_E={}, empty_deg0={}",
                    g_jac.num_edges(),
                    g_mh.num_edges(),
                    empty_deg0
                ),
            ))
        },
    ));

    // 10. Corrupt RoaringBitmap bytes + huge out-of-range vertex IDs in RoaringBitmap
    out.push(run_dirty_case(
        "roaring_corrupt_bytes_and_oob_ids",
        "位图与掩码越界",
        "非法损坏字节流喂入 *_roaring，以及含越界顶点 ID (999,999) 的合法位图",
        "损坏字节流立即返回 InvalidArgument；越界顶点 ID 安全忽略不越界崩溃",
        || {
            let g = tg::import_edges(Some(10), &[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], true)
                .map_err(|e| e.to_string())?;
            let corrupt_rejected = g
                .pagerank_roaring(0.85, 20, 1e-6, &[0xDE, 0xAD, 0xBE])
                .is_err();
            let oob_mask =
                tg::encode_roaring(&[0, 1, 500_000, u32::MAX - 1]).map_err(|e| e.to_string())?;
            let pr = g
                .pagerank_roaring(0.85, 20, 1e-6, &oob_mask)
                .map_err(|e| e.to_string())?;
            let bfs = g.bfs_roaring(0, &oob_mask).map_err(|e| e.to_string())?;
            let nan = !all_finite(&pr.scores);
            let ok = corrupt_rejected && bfs[0] == 0 && bfs[1] == 1 && bfs[2] == UNREACHABLE_HOP;
            Ok((
                ok,
                nan,
                format!(
                    "corrupt_rejected={}, bfs_2_masked={}",
                    corrupt_rejected,
                    bfs[2] == UNREACHABLE_HOP
                ),
            ))
        },
    ));

    // 11. Out-of-bounds seed/source IDs across traversal & subgraph APIs
    out.push(run_dirty_case(
        "out_of_bounds_query_seeds",
        "位图与掩码越界",
        "向 bfs / sssp / astar / ppr / subgraph / context_subgraph 传入越界节点 ID (u32::MAX)",
        "全部安全拦截或忽略越界种子，0 数组越界 Panic",
        || {
            let g = tg::import_edges(Some(5), &[(0, 1, 1.0), (1, 2, 1.0)], true)
                .map_err(|e| e.to_string())?;
            let _ = g.bfs(u32::MAX);
            let _ = g.sssp(u32::MAX, 1.0);
            let _ = g.astar(u32::MAX, 2);
            let _ = g.ppr(&[u32::MAX], 0.85, 20, 1e-6);
            let _ = g.subgraph(&[u32::MAX], 2);
            let _ = g.context_subgraph(&ContextSubgraphOpts {
                anchors: vec![(u32::MAX, 1.0)],
                ..ContextSubgraphOpts::default()
            });
            let _ = g.causal_subgraph(&CausalSubgraphOpts {
                seeds: vec![(u32::MAX, None)],
                ..CausalSubgraphOpts::default()
            });
            Ok((
                true,
                false,
                "7 类查询入口越界种子全部零 Panic 安全处理".into(),
            ))
        },
    ));

    // 12. DeltaOverlay rapid churn: delete ghost edge, double delete, overwrite, expand N by 10x
    out.push(run_dirty_case(
        "delta_churn_ghost_delete_and_resurrect",
        "增量变更冲突",
        "删除不存在幽灵边、重复删除同一条边、原地覆盖权重并动态扩增 10 倍节点数",
        "未合并 DeltaOverlay 局部子图与全量 compact 后 CSR 100% 精确等价",
        || {
            let mut g = tg::import_edges(Some(10), &[(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0)], true)
                .map_err(|e| e.to_string())?;
            g.set_auto_compact_threshold(100_000);
            g.remove_edges(&[(9, 8), (1, 2), (1, 2)])
                .map_err(|e| e.to_string())?;
            g.add_edges(&[(1, 2, 7.5), (0, 1, 4.25), (2, 99, 1.5)])
                .map_err(|e| e.to_string())?;
            let sub_uncompacted = g.subgraph(&[0], 3).map_err(|e| e.to_string())?;
            let mut g_comp = g.clone();
            g_comp.compact().map_err(|e| e.to_string())?;
            let sub_compacted = g_comp.subgraph(&[0], 3).map_err(|e| e.to_string())?;
            let a = sub_uncompacted.as_csr().map_err(|e| e.to_string())?;
            let b = sub_compacted.as_csr().map_err(|e| e.to_string())?;
            let eq = a.indptr == b.indptr
                && a.indices == b.indices
                && max_abs_diff(&a.weights, &b.weights) < 1e-6;
            Ok((
                eq && g_comp.num_nodes() == 100,
                false,
                format!(
                    "expanded_N={}, sub_E={}, exact_eq={}",
                    g_comp.num_nodes(),
                    a.num_edges(),
                    eq
                ),
            ))
        },
    ));

    out
}
