//! Adversarial dirty-data, extreme boundary degeneracy, pathological topology,
//! and v0.5.0 online MVCC / GraphRAG robustness evaluation suite for TideGraph v0.5.0.
//!
//! Run with:
//!   cargo run --manifest-path benchmarks/Cargo.toml --release --locked --features gpu,flight,redb,object-store,postgres --example robustness_eval

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tidegraph::{
    self as tg, BuildOpts, CausalSubgraphOpts, CausalTimeOrder, ClusterOptions,
    ContextSubgraphOpts, CsvEdgeOpts, DeltaEdgeRecord, Engine, Error, Graph, SpaceManager,
    UNREACHABLE_HOP, WorkerServer,
};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - (y as f64)).abs())
        .fold(0.0_f64, f64::max)
}

fn all_finite(xs: &[f32]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

#[derive(Serialize)]
struct DirtyCaseReport {
    id: String,
    category: String,
    description: String,
    expected_outcome: String,
    passed: bool,
    panicked: bool,
    nan_or_inf_leaked: bool,
    elapsed_ms: f64,
    detail: String,
}

#[derive(Serialize)]
struct BoundaryGraphReport {
    name: String,
    num_nodes: usize,
    num_edges: usize,
    operators_tested: usize,
    operators_passed: usize,
    panics: usize,
    nan_leaks: usize,
    elapsed_ms: f64,
    highlights: String,
    failures: Vec<String>,
}

#[derive(Serialize)]
struct TopologyBenchReport {
    name: String,
    label_zh: String,
    num_nodes: usize,
    num_edges: usize,
    max_degree: u32,
    avg_degree: f64,
    pagerank_cpu_ms: f64,
    pagerank_ooc_ms: f64,
    pagerank_gpu_ms: Option<f64>,
    pagerank_dist_ms: Option<f64>,
    bfs_cpu_ms: f64,
    sssp_cpu_ms: f64,
    wcc_cpu_ms: f64,
    scc_cpu_ms: f64,
    leiden_cpu_ms: Option<f64>,
    triangles_cpu_ms: Option<f64>,
    kcore_cpu_ms: f64,
    pr_mass_sum: f64,
    pr_cpu_vs_ooc_linf: f64,
    pr_cpu_vs_gpu_linf: Option<f64>,
    pr_cpu_vs_dist_linf: Option<f64>,
    invariant_verified: bool,
    invariant_note: String,
}

#[derive(Serialize)]
struct ContextSubgraphEval {
    total_nodes: usize,
    total_edges: usize,
    planted_bridge_nodes: Vec<u32>,
    naive_2hop_bfs_nodes: usize,
    naive_2hop_hub_contamination_pct: f64,
    naive_2hop_ms: f64,
    unpenalized_ctx_bridge_recall_pct: f64,
    unpenalized_ctx_hub_ratio_pct: f64,
    penalized_ctx_nodes: usize,
    penalized_ctx_edges: usize,
    penalized_ctx_bridge_recall_pct: f64,
    penalized_ctx_hub_contamination_pct: f64,
    penalized_ctx_ms: f64,
    sweep_penalties: Vec<PenaltySweepPoint>,
}

#[derive(Serialize)]
struct PenaltySweepPoint {
    degree_penalty: f32,
    bridge_recall_pct: f64,
    hub_contamination_pct: f64,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct CausalSubgraphEval {
    total_nodes: usize,
    total_temporal_edges: usize,
    injected_backward_traps: usize,
    injected_equal_ts_bursts: usize,
    injected_stale_lag_traps: usize,
    non_decreasing_nodes: usize,
    non_decreasing_backward_leaks: usize,
    non_decreasing_stale_leaks: usize,
    non_decreasing_equal_ts_admitted: usize,
    non_decreasing_ms: f64,
    strictly_increasing_nodes: usize,
    strictly_increasing_backward_leaks: usize,
    strictly_increasing_equal_ts_leaks: usize,
    strictly_increasing_ms: f64,
}

#[derive(Serialize)]
struct MvccStressEval {
    base_nodes: usize,
    base_edges: usize,
    delta_batches: usize,
    total_delta_mutations: usize,
    reader_threads: usize,
    total_concurrent_reads: usize,
    stale_watermark_violations: usize,
    read_p50_us: f64,
    read_p95_us: f64,
    read_p99_us: f64,
    write_batch_avg_us: f64,
    compaction_ms: f64,
    reindexed_holes: bool,
    nodes_before_compact: usize,
    nodes_after_compact: usize,
}

#[derive(Serialize)]
struct RoaringSelectivityPoint {
    selectivity_pct: f64,
    allowed_nodes: usize,
    roaring_bytes: usize,
    zero_copy_pr_ms: f64,
    materialized_induced_plus_pr_ms: f64,
    speedup_vs_materialized: f64,
    linf_vs_induced_exact: f64,
}

#[derive(Serialize)]
struct RobustnessReport {
    version: String,
    has_gpu: bool,
    has_flight: bool,
    has_redb: bool,
    has_object_store: bool,
    total_cases_executed: usize,
    total_cases_passed: usize,
    total_panics: usize,
    total_nan_leaks: usize,
    dirty_data_matrix: Vec<DirtyCaseReport>,
    boundary_degeneracies: Vec<BoundaryGraphReport>,
    pathological_topologies: Vec<TopologyBenchReport>,
    astar_grid_speedup: AstarGridEval,
    context_subgraph_eval: ContextSubgraphEval,
    causal_subgraph_eval: CausalSubgraphEval,
    mvcc_stress_eval: MvccStressEval,
    roaring_selectivity_curve: Vec<RoaringSelectivityPoint>,
}

#[derive(Serialize)]
struct AstarGridEval {
    grid_dims: String,
    sssp_ms: f64,
    astar_manhattan_ms: f64,
    astar_zero_heuristic_ms: f64,
    speedup_vs_sssp: f64,
    exact_cost_match: bool,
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

fn eval_dirty_data_matrix(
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

fn eval_all_ops_on_boundary_graph(
    name: &str,
    g: &Graph,
    dist_engine: Option<&Engine>,
) -> BoundaryGraphReport {
    let t0 = Instant::now();
    let n = g.num_nodes();
    let e = g.num_edges();
    let mut tested = 0_usize;
    let mut passed = 0_usize;
    let mut panics = 0_usize;
    let mut nan_leaks = 0_usize;
    let mut failures = Vec::new();

    let mut check_op =
        |op_name: &str, f: Box<dyn FnOnce() -> std::result::Result<bool, String>>| {
            tested += 1;
            match catch_unwind(AssertUnwindSafe(f)) {
                Ok(Ok(no_nan)) => {
                    if no_nan {
                        passed += 1;
                    } else {
                        nan_leaks += 1;
                        failures.push(format!("{op_name}: NaN/Inf leaked"));
                    }
                }
                Ok(Err(msg)) => {
                    failures.push(format!("{op_name}: {msg}"));
                }
                Err(_) => {
                    panics += 1;
                    failures.push(format!("{op_name}: PANIC"));
                }
            }
        };

    check_op(
        "density_and_avg_degree",
        Box::new(|| Ok(g.density().is_finite() && g.average_degree().is_finite())),
    );
    check_op(
        "degrees_and_histogram",
        Box::new(|| {
            let d = g.degrees().map_err(|e| e.to_string())?;
            let h = g.degree_histogram().map_err(|e| e.to_string())?;
            Ok(d.len() == n && h.iter().sum::<u64>() == n as u64)
        }),
    );
    check_op(
        "degree_centrality",
        Box::new(|| {
            let dc = g
                .degree_centrality_on(false, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            let dcw = g
                .degree_centrality_on(true, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            Ok(dc.len() == n && all_finite(&dc) && all_finite(&dcw))
        }),
    );
    check_op(
        "pagerank_cpu",
        Box::new(|| {
            let pr = g
                .pagerank_on(0.85, 50, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            Ok(pr.scores.len() == n && all_finite(&pr.scores))
        }),
    );
    check_op(
        "ppr_cpu",
        Box::new(|| {
            let seeds: &[u32] = if n > 0 { &[0] } else { &[] };
            match g.ppr_on(seeds, 0.85, 50, 1e-6, Engine::Cpu) {
                Ok(r) => Ok(r.scores.len() == n && all_finite(&r.scores)),
                Err(Error::InvalidArgument(_)) if n == 0 => Ok(true),
                Err(e) => Err(e.to_string()),
            }
        }),
    );
    check_op(
        "eigenvector_centrality",
        Box::new(|| {
            let r = g
                .eigenvector_centrality_on(50, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            Ok(r.scores.len() == n && all_finite(&r.scores))
        }),
    );
    check_op(
        "katz_centrality",
        Box::new(|| {
            let r = g
                .katz_centrality_on(0.005, 1.0, 50, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            Ok(r.scores.len() == n && all_finite(&r.scores))
        }),
    );
    check_op(
        "hits",
        Box::new(|| {
            let r = g
                .hits_on(50, 1e-6, Engine::Cpu)
                .map_err(|e| e.to_string())?;
            Ok(r.hubs.len() == n && all_finite(&r.hubs) && all_finite(&r.authorities))
        }),
    );
    if n <= 256 {
        check_op(
            "betweenness_centrality",
            Box::new(|| {
                let r = g
                    .betweenness_centrality(None, true)
                    .map_err(|e| e.to_string())?;
                Ok(r.len() == n && all_finite(&r))
            }),
        );
        check_op(
            "closeness_and_harmonic",
            Box::new(|| {
                let c = g.closeness_centrality(None).map_err(|e| e.to_string())?;
                let h = g.harmonic_centrality(None).map_err(|e| e.to_string())?;
                Ok(c.len() == n && h.len() == n && all_finite(&c) && all_finite(&h))
            }),
        );
    }
    check_op(
        "bfs_and_sssp",
        Box::new(|| {
            if n == 0 {
                return Ok(g.bfs(0).is_err() && g.sssp(0, 1.0).is_err());
            }
            let b = g.bfs_on(0, Engine::Cpu).map_err(|e| e.to_string())?;
            let s = g.sssp_on(0, 1.0, Engine::Cpu).map_err(|e| e.to_string())?;
            let finite_or_inf = s.iter().all(|v| v.is_finite() || *v == f32::INFINITY);
            Ok(b.len() == n && s.len() == n && finite_or_inf)
        }),
    );
    check_op(
        "astar",
        Box::new(|| {
            if n == 0 {
                return Ok(g.astar(0, 0).is_err());
            }
            let r = g.astar(0, (n - 1) as u32).map_err(|e| e.to_string())?;
            Ok(r.map(|(cost, _)| cost.is_finite()).unwrap_or(true))
        }),
    );
    check_op(
        "wcc_and_scc",
        Box::new(|| {
            let w = g.wcc_on(Engine::Cpu).map_err(|e| e.to_string())?;
            let s = g.scc().map_err(|e| e.to_string())?;
            Ok(w.len() == n && s.len() == n)
        }),
    );
    check_op(
        "toposort",
        Box::new(|| match g.toposort() {
            Ok(order) => Ok(order.len() == n),
            Err(Error::InvalidArgument(_)) | Err(Error::Runtime(_)) => Ok(true),
            Err(e) => Err(e.to_string()),
        }),
    );
    check_op(
        "mst_cut_vertices_bridges",
        Box::new(|| {
            let mst = g.mst().map_err(|e| e.to_string())?;
            let ap = g.articulation_points().map_err(|e| e.to_string())?;
            let br = g.bridges().map_err(|e| e.to_string())?;
            Ok(mst.len() <= n && ap.len() <= n && br.len() <= e.max(1))
        }),
    );
    check_op(
        "k_core_and_triangles_and_clustering",
        Box::new(|| {
            let kc = g.k_core_on(Engine::Cpu).map_err(|e| e.to_string())?;
            let tri = g.triangles_on(Engine::Cpu).map_err(|e| e.to_string())?;
            let cc = g
                .clustering_coefficient_on(Engine::Cpu)
                .map_err(|e| e.to_string())?;
            Ok(kc.len() == n
                && all_finite(&cc)
                && tri.average_clustering.is_finite()
                && tri.transitivity.is_finite())
        }),
    );
    if n <= 50_000 {
        check_op(
            "leiden_louvain_lpa",
            Box::new(|| {
                let ug = g.to_undirected().map_err(|e| e.to_string())?;
                let lei = ug.leiden(1.0).map_err(|e| e.to_string())?;
                let lou = ug.louvain(1.0).map_err(|e| e.to_string())?;
                let lpa = g.lpa_on(20, Engine::Cpu).map_err(|e| e.to_string())?;
                Ok(lei.labels.len() == n
                    && lou.labels.len() == n
                    && lpa.labels.len() == n
                    && lei.modularity.is_finite()
                    && lou.modularity.is_finite()
                    && lpa.modularity.is_finite())
            }),
        );
    }
    check_op(
        "context_and_causal_subgraphs",
        Box::new(|| {
            let anchors = if n > 0 { vec![(0, 1.0)] } else { vec![] };
            let ctx = g.context_subgraph(&ContextSubgraphOpts {
                anchors,
                max_nodes: 16,
                ..ContextSubgraphOpts::default()
            });
            let seeds = if n > 0 { vec![(0, None)] } else { vec![] };
            let cau = g.causal_subgraph(&CausalSubgraphOpts {
                seeds,
                max_hops: 3,
                ..CausalSubgraphOpts::default()
            });
            let ctx_ok = match ctx {
                Ok(r) => r.nodes.iter().all(|x| x.fused_score.is_finite()),
                Err(Error::InvalidArgument(_)) if n == 0 => true,
                Err(_) => false,
            };
            let cau_ok = match cau {
                Ok(_) => true,
                // Non-temporal graphs without `timestamps_ms` or empty `n == 0` return typed InvalidArgument
                Err(Error::InvalidArgument(_)) => true,
                Err(_) => false,
            };
            Ok(ctx_ok && cau_ok)
        }),
    );

    if n > 0 && tg::has_gpu_backend() {
        check_op(
            "gpu_pagerank_wcc",
            Box::new(|| {
                let pr = g
                    .pagerank_on(0.85, 50, 1e-6, Engine::Gpu)
                    .map_err(|e| e.to_string())?;
                let wcc = g.wcc_on(Engine::Gpu).map_err(|e| e.to_string())?;
                Ok(all_finite(&pr.scores) && wcc.len() == n)
            }),
        );
    }
    if n >= 3
        && let Some(d_eng) = dist_engine
    {
        check_op(
            "flight_dist_pagerank_wcc",
            Box::new(|| {
                let pr = g
                    .pagerank_on(0.85, 50, 1e-6, d_eng.clone())
                    .map_err(|e| e.to_string())?;
                let wcc = g.wcc_on(d_eng.clone()).map_err(|e| e.to_string())?;
                Ok(all_finite(&pr.scores) && wcc.len() == n)
            }),
        );
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let highlights = format!(
        "N={n}, E={e}, {passed}/{tested} 项算子簇通过, panics={panics}, nan_leaks={nan_leaks}"
    );
    BoundaryGraphReport {
        name: name.into(),
        num_nodes: n,
        num_edges: e,
        operators_tested: tested,
        operators_passed: passed,
        panics,
        nan_leaks,
        elapsed_ms,
        highlights,
        failures,
    }
}

fn bench_pathological_topology(
    name: &str,
    label_zh: &str,
    g: &Graph,
    tmp_dir: &std::path::Path,
    dist_engine: Option<&Engine>,
    run_heavy_triangles_leiden: bool,
    invariant_fn: impl FnOnce(&Graph, &[f32]) -> tg::Result<(bool, String)>,
) -> tg::Result<TopologyBenchReport> {
    let n = g.num_nodes();
    let e = g.num_edges();
    let max_degree = g.max_degree()?;
    let avg_degree = g.average_degree();

    let gar_dir = tmp_dir.join(format!("gar_{name}"));
    g.export_graphar(&gar_dir, (n / 4).max(1024))?;
    let g_ooc = tg::import_graphar(&gar_dir, tg::LoadMode::Lazy)?;

    let t0 = Instant::now();
    let pr_cpu = g.pagerank_on(0.85, 100, 1e-6, Engine::Cpu)?;
    let pagerank_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let pr_ooc = g_ooc.pagerank_on(0.85, 100, 1e-6, Engine::Cpu)?;
    let pagerank_ooc_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let pr_cpu_vs_ooc_linf = max_abs_diff(&pr_cpu.scores, &pr_ooc.scores);

    let (pagerank_gpu_ms, pr_cpu_vs_gpu_linf) = if tg::has_gpu_backend() {
        let _ = g.pagerank_on(0.85, 5, 1e-6, Engine::Gpu); // warm VRAM CSR cache
        let t0 = Instant::now();
        let pr_gpu = g.pagerank_on(0.85, 100, 1e-6, Engine::Gpu)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (Some(ms), Some(max_abs_diff(&pr_cpu.scores, &pr_gpu.scores)))
    } else {
        (None, None)
    };

    let (pagerank_dist_ms, pr_cpu_vs_dist_linf) = if let Some(d_eng) = dist_engine {
        let t0 = Instant::now();
        let pr_dist = g.pagerank_on(0.85, 100, 1e-6, d_eng.clone())?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (
            Some(ms),
            Some(max_abs_diff(&pr_cpu.scores, &pr_dist.scores)),
        )
    } else {
        (None, None)
    };

    let t0 = Instant::now();
    let _ = g.bfs_on(0, Engine::Cpu)?;
    let bfs_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let _ = g.sssp_on(0, 1.0, Engine::Cpu)?;
    let sssp_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let _ = g.wcc_on(Engine::Cpu)?;
    let wcc_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let _ = g.scc()?;
    let scc_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let _ = g.k_core_on(Engine::Cpu)?;
    let kcore_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (leiden_cpu_ms, triangles_cpu_ms) = if run_heavy_triangles_leiden {
        let ug = g.to_undirected()?;
        let t0 = Instant::now();
        let _ = ug.leiden(1.0)?;
        let l_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let _ = g.triangles_on(Engine::Cpu)?;
        let tr_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (Some(l_ms), Some(tr_ms))
    } else {
        (None, None)
    };

    let pr_mass_sum: f64 = pr_cpu.scores.iter().map(|&v| v as f64).sum();
    let (inv_ok, inv_note) = invariant_fn(g, &pr_cpu.scores)?;
    let _ = fs::remove_dir_all(&gar_dir);

    Ok(TopologyBenchReport {
        name: name.into(),
        label_zh: label_zh.into(),
        num_nodes: n,
        num_edges: e,
        max_degree,
        avg_degree,
        pagerank_cpu_ms,
        pagerank_ooc_ms,
        pagerank_gpu_ms,
        pagerank_dist_ms,
        bfs_cpu_ms,
        sssp_cpu_ms,
        wcc_cpu_ms,
        scc_cpu_ms,
        leiden_cpu_ms,
        triangles_cpu_ms,
        kcore_cpu_ms,
        pr_mass_sum,
        pr_cpu_vs_ooc_linf,
        pr_cpu_vs_gpu_linf,
        pr_cpu_vs_dist_linf,
        invariant_verified: inv_ok
            && (pr_mass_sum - 1.0).abs() < 1e-3
            && pr_cpu_vs_ooc_linf < 1e-5
            && pr_cpu_vs_gpu_linf.map(|d| d < 1e-4).unwrap_or(true)
            && pr_cpu_vs_dist_linf.map(|d| d < 1e-4).unwrap_or(true),
        invariant_note: inv_note,
    })
}

fn eval_context_subgraph_blackhole() -> tg::Result<ContextSubgraphEval> {
    // 20,000-node Knowledge Graph with 3 query anchors (0, 1, 2),
    // 9 planted specific reasoning bridge entities (10..=18, including zero-out-degree sink entities),
    // and 5 black-hole super-hubs (20..=24) each connected to 15,000 background noise entities!
    let n = 20_000_usize;
    let anchors = [0_u32, 1, 2];
    let planted_bridges: Vec<u32> = (10..=18_u32).collect();
    let super_hubs = [20_u32, 21, 22, 23, 24];

    let mut edges: Vec<(u32, u32, f32, u16, i64)> = Vec::with_capacity(90_000);
    let mut seq = 1_i64;
    // Specific high-signal multi-anchor reasoning paths:
    for &(u, v, w) in &[
        (0_u32, 10_u32, 2.5_f32),
        (10, 11, 2.4),
        (1, 11, 2.5), // sink bridge 11 reached by anchors 0 & 1
        (1, 12, 2.3),
        (12, 13, 2.4),
        (2, 13, 2.5), // sink bridge 13 reached by anchors 1 & 2
        (0, 14, 2.2),
        (14, 15, 2.2),
        (15, 2, 2.3),
        (10, 16, 2.0),
        (16, 17, 2.0),
        (17, 18, 2.0),
        (18, 1, 2.1),
    ] {
        edges.push((u, v, w, 1, seq));
        seq += 1;
    }

    // Connect anchors ALSO to the 5 generic black-hole hubs (e.g. "Country: China", "Type: Document"):
    for &a in &anchors {
        for &h in &super_hubs {
            edges.push((a, h, 1.5, 2, seq));
            seq += 1;
            edges.push((h, a, 1.0, 2, seq));
            seq += 1;
        }
    }
    // Each super-hub connects out & in to 15,000 background noise entities (`100..15100`):
    for (hi, &h) in super_hubs.iter().enumerate() {
        for v in (100 + hi * 800)..(15_100 + hi * 800) {
            let vid = (v % (n - 200) + 100) as u32;
            edges.push((h, vid, 1.0, 3, seq));
            seq += 1;
        }
    }

    let g = tg::import_typed_edges(Some(n), &edges, None, true)?;
    let ug = g.to_undirected()?;

    // 1. Naive 2-hop neighborhood around anchors (what naive GraphRAG SQL/Cypher 2-hop expansion returns):
    let t0 = Instant::now();
    let sub_2hop = ug.subgraph(&anchors, 2)?;
    let naive_2hop_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let naive_nodes = sub_2hop.num_nodes();
    let naive_contam = ((naive_nodes.saturating_sub(anchors.len() + planted_bridges.len())) as f64
        / (naive_nodes.max(1) as f64))
        * 100.0;

    let bridge_set: HashSet<u32> = planted_bridges.iter().copied().collect();
    let mut sweep_penalties = Vec::new();
    for &pen in &[0.0_f32, 0.25, 0.50, 0.75, 1.0] {
        let opts = ContextSubgraphOpts {
            anchors: vec![(0, 1.0), (1, 1.0), (2, 1.0)],
            degree_penalty: pen,
            max_nodes: 20,
            max_edges: 64,
            max_hops: 3,
            bridge_anchors: true,
            ..ContextSubgraphOpts::default()
        };
        let t0 = Instant::now();
        let res = g.context_subgraph(&opts)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let hit_bridges = res
            .nodes
            .iter()
            .filter(|nd| bridge_set.contains(&nd.node_id))
            .count();
        let noise_nodes = res.nodes.iter().filter(|nd| nd.node_id >= 20).count();
        sweep_penalties.push(PenaltySweepPoint {
            degree_penalty: pen,
            bridge_recall_pct: (hit_bridges as f64 / planted_bridges.len() as f64) * 100.0,
            hub_contamination_pct: (noise_nodes as f64 / res.nodes.len().max(1) as f64) * 100.0,
            elapsed_ms: ms,
        });
    }

    let unpen = &sweep_penalties[0];
    let best_opts = ContextSubgraphOpts {
        anchors: vec![(0, 1.0), (1, 1.0), (2, 1.0)],
        degree_penalty: 0.75,
        max_nodes: 20,
        max_edges: 64,
        max_hops: 3,
        bridge_anchors: true,
        ..ContextSubgraphOpts::default()
    };
    let t0 = Instant::now();
    let best_res = g.context_subgraph(&best_opts)?;
    let penalized_ctx_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let best_hits = best_res
        .nodes
        .iter()
        .filter(|nd| bridge_set.contains(&nd.node_id))
        .count();
    let best_noise = best_res.nodes.iter().filter(|nd| nd.node_id >= 20).count();

    Ok(ContextSubgraphEval {
        total_nodes: g.num_nodes(),
        total_edges: g.num_edges(),
        planted_bridge_nodes: planted_bridges.clone(),
        naive_2hop_bfs_nodes: naive_nodes,
        naive_2hop_hub_contamination_pct: naive_contam,
        naive_2hop_ms,
        unpenalized_ctx_bridge_recall_pct: unpen.bridge_recall_pct,
        unpenalized_ctx_hub_ratio_pct: unpen.hub_contamination_pct,
        penalized_ctx_nodes: best_res.nodes.len(),
        penalized_ctx_edges: best_res.edges.len(),
        penalized_ctx_bridge_recall_pct: (best_hits as f64 / planted_bridges.len() as f64) * 100.0,
        penalized_ctx_hub_contamination_pct: (best_noise as f64
            / best_res.nodes.len().max(1) as f64)
            * 100.0,
        penalized_ctx_ms,
        sweep_penalties,
    })
}

fn eval_causal_subgraph_adversarial() -> tg::Result<CausalSubgraphEval> {
    // 20,000-node temporal event graph:
    // - True strictly-increasing chain: 0 -> 1 -> ... -> 50 (t = 1000, 1010, ..., 1500, step +10ms)
    // - Equal-timestamp burst branches from chain nodes 1..=40 to 1001..=1040 (dt = 0ms)
    // - 5,000 backward time-travel trap edges from chain nodes to 2000..7000 (t_child < t_parent!)
    // - 3,000 excessive-lag stale edges from chain nodes to 8000..11000 (dt = +5,000ms > max_hop_lag_ms=200ms)
    let n = 20_000_usize;
    let mut edges: Vec<(u32, u32, f32, i64)> = Vec::with_capacity(10_000);
    for step in 0..50_u32 {
        let ts = 1000 + (step as i64 + 1) * 10;
        edges.push((step, step + 1, 1.0, ts));
    }
    let burst_count = 40_usize;
    for step in 1..=40_u32 {
        let parent_ts = 1000 + (step as i64) * 10;
        edges.push((step, 1000 + step, 1.0, parent_ts)); // equal timestamp dt = 0!
    }
    let backward_traps = 5_000_usize;
    for i in 0..backward_traps {
        let src = ((i % 49) + 1) as u32;
        let parent_ts = 1000 + (src as i64) * 10;
        let dst = (2000 + i) as u32;
        edges.push((src, dst, 1.0, parent_ts - 5 - ((i % 50) as i64))); // strictly earlier!
    }
    let stale_traps = 3_000_usize;
    for i in 0..stale_traps {
        let src = ((i % 49) + 1) as u32;
        let parent_ts = 1000 + (src as i64) * 10;
        let dst = (8000 + i) as u32;
        edges.push((src, dst, 1.0, parent_ts + 500 + ((i % 1000) as i64))); // lag >= 500ms > 200ms!
    }

    let g = tg::import_temporal_edges(Some(n), &edges, true)?;

    let t0 = Instant::now();
    let nd = g.causal_subgraph(&CausalSubgraphOpts {
        seeds: vec![(0, Some(1000))],
        max_hops: 60,
        max_nodes: 500,
        max_edges: 1_000,
        order: CausalTimeOrder::NonDecreasing,
        max_hop_lag_ms: Some(200),
        ..CausalSubgraphOpts::default()
    })?;
    let non_decreasing_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let nd_back_leaks = nd
        .nodes
        .iter()
        .filter(|x| (2000..7000).contains(&(x.node_id as usize)))
        .count();
    let nd_stale_leaks = nd
        .nodes
        .iter()
        .filter(|x| (8000..11000).contains(&(x.node_id as usize)))
        .count();
    let nd_equal_admitted = nd
        .nodes
        .iter()
        .filter(|x| (1001..=1040).contains(&(x.node_id as usize)))
        .count();

    let t0 = Instant::now();
    let si = g.causal_subgraph(&CausalSubgraphOpts {
        seeds: vec![(0, Some(1000))],
        max_hops: 60,
        max_nodes: 500,
        max_edges: 1_000,
        order: CausalTimeOrder::StrictlyIncreasing,
        max_hop_lag_ms: Some(200),
        ..CausalSubgraphOpts::default()
    })?;
    let strictly_increasing_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let si_back_leaks = si
        .nodes
        .iter()
        .filter(|x| (2000..7000).contains(&(x.node_id as usize)))
        .count();
    let si_equal_leaks = si
        .nodes
        .iter()
        .filter(|x| (1001..=1040).contains(&(x.node_id as usize)))
        .count();

    Ok(CausalSubgraphEval {
        total_nodes: n,
        total_temporal_edges: edges.len(),
        injected_backward_traps: backward_traps,
        injected_equal_ts_bursts: burst_count,
        injected_stale_lag_traps: stale_traps,
        non_decreasing_nodes: nd.nodes.len(),
        non_decreasing_backward_leaks: nd_back_leaks,
        non_decreasing_stale_leaks: nd_stale_leaks,
        non_decreasing_equal_ts_admitted: nd_equal_admitted,
        non_decreasing_ms,
        strictly_increasing_nodes: si.nodes.len(),
        strictly_increasing_backward_leaks: si_back_leaks,
        strictly_increasing_equal_ts_leaks: si_equal_leaks,
        strictly_increasing_ms,
    })
}

fn eval_mvcc_concurrent_stress(tmp_dir: &std::path::Path) -> tg::Result<MvccStressEval> {
    // Base CSR with intentional high-ID sparse hole (`0..10_000` active + vertex `49_999` sparse outlier)
    let mut rng = 0x51A9_5ACE_u64;
    let active_base = 10_000_usize;
    let mut base_edges = Vec::with_capacity(80_000);
    for i in 0..80_000_i64 {
        let u = (next_u64(&mut rng) as usize % active_base) as u32;
        let v = (next_u64(&mut rng) as usize % active_base) as u32;
        if u != v {
            base_edges.push((u, v, 1.0_f32, 1_u16, i + 1));
        }
    }
    // Sparse high-ID vertex 49_999 that will be tombstoned during delta stream so hole reclamation shrinks 50,000 -> ~10,000!
    base_edges.push((0, 49_999, 1.0, 1, 90_000));
    let base_csr = tg::CsrGraph::from_typed_edges(Some(50_000), &base_edges, None, true)?;
    let base_e_count = base_csr.num_edges();

    let mgr = SpaceManager::new(tmp_dir.join("mvcc_bench_cache"), None, 8, 60_000);
    mgr.mount_space("stress_space", base_csr, 100, None, None)?;
    let space = mgr.get_or_wake_space("stress_space")?;

    let stop = Arc::new(AtomicBool::new(false));
    let reader_threads = 6_usize;
    let mut handles = Vec::with_capacity(reader_threads);

    for tid in 0..reader_threads {
        let sp = Arc::clone(&space);
        let stop_flag = Arc::clone(&stop);
        handles.push(std::thread::spawn(
            move || -> tg::Result<(Vec<f64>, usize)> {
                let mut latencies_us = Vec::with_capacity(4_096);
                let mut violations = 0_usize;
                let mut last_seen_seq = 100_i64;
                let anchor = ((tid * 137) % active_base) as u32;
                while !stop_flag.load(Ordering::Relaxed) {
                    let t0 = Instant::now();
                    let snap = sp.load();
                    if snap.applied_seq < last_seen_seq {
                        violations += 1; // monotonic Read-Your-Writes check
                    }
                    last_seen_seq = snap.applied_seq;
                    let ctx = tg::context_subgraph_snapshot(
                        &snap,
                        &ContextSubgraphOpts {
                            anchors: vec![(anchor, 1.0)],
                            max_nodes: 16,
                            max_edges: 32,
                            max_hops: 2,
                            bridge_anchors: false,
                            ..ContextSubgraphOpts::default()
                        },
                    )?;
                    if ctx.nodes.is_empty() {
                        violations += 1;
                    }
                    latencies_us.push(t0.elapsed().as_secs_f64() * 1.0e6);
                }
                Ok((latencies_us, violations))
            },
        ));
    }

    // Writer applies 80 batches x 100 mutations = 8,000 live delta mutations while 6 readers hammer lock-free snapshots:
    let delta_batches = 80_usize;
    let batch_size = 100_usize;
    let mut write_us_sum = 0.0_f64;
    for b in 1..=delta_batches {
        let seq = 100 + b as i64;
        let mut upserts = Vec::with_capacity(batch_size);
        for k in 0..batch_size {
            let u = ((b * 97 + k * 13) % active_base) as u32;
            let v = ((b * 53 + k * 29 + 1) % active_base) as u32;
            upserts.push(DeltaEdgeRecord {
                src: u,
                dst: v,
                weight: 1.5,
                timestamp_ms: Some(1_700_000_000 + seq),
                edge_type: 2,
                edge_seq_id: seq * 1000 + k as i64,
            });
        }
        let removes: &[(u32, u32)] = if b == delta_batches {
            &[(0, 49_999)] // tombstone sparse high-ID outlier on final batch!
        } else {
            &[]
        };
        let tw = Instant::now();
        space.apply_delta(seq, &upserts, removes, &[], None)?;
        write_us_sum += tw.elapsed().as_secs_f64() * 1.0e6;
    }

    stop.store(true, Ordering::Relaxed);
    let mut all_lat = Vec::new();
    let mut total_violations = 0_usize;
    for h in handles {
        let (lat, v) = h
            .join()
            .map_err(|_| Error::Runtime("MVCC reader thread panicked".into()))??;
        all_lat.extend(lat);
        total_violations += v;
    }
    if all_lat.is_empty() {
        let t0 = Instant::now();
        let snap = space.load();
        let _ = tg::context_subgraph_snapshot(
            &snap,
            &ContextSubgraphOpts {
                anchors: vec![(0, 1.0)],
                max_nodes: 16,
                ..ContextSubgraphOpts::default()
            },
        );
        all_lat.push(t0.elapsed().as_secs_f64() * 1.0e6);
    }
    all_lat.sort_by(|a, b| a.total_cmp(b));
    let n_reads = all_lat.len();
    let p50 = all_lat[n_reads / 2];
    let p95 = all_lat[(n_reads * 95 / 100).min(n_reads - 1)];
    let p99 = all_lat[(n_reads * 99 / 100).min(n_reads - 1)];

    let nodes_before = space.load().effective_num_nodes;
    let tc = Instant::now();
    let (compacted, reindexed_holes) = space.compact(true, 0.20, 4, None, None)?;
    let compaction_ms = tc.elapsed().as_secs_f64() * 1000.0;

    Ok(MvccStressEval {
        base_nodes: 50_000,
        base_edges: base_e_count,
        delta_batches,
        total_delta_mutations: delta_batches * batch_size + 1,
        reader_threads,
        total_concurrent_reads: n_reads,
        stale_watermark_violations: total_violations,
        read_p50_us: p50,
        read_p95_us: p95,
        read_p99_us: p99,
        write_batch_avg_us: write_us_sum / (delta_batches as f64),
        compaction_ms,
        reindexed_holes,
        nodes_before_compact: nodes_before,
        nodes_after_compact: compacted.effective_num_nodes,
    })
}

fn eval_roaring_selectivity_curve() -> tg::Result<Vec<RoaringSelectivityPoint>> {
    let n = 50_000_usize;
    let mut rng = 0x70A2_19BB_u64;
    let mut edges = Vec::with_capacity(400_000);
    for _ in 0..400_000 {
        let u = (next_u64(&mut rng) as usize % n) as u32;
        let v = (next_u64(&mut rng) as usize % n) as u32;
        if u != v {
            edges.push((u, v, 1.0_f32));
        }
    }
    let g = tg::import_edges(Some(n), &edges, true)?;
    let mut points = Vec::new();

    for &pct in &[1.0_f64, 5.0, 20.0, 50.0] {
        let k = ((n as f64) * (pct / 100.0)).round() as usize;
        let step = (n / k).max(1);
        let allowed: Vec<u32> = (0..n).step_by(step).take(k).map(|x| x as u32).collect();
        let mask_bytes = tg::encode_roaring(&allowed)?;

        // Warm CSC cache once so steady-state query latency is measured cleanly:
        let _ = g.in_degree(0);
        let t0 = Instant::now();
        let pr_roar = g.pagerank_roaring(0.85, 40, 1e-6, &mask_bytes)?;
        let zero_copy_pr_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let induced = g.filter_nodes_roaring(&mask_bytes)?;
        let pr_ind = induced.pagerank_on(0.85, 40, 1e-6, Engine::Cpu)?;
        let materialized_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let gathered: Vec<f32> = allowed
            .iter()
            .map(|&u| pr_roar.scores[u as usize])
            .collect();
        let linf = max_abs_diff(&gathered, &pr_ind.scores);

        points.push(RoaringSelectivityPoint {
            selectivity_pct: pct,
            allowed_nodes: allowed.len(),
            roaring_bytes: mask_bytes.len(),
            zero_copy_pr_ms,
            materialized_induced_plus_pr_ms: materialized_ms,
            speedup_vs_materialized: materialized_ms / zero_copy_pr_ms.max(0.01),
            linf_vs_induced_exact: linf,
        });
    }
    Ok(points)
}

fn main() -> tg::Result<()> {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("tidegraph_robustness_eval_{tag}"));
    fs::create_dir_all(&tmp_dir)?;

    println!(
        "=== TideGraph v0.5.0 Adversarial Dirty-Data, Boundary & Pathological Topology Suite ==="
    );
    println!(
        "Capabilities: gpu={}, flight={}, redb={}, object_store={}",
        tg::has_gpu_backend(),
        tg::has_flight_transport(),
        tg::has_redb_backend(),
        tg::has_object_store_backend()
    );

    // Boot a live 3-worker Apache Arrow Flight distributed cluster (`tidegraphd` WorkerServer mesh)
    let mut workers: Vec<WorkerServer> = Vec::new();
    let dist_cluster = if tg::has_flight_transport() {
        for _ in 0..3 {
            workers.push(WorkerServer::spawn_with_token(
                "127.0.0.1:0",
                Engine::Cpu,
                Some("rob_eval_token".into()),
            )?);
        }
        let addrs: Vec<String> = workers.iter().map(|w| w.local_addr().to_string()).collect();
        Some(tg::connect_cluster_with_options(ClusterOptions {
            peers: addrs,
            name: Some("rob_flight_3w".into()),
            auth_token: Some("rob_eval_token".into()),
            ..ClusterOptions::default()
        })?)
    } else {
        Some(tg::register_inproc_cluster(3, Some("rob_inproc_3w"))?)
    };
    let dist_engine = dist_cluster.as_ref().map(|c| c.engine());

    // 1. Dirty Data & Numerical Poisoning Matrix
    println!("[1/4] Running dirty-data & numerical-poisoning torture matrix...");
    let dirty_data_matrix = eval_dirty_data_matrix(&tmp_dir, dist_engine.as_ref());
    for d in &dirty_data_matrix {
        println!(
            "  - [{}] {}: {} ({:.2} ms)",
            if d.passed { "PASS" } else { "FAIL" },
            d.id,
            d.detail,
            d.elapsed_ms
        );
    }

    // 2. Extreme Boundary Degeneracies across ALL operators
    println!("[2/4] Running extreme boundary degeneracies across all 26+ operators...");
    let g_empty = tg::import_edges(Some(0), &[], true)?;
    let g_single_iso = tg::import_edges(Some(1), &[], true)?;
    let g_single_loop = tg::import_edges(Some(1), &[(0, 0, 1.0)], true)?;
    let g_dust_50k = tg::import_edges(Some(50_000), &[], true)?;
    let mut k128_edges = Vec::with_capacity(128 * 127);
    for u in 0..128_u32 {
        for v in 0..128_u32 {
            if u != v {
                k128_edges.push((u, v, 1.0));
            }
        }
    }
    let g_k128 = tg::import_edges(Some(128), &k128_edges, true)?;

    let mut boundary_degeneracies = vec![
        eval_all_ops_on_boundary_graph("Empty (N=0, E=0)", &g_empty, None),
        eval_all_ops_on_boundary_graph("Singleton Isolated (N=1, E=0)", &g_single_iso, None),
        eval_all_ops_on_boundary_graph("Singleton Self-Loop (N=1, E=1)", &g_single_loop, None),
        eval_all_ops_on_boundary_graph(
            "All-Isolated Dust (N=50K, E=0, 100% Dangling)",
            &g_dust_50k,
            dist_engine.as_ref(),
        ),
        eval_all_ops_on_boundary_graph(
            "Complete Clique K_128 (Density=1.0, 341,376 Triangles)",
            &g_k128,
            dist_engine.as_ref(),
        ),
    ];

    // Explicit 1 MiB thread-stack deep chain (N = 200,000, diameter = 199,999)!
    let deep_chain_edges: Vec<(u32, u32, f32)> =
        (0..199_999_u32).map(|u| (u, u + 1, 1.0)).collect();
    let g_chain_200k = tg::import_edges(Some(200_000), &deep_chain_edges, true)?;
    let g_chain_clone = g_chain_200k.clone();
    let chain_report = std::thread::Builder::new()
        .name("strict_1mib_stack_verifier".into())
        .stack_size(1024 * 1024)
        .spawn(move || {
            eval_all_ops_on_boundary_graph(
                "Deep Linear Chain (N=200K, Diameter=199,999, 1 MiB Stack)",
                &g_chain_clone,
                None,
            )
        })
        .map_err(|e| Error::Runtime(e.to_string()))?
        .join()
        .map_err(|_| Error::Runtime("1 MiB stack thread overflowed or panicked".into()))?;
    boundary_degeneracies.push(chain_report);

    for b in &boundary_degeneracies {
        println!(
            "  - {}: {}/{} passed (panics={}, nan={}, {:.2} ms) {:?}",
            b.name,
            b.operators_passed,
            b.operators_tested,
            b.panics,
            b.nan_leaks,
            b.elapsed_ms,
            b.failures
        );
    }

    // 3. Weird & Pathological Graph Topologies Benchmark (8 distinct shapes)
    println!(
        "[3/4] Benchmarking 8 pathological / weird graph topologies across CPU, OOC, GPU & Flight..."
    );
    let mut pathological_topologies = Vec::new();

    // Shape 1: Bidirectional Black-Hole Star-50K
    let mut star_edges = Vec::with_capacity(99_998);
    for leaf in 1..50_000_u32 {
        star_edges.push((0, leaf, 1.0));
        star_edges.push((leaf, 0, 1.0));
    }
    let g_star = tg::import_edges(Some(50_000), &star_edges, true)?;
    pathological_topologies.push(bench_pathological_topology(
        "Star-50K",
        "双向星型黑洞图 (1 中心连 49,999 叶)",
        &g_star,
        &tmp_dir,
        dist_engine.as_ref(),
        true,
        |g, pr| {
            let tri = g.triangles_on(Engine::Cpu)?;
            let center_dom = pr[0] > 0.45 && tri.total_triangles == 0;
            Ok((
                center_dom,
                format!(
                    "center_PR={:.4}, triangles={} (exact 0)",
                    pr[0], tri.total_triangles
                ),
            ))
        },
    )?);

    // Shape 2: Barbell K120 - Single Bridge - K120
    let mut barbell_edges = Vec::new();
    for u in 0..120_u32 {
        for v in 0..120_u32 {
            if u != v {
                barbell_edges.push((u, v, 1.0));
            }
        }
    }
    for u in 120..240_u32 {
        for v in 120..240_u32 {
            if u != v {
                barbell_edges.push((u, v, 1.0));
            }
        }
    }
    barbell_edges.push((119, 120, 1.0));
    barbell_edges.push((120, 119, 1.0));
    let g_barbell = tg::import_edges(Some(240), &barbell_edges, true)?;
    pathological_topologies.push(bench_pathological_topology(
        "Barbell-2xK120",
        "双团单桥哑铃图 (2xK120 仅单边桥接)",
        &g_barbell,
        &tmp_dir,
        dist_engine.as_ref(),
        true,
        |g, _| {
            let bridges = g.bridges()?;
            let ap = g.articulation_points()?;
            let ug = g.to_undirected()?;
            let lei = ug.leiden(1.0)?;
            let bw = ug.betweenness_centrality(None, true)?;
            let max_bw_node = bw
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let ok = bridges.len() == 1
                && ap.len() == 2
                && lei.num_communities == 2
                && (max_bw_node == 119 || max_bw_node == 120);
            Ok((
                ok,
                format!(
                    "bridges={} (exact 1), cut_pts={} (exact 2), leiden_comm={} (Q={:.4}), top_bw_node={}",
                    bridges.len(),
                    ap.len(),
                    lei.num_communities,
                    lei.modularity,
                    max_bw_node
                ),
            ))
        },
    )?);

    // Shape 3: Pure Bipartite 20K x 20K (Period-2 Oscillation Trap)
    let mut rng = 0xB1FA_2717_u64;
    let mut bip_edges = Vec::with_capacity(200_000);
    for _ in 0..100_000 {
        let u = (next_u64(&mut rng) % 20_000) as u32;
        let v = 20_000 + (next_u64(&mut rng) % 20_000) as u32;
        bip_edges.push((u, v, 1.0));
        bip_edges.push((v, u, 1.0));
    }
    let g_bip = tg::import_edges(Some(40_000), &bip_edges, true)?;
    pathological_topologies.push(bench_pathological_topology(
        "Bipartite-20Kx20K",
        "纯奇偶二部振荡图 (20Kx20K 零奇环)",
        &g_bip,
        &tmp_dir,
        dist_engine.as_ref(),
        true,
        |g, _| {
            let tri = g.triangles_on(Engine::Cpu)?;
            let hits = g.hits_on(60, 1e-6, Engine::Cpu)?;
            let ok = tri.total_triangles == 0
                && tri.average_clustering == 0.0
                && all_finite(&hits.hubs)
                && all_finite(&hits.authorities);
            Ok((
                ok,
                format!(
                    "triangles={} (exact 0), avg_cc={:.4}",
                    tri.total_triangles, tri.average_clustering
                ),
            ))
        },
    )?);

    // Shape 4: Lollipop (K100 dense head + 10,000-hop thin tail)
    let mut lolli_edges = Vec::with_capacity(20_500);
    for u in 0..100_u32 {
        for v in 0..100_u32 {
            if u != v {
                lolli_edges.push((u, v, 1.0));
            }
        }
    }
    for u in 99..10_099_u32 {
        lolli_edges.push((u, u + 1, 1.0));
        lolli_edges.push((u + 1, u, 1.0));
    }
    let g_lolli = tg::import_edges(Some(10_100), &lolli_edges, true)?;
    pathological_topologies.push(bench_pathological_topology(
        "Lollipop-K100-10K",
        "棒棒糖极端偏斜图 (K100 稠密头 + 1 万跳细尾)",
        &g_lolli,
        &tmp_dir,
        dist_engine.as_ref(),
        true,
        |g, _| {
            let tri = g.triangles_on(Engine::Cpu)?;
            let bfs = g.bfs_on(0, Engine::Cpu)?;
            // C(100, 3) = 161,700 triangles strictly inside head; tail tip hop = 10,001!
            let ok = tri.total_triangles == 161_700 && bfs[10_099] == 10_001;
            Ok((
                ok,
                format!(
                    "triangles={} (exact 161,700), tip_hop={} (exact 10,001)",
                    tri.total_triangles, bfs[10_099]
                ),
            ))
        },
    )?);

    // Shape 5: 2D Grid Mesh 250 x 200 (N = 50,000, multi-tie shortest paths)
    let rows = 250_u32;
    let cols = 200_u32;
    let mut grid_edges = Vec::with_capacity(200_000);
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if r + 1 < rows {
                let v = (r + 1) * cols + c;
                grid_edges.push((u, v, 1.0));
                grid_edges.push((v, u, 1.0));
            }
            if c + 1 < cols {
                let v = r * cols + (c + 1);
                grid_edges.push((u, v, 1.0));
                grid_edges.push((v, u, 1.0));
            }
        }
    }
    let g_grid = tg::import_edges(Some((rows * cols) as usize), &grid_edges, true)?;
    let goal = rows * cols - 1;
    let t0 = Instant::now();
    let sssp_grid = g_grid.sssp_on(0, 1.0, Engine::Cpu)?;
    let grid_sssp_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t0 = Instant::now();
    let astar_zero = g_grid
        .astar(0, goal)?
        .ok_or_else(|| Error::Runtime("grid goal unreachable".into()))?;
    let astar_zero_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t0 = Instant::now();
    let astar_manh = g_grid
        .astar_with_heuristic_on(
            0,
            goal,
            |u| {
                let r = u / cols;
                let c = u % cols;
                ((rows - 1 - r) + (cols - 1 - c)) as f32
            },
            Engine::Cpu,
        )?
        .ok_or_else(|| Error::Runtime("grid goal unreachable".into()))?;
    let astar_manh_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let astar_grid_speedup = AstarGridEval {
        grid_dims: "250x200 (50,000 nodes)".into(),
        sssp_ms: grid_sssp_ms,
        astar_manhattan_ms: astar_manh_ms,
        astar_zero_heuristic_ms: astar_zero_ms,
        speedup_vs_sssp: grid_sssp_ms / astar_manh_ms.max(0.01),
        exact_cost_match: (sssp_grid[goal as usize] - 448.0).abs() < 1e-5
            && (astar_manh.0 - 448.0).abs() < 1e-5
            && (astar_zero.0 - 448.0).abs() < 1e-5,
    };

    pathological_topologies.push(bench_pathological_topology(
        "Grid2D-250x200",
        "高直径二维网格 (250x200 海量等长最短路)",
        &g_grid,
        &tmp_dir,
        dist_engine.as_ref(),
        true,
        |_, _| {
            Ok((
                astar_grid_speedup.exact_cost_match,
                format!(
                    "corner_dist=448.0, A*_Manhattan={:.2}ms ({:.1}x faster than SSSP)",
                    astar_grid_speedup.astar_manhattan_ms, astar_grid_speedup.speedup_vs_sssp
                ),
            ))
        },
    )?);

    // Shape 6: Disconnected Multi-Scale Archipelago + Absorbing Spider Traps (N = 50,000)
    let mut arch_edges = Vec::with_capacity(180_000);
    // Connect the 20 core hubs of the giant power-law island into a backbone ring:
    for h in 0..20_u32 {
        arch_edges.push((h, (h + 1) % 20, 1.0));
    }
    // Giant power-law island on 0..35_000:
    for u in 20..35_000_u32 {
        let hub = u % 20;
        arch_edges.push((u, hub, 1.0));
        if u % 3 == 0 {
            arch_edges.push((hub, u, 0.5));
        }
        arch_edges.push((u, 20 + ((u * 7) % 34_980), 1.0));
    }
    // 400 absorbing 3-node spider traps on 35_000..36_200 (giant island leaks into trap, trap never exits!):
    for t in 0..400_u32 {
        let b = 35_000 + t * 3;
        if t < 50 {
            arch_edges.push((t, b, 1.0)); // one-way leak into spider trap!
        }
        arch_edges.push((b, b + 1, 1.0));
        arch_edges.push((b + 1, b + 2, 1.0));
        arch_edges.push((b + 2, b, 1.0));
    }
    // 1,500 isolated 2-cycles on 36_200..39_200; remaining 39_200..50_000 (10,800 nodes) are isolated dust!
    for c in 0..1_500_u32 {
        let b = 36_200 + c * 2;
        arch_edges.push((b, b + 1, 1.0));
        arch_edges.push((b + 1, b, 1.0));
    }
    let g_arch = tg::import_edges(Some(50_000), &arch_edges, true)?;
    pathological_topologies.push(bench_pathological_topology(
        "Archipelago-50K",
        "碎片群岛+蜘蛛陷阱图 (主岛+400 吸收陷阱+1.08 万孤立点)",
        &g_arch,
        &tmp_dir,
        dist_engine.as_ref(),
        true,
        |g, pr| {
            let wcc = g.wcc_on(Engine::Cpu)?;
            let uniq_wcc: HashSet<u32> = wcc.into_iter().collect();
            // 1 giant island (with 50 attached traps) + 350 detached traps + 1,500 2-cycles + 10,800 isolated = 12,651 WCCs!
            let sum_pr: f64 = pr.iter().map(|&x| x as f64).sum();
            let ok = uniq_wcc.len() == 12_651 && (sum_pr - 1.0).abs() < 1e-4;
            Ok((
                ok,
                format!(
                    "WCC_components={} (exact 12,651), PR_mass={:.6}",
                    uniq_wcc.len(),
                    sum_pr
                ),
            ))
        },
    )?);

    // Shape 7: Nested Onion Core-Periphery (exact k-core hierarchy k = 63, 31, 15, 3, 1)
    let mut onion_edges = Vec::new();
    // Core K_64 on 0..64 -> coreness 63
    for u in 0..64_u32 {
        for v in 0..64_u32 {
            if u != v {
                onion_edges.push((u, v, 1.0));
            }
        }
    }
    // Shell 64..564: each connects to 16 core nodes -> coreness 16
    for u in 64..564_u32 {
        for c in 0..16_u32 {
            let h = (u + c) % 64;
            onion_edges.push((u, h, 1.0));
            onion_edges.push((h, u, 1.0));
        }
    }
    // Outer fringe 564..5000: each connects to 2 shell nodes -> coreness 2
    for u in 564..5_000_u32 {
        let s1 = 64 + (u % 500);
        let s2 = 64 + ((u + 17) % 500);
        onion_edges.push((u, s1, 1.0));
        onion_edges.push((s1, u, 1.0));
        onion_edges.push((u, s2, 1.0));
        onion_edges.push((s2, u, 1.0));
    }
    let g_onion = tg::import_edges(Some(5_000), &onion_edges, true)?;
    pathological_topologies.push(bench_pathological_topology(
        "OnionCore-5K",
        "洋葱多层核壳图 (精确嵌套 63-Core / 16-Core / 2-Core)",
        &g_onion,
        &tmp_dir,
        dist_engine.as_ref(),
        true,
        |g, _| {
            let kc_cpu = g.k_core_on(Engine::Cpu)?;
            let mut match_all = kc_cpu[0] == 63 && kc_cpu[100] == 16 && kc_cpu[1000] == 2;
            if tg::has_gpu_backend() {
                let kc_gpu = g.k_core_on(Engine::Gpu)?;
                match_all &= kc_cpu == kc_gpu;
            }
            if let Some(ref d_eng) = dist_engine {
                let kc_dist = g.k_core_on(d_eng.clone())?;
                match_all &= kc_cpu == kc_dist;
            }
            Ok((
                match_all,
                format!(
                    "core[0]={}, shell[100]={}, fringe[1000]={}, CPU==GPU==Dist={}",
                    kc_cpu[0], kc_cpu[100], kc_cpu[1000], match_all
                ),
            ))
        },
    )?);

    // Shape 8: Deep Linear Chain 200K (199,999 diameter stack torture)
    pathological_topologies.push(bench_pathological_topology(
        "DeepChain-200K",
        "20 万跳超长单向链 (1 MiB 线程栈深递归陷阱)",
        &g_chain_200k,
        &tmp_dir,
        dist_engine.as_ref(),
        false,
        |g, _| {
            let topo = g.toposort()?;
            let scc = g.scc()?;
            let uniq_scc: HashSet<u32> = scc.into_iter().collect();
            let ok = topo.len() == 200_000
                && topo[0] == 0
                && topo[199_999] == 199_999
                && uniq_scc.len() == 200_000;
            Ok((
                ok,
                format!(
                    "toposort_len={}, exact_200K_SCCs={}",
                    topo.len(),
                    uniq_scc.len()
                ),
            ))
        },
    )?);

    for t in &pathological_topologies {
        println!(
            "  - {} ({}): PR cpu={:.2}ms ooc={:.2}ms gpu={:?}ms dist={:?}ms | inv={} ({})",
            t.name,
            t.label_zh,
            t.pagerank_cpu_ms,
            t.pagerank_ooc_ms,
            t.pagerank_gpu_ms.map(|v| (v * 100.0).round() / 100.0),
            t.pagerank_dist_ms.map(|v| (v * 100.0).round() / 100.0),
            t.invariant_verified,
            t.invariant_note
        );
    }

    // 4. v0.5.0 Online MVCC, Anti-Hub ContextSubgraph, Temporal CausalSubgraph & Roaring Selectivity
    println!(
        "[4/4] Evaluating v0.5.0 ContextSubgraph, CausalSubgraph, SnapshotSpace MVCC & RoaringBitmap..."
    );
    let context_subgraph_eval = eval_context_subgraph_blackhole()?;
    println!(
        "  - ContextSubgraph: naive_2hop={} nodes ({:.1}% noise) vs penalized={} nodes (recall={:.1}%, noise={:.1}%, {:.2} ms)",
        context_subgraph_eval.naive_2hop_bfs_nodes,
        context_subgraph_eval.naive_2hop_hub_contamination_pct,
        context_subgraph_eval.penalized_ctx_nodes,
        context_subgraph_eval.penalized_ctx_bridge_recall_pct,
        context_subgraph_eval.penalized_ctx_hub_contamination_pct,
        context_subgraph_eval.penalized_ctx_ms
    );
    let causal_subgraph_eval = eval_causal_subgraph_adversarial()?;
    println!(
        "  - CausalSubgraph: NonDecreasing={} nodes (back_leaks={}, stale_leaks={}, equal_admitted={}, {:.2} ms) | Strict={} nodes (equal_leaks={}, {:.2} ms)",
        causal_subgraph_eval.non_decreasing_nodes,
        causal_subgraph_eval.non_decreasing_backward_leaks,
        causal_subgraph_eval.non_decreasing_stale_leaks,
        causal_subgraph_eval.non_decreasing_equal_ts_admitted,
        causal_subgraph_eval.non_decreasing_ms,
        causal_subgraph_eval.strictly_increasing_nodes,
        causal_subgraph_eval.strictly_increasing_equal_ts_leaks,
        causal_subgraph_eval.strictly_increasing_ms
    );
    let mvcc_stress_eval = eval_mvcc_concurrent_stress(&tmp_dir)?;
    println!(
        "  - SnapshotSpace MVCC: {} concurrent reads (p50={:.1}us, p99={:.1}us, violations={}), compact={:.2}ms (holes_reclaimed={}, {} -> {} nodes)",
        mvcc_stress_eval.total_concurrent_reads,
        mvcc_stress_eval.read_p50_us,
        mvcc_stress_eval.read_p99_us,
        mvcc_stress_eval.stale_watermark_violations,
        mvcc_stress_eval.compaction_ms,
        mvcc_stress_eval.reindexed_holes,
        mvcc_stress_eval.nodes_before_compact,
        mvcc_stress_eval.nodes_after_compact
    );
    let roaring_selectivity_curve = eval_roaring_selectivity_curve()?;
    for r in &roaring_selectivity_curve {
        println!(
            "  - Roaring {:.0}% ({} nodes, {} B): zero-copy={:.2}ms vs materialized={:.2}ms ({:.2}x, Linf={:.2e})",
            r.selectivity_pct,
            r.allowed_nodes,
            r.roaring_bytes,
            r.zero_copy_pr_ms,
            r.materialized_induced_plus_pr_ms,
            r.speedup_vs_materialized,
            r.linf_vs_induced_exact
        );
    }

    for w in &mut workers {
        w.shutdown();
    }
    let _ = fs::remove_dir_all(&tmp_dir);

    let boundary_ops_tested: usize = boundary_degeneracies
        .iter()
        .map(|b| b.operators_tested)
        .sum();
    let boundary_ops_passed: usize = boundary_degeneracies
        .iter()
        .map(|b| b.operators_passed)
        .sum();
    let dirty_passed = dirty_data_matrix.iter().filter(|d| d.passed).count();
    let topo_passed = pathological_topologies
        .iter()
        .filter(|t| t.invariant_verified)
        .count();
    let v050_checks_total = 4_usize;
    let v050_checks_passed =
        usize::from(context_subgraph_eval.penalized_ctx_bridge_recall_pct >= 85.0)
            + usize::from(
                causal_subgraph_eval.non_decreasing_backward_leaks == 0
                    && causal_subgraph_eval.non_decreasing_stale_leaks == 0
                    && causal_subgraph_eval.strictly_increasing_equal_ts_leaks == 0,
            )
            + usize::from(
                mvcc_stress_eval.stale_watermark_violations == 0
                    && mvcc_stress_eval.reindexed_holes,
            )
            + usize::from(
                roaring_selectivity_curve
                    .iter()
                    .all(|r| r.linf_vs_induced_exact < 1e-4),
            );

    let total_cases_executed = dirty_data_matrix.len()
        + boundary_ops_tested
        + pathological_topologies.len()
        + v050_checks_total;
    let total_cases_passed = dirty_passed + boundary_ops_passed + topo_passed + v050_checks_passed;
    let total_panics = dirty_data_matrix.iter().filter(|d| d.panicked).count()
        + boundary_degeneracies
            .iter()
            .map(|b| b.panics)
            .sum::<usize>();
    let total_nan_leaks = dirty_data_matrix
        .iter()
        .filter(|d| d.nan_or_inf_leaked)
        .count()
        + boundary_degeneracies
            .iter()
            .map(|b| b.nan_leaks)
            .sum::<usize>();

    let report = RobustnessReport {
        version: tg::VERSION.into(),
        has_gpu: tg::has_gpu_backend(),
        has_flight: tg::has_flight_transport(),
        has_redb: tg::has_redb_backend(),
        has_object_store: tg::has_object_store_backend(),
        total_cases_executed,
        total_cases_passed,
        total_panics,
        total_nan_leaks,
        dirty_data_matrix,
        boundary_degeneracies,
        pathological_topologies,
        astar_grid_speedup,
        context_subgraph_eval,
        causal_subgraph_eval,
        mvcc_stress_eval,
        roaring_selectivity_curve,
    };

    let out_dir = std::path::Path::new("benchmarks/results");
    fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join("latest_robustness_results.json");
    let writer = BufWriter::new(File::create(&out_path)?);
    serde_json::to_writer_pretty(writer, &report)
        .map_err(|e| Error::Runtime(format!("JSON write failed: {e}")))?;

    println!(
        "\n=== Summary: {}/{} passed | panics={} | nan_leaks={} -> {} ===",
        total_cases_passed,
        total_cases_executed,
        total_panics,
        total_nan_leaks,
        out_path.display()
    );
    Ok(())
}
