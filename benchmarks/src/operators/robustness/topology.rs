//! Extreme boundary degeneracies (empty, dust, clique, 1 MiB stack chain) and 8 pathological shapes.

use crate::datasets::{
    build_archipelago_50k, build_barbell_2xk120, build_bipartite_20kx20k, build_grid_2d,
    build_lollipop_k100_10k, build_onion_core_5k, build_star_50k,
};
use crate::metrics::{all_finite, max_abs_diff};
use serde::Serialize;
use std::collections::HashSet;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::Instant;
use tidegraph::{self as tg, CausalSubgraphOpts, ContextSubgraphOpts, Engine, Error, Graph};

#[derive(Serialize)]
pub struct BoundaryGraphReport {
    pub name: String,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub operators_tested: usize,
    pub operators_passed: usize,
    pub panics: usize,
    pub nan_leaks: usize,
    pub elapsed_ms: f64,
    pub highlights: String,
    pub failures: Vec<String>,
}

#[derive(Serialize)]
pub struct TopologyBenchReport {
    pub name: String,
    pub label_zh: String,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub max_degree: u32,
    pub avg_degree: f64,
    pub pagerank_cpu_ms: f64,
    pub pagerank_ooc_ms: f64,
    pub pagerank_gpu_ms: Option<f64>,
    pub pagerank_dist_ms: Option<f64>,
    pub bfs_cpu_ms: f64,
    pub sssp_cpu_ms: f64,
    pub wcc_cpu_ms: f64,
    pub scc_cpu_ms: f64,
    pub leiden_cpu_ms: Option<f64>,
    pub triangles_cpu_ms: Option<f64>,
    pub kcore_cpu_ms: f64,
    pub pr_mass_sum: f64,
    pub pr_cpu_vs_ooc_linf: f64,
    pub pr_cpu_vs_gpu_linf: Option<f64>,
    pub pr_cpu_vs_dist_linf: Option<f64>,
    pub invariant_verified: bool,
    pub invariant_note: String,
}

#[derive(Serialize)]
pub struct AstarGridEval {
    pub grid_dims: String,
    pub sssp_ms: f64,
    pub astar_manhattan_ms: f64,
    pub astar_zero_heuristic_ms: f64,
    pub speedup_vs_sssp: f64,
    pub exact_cost_match: bool,
}

pub fn eval_all_ops_on_boundary_graph(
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

pub fn bench_pathological_topology(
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

pub fn run_boundary_and_pathological_suites(
    tmp_dir: &Path,
    dist_engine: Option<Engine>,
) -> tg::Result<(
    Vec<BoundaryGraphReport>,
    Vec<TopologyBenchReport>,
    AstarGridEval,
)> {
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
    let g_star = build_star_50k()?;
    pathological_topologies.push(bench_pathological_topology(
        "Star-50K",
        "双向星型黑洞图 (1 中心连 49,999 叶)",
        &g_star,
        tmp_dir,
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
    let g_barbell = build_barbell_2xk120()?;
    pathological_topologies.push(bench_pathological_topology(
        "Barbell-2xK120",
        "双团单桥哑铃图 (2xK120 仅单边桥接)",
        &g_barbell,
        tmp_dir,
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
    let g_bip = build_bipartite_20kx20k()?;
    pathological_topologies.push(bench_pathological_topology(
        "Bipartite-20Kx20K",
        "纯奇偶二部振荡图 (20Kx20K 零奇环)",
        &g_bip,
        tmp_dir,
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
    let g_lolli = build_lollipop_k100_10k()?;
    pathological_topologies.push(bench_pathological_topology(
        "Lollipop-K100-10K",
        "棒棒糖极端偏斜图 (K100 稠密头 + 1 万跳细尾)",
        &g_lolli,
        tmp_dir,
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
    let g_grid = build_grid_2d(rows, cols)?;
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
        tmp_dir,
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
    let g_arch = build_archipelago_50k()?;
    pathological_topologies.push(bench_pathological_topology(
        "Archipelago-50K",
        "碎片群岛+蜘蛛陷阱图 (主岛+400 吸收陷阱+1.08 万孤立点)",
        &g_arch,
        tmp_dir,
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
    let g_onion = build_onion_core_5k()?;
    pathological_topologies.push(bench_pathological_topology(
        "OnionCore-5K",
        "洋葱多层核壳图 (精确嵌套 63-Core / 16-Core / 2-Core)",
        &g_onion,
        tmp_dir,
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
        tmp_dir,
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

    Ok((
        boundary_degeneracies,
        pathological_topologies,
        astar_grid_speedup,
    ))
}
