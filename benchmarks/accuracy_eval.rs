//! Comprehensive cross-library ground-truth & multi-backend numerical accuracy runner
//! for TideGraph v0.4.0 (`cargo run --manifest-path benchmarks/Cargo.toml --release --locked --example accuracy_eval --features gpu`).
//!
//! Exports deterministic benchmark graphs, sparse power-law feature datasets, dense vectors,
//! and planted-partition SBM graphs alongside TideGraph outputs across all three execution tracks:
//! 1. CPU Track (`CpuSimd`, `CpuRoaring`, `import_graphar` (lazy)/`import_ipc` (lazy) Out-of-Core),
//! 2. GPU Track (`wgpu` persistent VRAM + Out-of-Core `*_ooc_gpu_wgpu` across all 10 GPU ops),
//! 3. Distributed Track (3-worker `tidegraphd` `Apache Arrow Flight` `DoExchange` cluster across all 17 distributed ops,
//!    including direct worker `GraphAr` loading and superstep checkpoint interruption/resume).

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::time::Instant;

type EdgeList = Vec<(u32, u32, f32)>;
type AstarQuerySample = (u32, u32, Option<(f32, Vec<u32>)>);

use serde::Serialize;
use tidegraph::{
    self as tg, BuildOpts, ClusterOptions, CsrGraph, Engine, Error, FeatureSet, QualityObjective,
    Result, WorkerServer,
};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Serialize)]
struct CsrDump {
    num_nodes: usize,
    directed: bool,
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

impl CsrDump {
    fn from_csr(csr: &CsrGraph) -> Self {
        Self {
            num_nodes: csr.num_nodes,
            directed: csr.directed,
            indptr: csr.indptr.clone(),
            indices: csr.indices.clone(),
            weights: csr.weights.clone(),
        }
    }
}

#[derive(Serialize)]
struct SpectralSuiteDump {
    edges: Vec<(u32, u32, f32)>,
    num_nodes: usize,
    ppr_seeds: Vec<u32>,
    // CPU & Out-of-Core CPU
    deg_unweighted_cpu: Vec<f32>,
    deg_weighted_cpu: Vec<f32>,
    deg_unweighted_ooc: Vec<f32>,
    pagerank_cpu: Vec<f32>,
    pagerank_ooc: Vec<f32>,
    ppr_cpu: Vec<f32>,
    ppr_ooc: Vec<f32>,
    eigenvector_cpu: Vec<f32>,
    eigenvector_ooc: Vec<f32>,
    katz_cpu: Vec<f32>,
    katz_ooc: Vec<f32>,
    hits_hubs_cpu: Vec<f32>,
    hits_auth_cpu: Vec<f32>,
    hits_hubs_ooc: Vec<f32>,
    hits_auth_ooc: Vec<f32>,
    // GPU Track (InMemory VRAM & Out-of-Core Streaming GPU)
    pagerank_gpu: Option<Vec<f32>>,
    pagerank_gpu_ooc: Option<Vec<f32>>,
    ppr_gpu: Option<Vec<f32>>,
    ppr_gpu_ooc: Option<Vec<f32>>,
    eigenvector_gpu: Option<Vec<f32>>,
    eigenvector_gpu_ooc: Option<Vec<f32>>,
    katz_gpu: Option<Vec<f32>>,
    katz_gpu_ooc: Option<Vec<f32>>,
    hits_hubs_gpu: Option<Vec<f32>>,
    hits_auth_gpu: Option<Vec<f32>>,
    hits_hubs_gpu_ooc: Option<Vec<f32>>,
    hits_auth_gpu_ooc: Option<Vec<f32>>,
    // Distributed Track (3-worker TCP `tidegraphd` InMemory, Direct GraphAr, & Checkpoint Resume)
    deg_unweighted_dist: Vec<f32>,
    deg_weighted_dist: Vec<f32>,
    pagerank_dist: Vec<f32>,
    pagerank_dist_graphar: Vec<f32>,
    pagerank_dist_ckpt_resumed: Vec<f32>,
    ppr_dist: Vec<f32>,
    eigenvector_dist: Vec<f32>,
    katz_dist: Vec<f32>,
    hits_hubs_dist: Vec<f32>,
    hits_auth_dist: Vec<f32>,
    // Undirected graph exact Brandes, Closeness, Harmonic
    undir_edges: Vec<(u32, u32, f32)>,
    betweenness_exact_cpu: Vec<f32>,
    closeness_exact_cpu: Vec<f32>,
    harmonic_exact_cpu: Vec<f32>,
    // Sampled Brandes convergence curve (`k_samples` -> `(elapsed_ms, scores)`)
    sampled_brandes: Vec<SampledBrandesPoint>,
}

#[derive(Serialize)]
struct SampledBrandesPoint {
    k_samples: usize,
    elapsed_ms: f64,
    scores: Vec<f32>,
}

#[derive(Serialize)]
struct CombinatorialSuiteDump {
    num_nodes: usize,
    undir_edges: Vec<(u32, u32, f32)>,
    dir_edges: Vec<(u32, u32, f32)>,
    dag_edges: Vec<(u32, u32, f32)>,
    bfs_cpu: tg::ResultBuffer<u32>,
    bfs_ooc: tg::ResultBuffer<u32>,
    bfs_gpu: Option<tg::ResultBuffer<u32>>,
    bfs_gpu_ooc: Option<tg::ResultBuffer<u32>>,
    bfs_dist: tg::ResultBuffer<u32>,
    bfs_dist_graphar: tg::ResultBuffer<u32>,
    sssp_dijkstra_cpu: tg::ResultBuffer<f32>,
    sssp_deltas: Vec<(f32, tg::ResultBuffer<f32>)>,
    sssp_ooc: tg::ResultBuffer<f32>,
    sssp_gpu: Option<tg::ResultBuffer<f32>>,
    sssp_gpu_ooc: Option<tg::ResultBuffer<f32>>,
    sssp_dist: tg::ResultBuffer<f32>,
    sssp_dist_graphar: tg::ResultBuffer<f32>,
    astar_queries: Vec<AstarQuerySample>,
    wcc_cpu: tg::ResultBuffer<u32>,
    wcc_ooc_graphar: tg::ResultBuffer<u32>,
    wcc_ooc_ipc: tg::ResultBuffer<u32>,
    wcc_gpu: Option<tg::ResultBuffer<u32>>,
    wcc_gpu_ooc: Option<tg::ResultBuffer<u32>>,
    wcc_dist: tg::ResultBuffer<u32>,
    wcc_dist_graphar: tg::ResultBuffer<u32>,
    scc_cpu: tg::ResultBuffer<u32>,
    toposort_cpu: tg::ResultBuffer<u32>,
    mst_edges_cpu: Vec<(u32, u32, f32)>,
    articulation_points_cpu: Vec<u32>,
    bridges_cpu: Vec<(u32, u32)>,
    k_core_cpu: Vec<u32>,
    k_core_dist: Vec<u32>,
    k_core_dist_graphar: Vec<u32>,
    lpa_labels_cpu: Vec<u32>,
    lpa_modularity_cpu: f64,
    lpa_labels_dist: Vec<u32>,
    lpa_modularity_dist: f64,
    total_triangles_cpu: u64,
    total_triangles_gpu: Option<u64>,
    total_triangles_dist: u64,
    per_node_triangles_cpu: tg::ResultBuffer<u64>,
    per_node_triangles_dist: tg::ResultBuffer<u64>,
    local_clustering_cpu: tg::ResultBuffer<f32>,
    local_clustering_dist: tg::ResultBuffer<f32>,
    average_clustering_cpu: f64,
    average_clustering_dist: f64,
    transitivity_cpu: f64,
    transitivity_dist: f64,
    subgraph_2hop_mem: CsrDump,
    subgraph_2hop_ooc: CsrDump,
}

#[derive(Serialize)]
struct SimilaritySuiteDump {
    num_nodes: usize,
    num_features: usize,
    feature_indptr: Vec<i64>,
    feature_indices: Vec<u32>,
    idf_weights: Vec<f32>,
    node_weight_sums: Vec<f32>,
    top_k: usize,
    threshold_tau: f32,
    jaccard_simd_ms: f64,
    jaccard_simd: CsrDump,
    jaccard_roaring: CsrDump,
    jaccard_ooc: CsrDump,
    jaccard_ring3: CsrDump,
    ring3_transmitted_bytes: u64,
    implicit_ppr_seeds: Vec<u32>,
    implicit_ppr_nodes: Vec<f32>,
    implicit_ppr_entities: Vec<f32>,
    implicit_ppr_nodes_dist: Vec<f32>,
    implicit_ppr_entities_dist: Vec<f32>,
    minhash_dist_tau035: CsrDump,
    // MinHash vs Exact Jaccard across thresholds
    minhash_curves: Vec<MinHashThresholdPoint>,
    // Dense Cosine KNN
    vec_num_nodes: usize,
    vec_dim: usize,
    vec_flat_normed: Vec<f32>,
    cosine_top_k: usize,
    cosine_tau: f32,
    cosine_single_tile: CsrDump,
    cosine_prime_multitile: CsrDump,
    cosine_gpu: Option<CsrDump>,
    cosine_dist: CsrDump,
}

#[derive(Serialize)]
struct MinHashThresholdPoint {
    threshold_tau: f32,
    exact_ms: f64,
    minhash_cpu_ms: f64,
    minhash_gpu_ms: Option<f64>,
    exact_csr: CsrDump,
    minhash_cpu_csr: CsrDump,
    minhash_gpu_csr: Option<CsrDump>,
}

#[derive(Serialize)]
struct SbmTrialDump {
    mu: f32,
    num_nodes: usize,
    num_edges_undirected: usize,
    ground_truth: Vec<u32>,
    edges: Vec<(u32, u32, f32)>,
    tg_leiden_mod_labels: Vec<u32>,
    tg_leiden_mod_q: f64,
    tg_leiden_mod_ms: f64,
    tg_leiden_cpm_labels: Vec<u32>,
    tg_louvain_labels: Vec<u32>,
    tg_louvain_q: f64,
    tg_lpa_labels: Vec<u32>,
}

#[derive(Serialize)]
struct FullRustAccuracyPayload {
    gpu_available: bool,
    spectral: SpectralSuiteDump,
    combinatorial: CombinatorialSuiteDump,
    similarity: SimilaritySuiteDump,
    sbm_trials: Vec<SbmTrialDump>,
}

/// Generate a Barabasi-Albert preferential-attachment graph (`num_nodes`, `m_attach`) with ~4% dangling sinks.
fn build_scale_free_edges(
    num_nodes: usize,
    m_attach: usize,
    seed: u64,
    inject_dangling: bool,
) -> Vec<(u32, u32, f32)> {
    let mut rng = seed;
    let init_k = m_attach + 1;
    let mut edges = Vec::with_capacity(num_nodes * m_attach);
    let mut pool = Vec::with_capacity(num_nodes * m_attach * 2 + 64);

    for u in 0..init_k.min(num_nodes) {
        for v in (u + 1)..init_k.min(num_nodes) {
            let w = 0.25 + ((next_u64(&mut rng) % 1750) as f32) * 0.001;
            edges.push((u as u32, v as u32, w));
            pool.push(u as u32);
            pool.push(v as u32);
        }
    }

    let mut chosen = Vec::with_capacity(m_attach);
    for u in init_k..num_nodes {
        chosen.clear();
        let pool_len = pool.len();
        let mut tries = 0_usize;
        while chosen.len() < m_attach && tries < m_attach * 20 {
            tries += 1;
            let dst = if pool_len > 0 && (next_u64(&mut rng) % 100) < 86 {
                pool[(next_u64(&mut rng) as usize) % pool_len]
            } else {
                ((next_u64(&mut rng) as usize) % u) as u32
            };
            if dst != (u as u32) && !chosen.contains(&dst) {
                chosen.push(dst);
            }
        }
        chosen.sort_unstable();
        let is_dangling = inject_dangling && (u % 23 == 0);
        for &dst in &chosen {
            let w = 0.25 + ((next_u64(&mut rng) % 1750) as f32) * 0.001;
            let (s, d) = if is_dangling {
                // Incoming only -> vertex `u` becomes a true dangling out-degree-0 sink!
                (dst, u as u32)
            } else if (next_u64(&mut rng) % 100) < 72 {
                (u as u32, dst)
            } else {
                (dst, u as u32)
            };
            edges.push((s, d, w));
            pool.push(s);
            pool.push(d);
        }
    }
    edges
}

/// Generate a rich multi-component + bridge + barbell topology (`num_nodes = 3,200`) for exact
/// articulation-point, bridge, WCC, SCC, BFS, SSSP, MST, K-Core, and Triangle verification.
fn build_combinatorial_edges(num_nodes: usize, seed: u64) -> (EdgeList, EdgeList, EdgeList) {
    let mut rng = seed;
    let main_n = num_nodes - 120;
    let mut undir_set = std::collections::BTreeMap::<(u32, u32), f32>::new();

    // Giant component with scale-free core + attached tree/bridge appendages so bridges & cut-vertices are non-trivial:
    let core_n = main_n - 200;
    for &(u, v, w) in &build_scale_free_edges(core_n, 4, seed ^ 0x1111, false) {
        let a = u.min(v);
        let b = u.max(v);
        if a != b {
            undir_set.entry((a, b)).or_insert(w);
        }
    }
    // Attach 100 2-node bridge pendants (`core -> p1 -> p2`) creating exact known bridges & articulation points:
    for k in 0..100_usize {
        let anchor = ((k * 19) % core_n) as u32;
        let p1 = (core_n + 2 * k) as u32;
        let p2 = (core_n + 2 * k + 1) as u32;
        undir_set.insert((anchor.min(p1), anchor.max(p1)), 0.65);
        undir_set.insert((p1, p2), 0.85);
    }
    // Add 4 disconnected smaller components of 30 nodes each (`main_n .. num_nodes`):
    for comp in 0..4_usize {
        let base = main_n + comp * 30;
        for local in 0..29_usize {
            let u = (base + local) as u32;
            let v = (base + local + 1) as u32;
            undir_set.insert((u, v), 0.5 + (local as f32) * 0.02);
            if local + 2 < 30 && local % 3 == 0 {
                undir_set.insert((u, (base + local + 2) as u32), 0.9);
            }
        }
    }

    let undir_edges: Vec<(u32, u32, f32)> =
        undir_set.into_iter().map(|((u, v), w)| (u, v, w)).collect();

    // Directed graph with multiple non-trivial SCCs, cycles, and isolated components:
    let mut dir_set = std::collections::BTreeMap::<(u32, u32), f32>::new();
    for &(u, v, w) in &build_scale_free_edges(main_n, 4, seed ^ 0x2222, true) {
        if u != v {
            dir_set.entry((u, v)).or_insert(w);
        }
    }
    for comp in 0..4_usize {
        let base = (main_n + comp * 30) as u32;
        for k in 0..30_u32 {
            dir_set.insert((base + k, base + ((k + 1) % 30)), 1.0);
        }
    }
    let dir_edges: Vec<(u32, u32, f32)> =
        dir_set.into_iter().map(|((u, v), w)| (u, v, w)).collect();

    // Strict DAG (`u < v`) across `num_nodes`:
    let mut dag_set = std::collections::BTreeMap::<(u32, u32), f32>::new();
    for u in 0..num_nodes {
        let deg = 2 + (next_u64(&mut rng) % 4) as usize;
        for _ in 0..deg {
            if u + 1 < num_nodes {
                let span = 1 + ((next_u64(&mut rng) as usize) % (num_nodes - u - 1).clamp(1, 128));
                let v = (u + span).min(num_nodes - 1);
                if u < v {
                    dag_set.insert((u as u32, v as u32), 1.0);
                }
            }
        }
    }
    let dag_edges: Vec<(u32, u32, f32)> =
        dag_set.into_iter().map(|((u, v), w)| (u, v, w)).collect();

    (undir_edges, dir_edges, dag_edges)
}

fn build_powerlaw_features(num_nodes: usize, seed: u64) -> Result<FeatureSet> {
    let mut rng = seed;
    let mut node_names = Vec::with_capacity(num_nodes);
    let mut feature_sets = Vec::with_capacity(num_nodes);
    let num_clusters = 24_usize;

    for i in 0..num_nodes {
        node_names.push(format!("N{:06}", i));
        let mut feats = Vec::with_capacity(18);

        // 80% super-hub skew across 5 global stop-word-like hubs:
        for h in 0..5_u32 {
            if (next_u64(&mut rng) % 100) < 80 {
                feats.push(format!("HUB_{}", h));
            }
        }
        // Cluster-coherent medium-rarity markers:
        let cid = i % num_clusters;
        for m in 0..6_u32 {
            if (next_u64(&mut rng) % 100) < 78 {
                feats.push(format!("CL_{}_{}", cid, m));
            }
        }
        // Long-tail rare markers (`600` distinct entities):
        let tail_cnt = 3 + (next_u64(&mut rng) % 5) as usize;
        for _ in 0..tail_cnt {
            let tid = next_u64(&mut rng) % 600;
            feats.push(format!("RARE_{:04}", tid));
        }
        feature_sets.push(feats);
    }

    tg::encode_features_slice(&node_names, &feature_sets, true)
}

/// Generate a planted-partition Stochastic Block Model (SBM) with 8 uneven communities (`N = 1,000`),
/// average degree ~16, and tunable inter-community mixing parameter `mu` in `[0.05, 0.45]`.
fn build_sbm_trial(mu: f32, seed: u64) -> Result<SbmTrialDump> {
    let sizes = [80_usize, 95, 110, 120, 130, 140, 155, 170];
    let num_nodes: usize = sizes.iter().sum();
    let mut ground_truth = Vec::with_capacity(num_nodes);
    let mut ranges = Vec::with_capacity(sizes.len());
    let mut cursor = 0_usize;
    for (cid, &sz) in sizes.iter().enumerate() {
        ranges.push((cursor, cursor + sz));
        for _ in 0..sz {
            ground_truth.push(cid as u32);
        }
        cursor += sz;
    }

    let avg_deg = 16.0_f64;
    let mut rng = seed;
    let mut edge_map = std::collections::BTreeMap::<(u32, u32), f32>::new();

    for u in 0..num_nodes {
        let cu = ground_truth[u] as usize;
        let sz_u = sizes[cu] as f64;
        let p_in = ((1.0 - mu as f64) * avg_deg / (sz_u - 1.0)).min(0.95);
        let p_out = ((mu as f64) * avg_deg / ((num_nodes - sizes[cu]) as f64)).min(0.95);

        for (v, &gt_v) in ground_truth.iter().enumerate().take(num_nodes).skip(u + 1) {
            let same = gt_v as usize == cu;
            let prob = if same { p_in } else { p_out };
            let draw = (next_u64(&mut rng) as f64) / (u64::MAX as f64);
            if draw < prob {
                let w = if same {
                    0.85 + ((next_u64(&mut rng) % 300) as f32) * 0.001
                } else {
                    0.65 + ((next_u64(&mut rng) % 300) as f32) * 0.001
                };
                edge_map.insert((u as u32, v as u32), w);
            }
        }
    }

    let edges: Vec<(u32, u32, f32)> = edge_map.into_iter().map(|((u, v), w)| (u, v, w)).collect();
    let g = tg::import_edges(Some(num_nodes), &edges, false)?;

    let t0 = Instant::now();
    let leiden_mod = g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    let leiden_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let leiden_cpm = g.leiden_on(0.04, QualityObjective::Cpm, Engine::Cpu)?;
    let louvain = g.louvain_on(1.0, Engine::Cpu)?;
    let lpa = g.lpa_on(40, Engine::Cpu)?;

    Ok(SbmTrialDump {
        mu,
        num_nodes,
        num_edges_undirected: edges.len(),
        ground_truth,
        edges,
        tg_leiden_mod_labels: leiden_mod.labels,
        tg_leiden_mod_q: leiden_mod.modularity,
        tg_leiden_mod_ms: leiden_ms,
        tg_leiden_cpm_labels: leiden_cpm.labels,
        tg_louvain_labels: louvain.labels,
        tg_louvain_q: louvain.modularity,
        tg_lpa_labels: lpa.labels,
    })
}

fn run_three_node_ring_jaccard(
    features: &FeatureSet,
    top_k: usize,
    tau: f32,
) -> Result<(CsrGraph, u64)> {
    let mut workers: Vec<WorkerServer> = (0..3)
        .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Cpu))
        .collect::<Result<Vec<_>>>()?;
    let peer_addrs: Vec<String> = workers.iter().map(|w| w.local_addr().to_string()).collect();

    let cluster = tg::connect_cluster(peer_addrs, Some("acc_eval_dist"))?;
    let built = features.build_jaccard_on(&BuildOpts::new(top_k, tau), cluster.engine())?;
    let total_tx = cluster.stats().tx_bytes;
    cluster.unregister();
    let csr = built.as_csr()?.clone();

    for w in &mut workers {
        w.shutdown();
    }
    Ok((csr, total_tx))
}

fn main() -> Result<()> {
    let out_dir = Path::new("benchmarks/results/_acc_workspace");
    if out_dir.exists() {
        fs::remove_dir_all(out_dir)?;
    }
    fs::create_dir_all(out_dir)?;

    let gpu_ok = tg::has_gpu_backend();
    println!(
        "[accuracy_eval.rs] Physical GPU backend detected: {}",
        gpu_ok
    );

    // Spawn 3 real token-authenticated Arrow Flight `WorkerServer` instances
    // shared across all 4 accuracy suites to verify all 17 distributed operators:
    let mut dist_workers: Vec<WorkerServer> = (0..3)
        .map(|_| {
            WorkerServer::spawn_with_token(
                "127.0.0.1:0",
                Engine::Cpu,
                Some("acc-eval-secret-v03".into()),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let dist_addrs: Vec<String> = dist_workers
        .iter()
        .map(|w| w.local_addr().to_string())
        .collect();
    let dist_cluster = tg::connect_cluster_with_options(ClusterOptions {
        peers: dist_addrs.clone(),
        name: Some("acc_dist_tcp3".into()),
        auth_token: Some("acc-eval-secret-v03".into()),
        ..ClusterOptions::default()
    })?;
    dist_cluster.ping_all()?;
    let dist_eng = dist_cluster.engine();

    let ckpt_dir = out_dir.join("dist_pull_ckpts");
    let ckpt_cluster = tg::connect_cluster_with_options(ClusterOptions {
        peers: dist_addrs,
        name: Some("acc_dist_ckpt3".into()),
        auth_token: Some("acc-eval-secret-v03".into()),
        checkpoint_dir: Some(ckpt_dir),
        shared_root: None,
        checkpoint_interval: 3,
    })?;
    ckpt_cluster.ping_all()?;

    // ========================================================================
    // 1. SPECTRAL & CENTRALITY SUITE (`N = 2,000` Directed + Undirected)
    // ========================================================================
    println!("[accuracy_eval.rs] 1/4 Running Spectral & 7-Centrality suite (N = 2,000)...");
    let n_spec = 2_000_usize;
    let spec_edges = build_scale_free_edges(n_spec, 8, 0x2026_1211_A001, true);
    let g_spec_dir = tg::import_edges(Some(n_spec), &spec_edges, true)?;
    let spec_gar_dir = out_dir.join("spec_dir.graphar");
    g_spec_dir.export_graphar(&spec_gar_dir, 450)?;
    let g_spec_ooc = tg::import_graphar(&spec_gar_dir, tg::LoadMode::Lazy)?;

    let ppr_seeds = vec![0_u32, 7, 42, 128];
    let deg_unweighted_cpu = g_spec_dir.degree_centrality_on(false, Engine::Cpu)?;
    let deg_weighted_cpu = g_spec_dir.degree_centrality_on(true, Engine::Cpu)?;
    let deg_unweighted_ooc = g_spec_ooc.degree_centrality_on(false, Engine::Cpu)?;
    let deg_unweighted_dist = g_spec_dir.degree_centrality_on(false, dist_eng.clone())?;
    let deg_weighted_dist = g_spec_dir.degree_centrality_on(true, dist_eng.clone())?;

    let pagerank_cpu = g_spec_dir
        .pagerank_on(0.85, 200, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let pagerank_ooc = g_spec_ooc
        .pagerank_on(0.85, 200, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let (pagerank_gpu, pagerank_gpu_ooc) = if gpu_ok {
        (
            Some(
                g_spec_dir
                    .pagerank_on(0.85, 200, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
            Some(
                g_spec_ooc
                    .pagerank_on(0.85, 200, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
        )
    } else {
        (None, None)
    };
    let pagerank_dist = g_spec_dir
        .pagerank_on(0.85, 200, 1e-8, dist_eng.clone())?
        .scores
        .into_vec();
    let pagerank_dist_graphar = g_spec_ooc
        .pagerank_on(0.85, 200, 1e-8, dist_eng.clone())?
        .scores
        .into_vec();
    // Interrupt after 3 supersteps (`tol = 0.0` leaves checkpoint file), then resume to convergence (`tol = 1e-8`):
    let _ = g_spec_ooc.pagerank_on(0.85, 3, 0.0, ckpt_cluster.engine())?;
    let pagerank_dist_ckpt_resumed = g_spec_ooc
        .pagerank_on(0.85, 200, 1e-8, ckpt_cluster.engine())?
        .scores
        .into_vec();

    let ppr_cpu = g_spec_dir
        .ppr_on(&ppr_seeds, 0.85, 200, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let ppr_ooc = g_spec_ooc
        .ppr_on(&ppr_seeds, 0.85, 200, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let (ppr_gpu, ppr_gpu_ooc) = if gpu_ok {
        (
            Some(
                g_spec_dir
                    .ppr_on(&ppr_seeds, 0.85, 200, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
            Some(
                g_spec_ooc
                    .ppr_on(&ppr_seeds, 0.85, 200, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
        )
    } else {
        (None, None)
    };
    let ppr_dist = g_spec_dir
        .ppr_on(&ppr_seeds, 0.85, 200, 1e-8, dist_eng.clone())?
        .scores
        .into_vec();

    let eigenvector_cpu = g_spec_dir
        .eigenvector_centrality_on(300, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let eigenvector_ooc = g_spec_ooc
        .eigenvector_centrality_on(300, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let (eigenvector_gpu, eigenvector_gpu_ooc) = if gpu_ok {
        (
            Some(
                g_spec_dir
                    .eigenvector_centrality_on(300, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
            Some(
                g_spec_ooc
                    .eigenvector_centrality_on(300, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
        )
    } else {
        (None, None)
    };
    let eigenvector_dist = g_spec_dir
        .eigenvector_centrality_on(300, 1e-8, dist_eng.clone())?
        .scores
        .into_vec();

    // Choose safe attenuation alpha = 0.015 (well below 1 / lambda_max) so Katz series converges tightly:
    let katz_cpu = g_spec_dir
        .katz_centrality_on(0.015, 1.0, 250, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let katz_ooc = g_spec_ooc
        .katz_centrality_on(0.015, 1.0, 250, 1e-8, Engine::Cpu)?
        .scores
        .into_vec();
    let (katz_gpu, katz_gpu_ooc) = if gpu_ok {
        (
            Some(
                g_spec_dir
                    .katz_centrality_on(0.015, 1.0, 250, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
            Some(
                g_spec_ooc
                    .katz_centrality_on(0.015, 1.0, 250, 1e-8, Engine::Gpu)?
                    .scores
                    .into_vec(),
            ),
        )
    } else {
        (None, None)
    };
    let katz_dist = g_spec_dir
        .katz_centrality_on(0.015, 1.0, 250, 1e-8, dist_eng.clone())?
        .scores
        .into_vec();

    let hits_cpu = g_spec_dir.hits_on(300, 1e-8, Engine::Cpu)?;
    let hits_ooc = g_spec_ooc.hits_on(300, 1e-8, Engine::Cpu)?;
    let (hits_hubs_gpu, hits_auth_gpu, hits_hubs_gpu_ooc, hits_auth_gpu_ooc) = if gpu_ok {
        let hg = g_spec_dir.hits_on(300, 1e-8, Engine::Gpu)?;
        let hgo = g_spec_ooc.hits_on(300, 1e-8, Engine::Gpu)?;
        (
            Some(hg.hubs.into_vec()),
            Some(hg.authorities.into_vec()),
            Some(hgo.hubs.into_vec()),
            Some(hgo.authorities.into_vec()),
        )
    } else {
        (None, None, None, None)
    };
    let hits_dist = g_spec_dir.hits_on(300, 1e-8, dist_eng.clone())?;

    let undir_spec_edges = build_scale_free_edges(n_spec, 6, 0x2026_1211_A002, false);
    let g_spec_undir = tg::import_edges(Some(n_spec), &undir_spec_edges, false)?;

    let t_exact_b = Instant::now();
    let betweenness_exact_cpu = g_spec_undir.betweenness_centrality_on(None, true, Engine::Cpu)?;
    let exact_brandes_ms = t_exact_b.elapsed().as_secs_f64() * 1000.0;

    let closeness_exact_cpu = g_spec_undir.closeness_centrality_on(None, Engine::Cpu)?;
    let harmonic_exact_cpu = g_spec_undir.harmonic_centrality_on(None, Engine::Cpu)?;

    let mut sampled_brandes = Vec::new();
    for &k in &[8_usize, 16, 32, 64, 128, 256, 512, 1024] {
        let t0 = Instant::now();
        let scores = g_spec_undir.betweenness_centrality_on(Some(k), true, Engine::Cpu)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        sampled_brandes.push(SampledBrandesPoint {
            k_samples: k,
            elapsed_ms,
            scores,
        });
    }
    sampled_brandes.push(SampledBrandesPoint {
        k_samples: n_spec,
        elapsed_ms: exact_brandes_ms,
        scores: betweenness_exact_cpu.clone(),
    });

    let spectral = SpectralSuiteDump {
        edges: spec_edges,
        num_nodes: n_spec,
        ppr_seeds,
        deg_unweighted_cpu,
        deg_weighted_cpu,
        deg_unweighted_ooc,
        pagerank_cpu,
        pagerank_ooc,
        ppr_cpu,
        ppr_ooc,
        eigenvector_cpu,
        eigenvector_ooc,
        katz_cpu,
        katz_ooc,
        hits_hubs_cpu: hits_cpu.hubs.into_vec(),
        hits_auth_cpu: hits_cpu.authorities.into_vec(),
        hits_hubs_ooc: hits_ooc.hubs.into_vec(),
        hits_auth_ooc: hits_ooc.authorities.into_vec(),
        pagerank_gpu,
        pagerank_gpu_ooc,
        ppr_gpu,
        ppr_gpu_ooc,
        eigenvector_gpu,
        eigenvector_gpu_ooc,
        katz_gpu,
        katz_gpu_ooc,
        hits_hubs_gpu,
        hits_auth_gpu,
        hits_hubs_gpu_ooc,
        hits_auth_gpu_ooc,
        deg_unweighted_dist,
        deg_weighted_dist,
        pagerank_dist,
        pagerank_dist_graphar,
        pagerank_dist_ckpt_resumed,
        ppr_dist,
        eigenvector_dist,
        katz_dist,
        hits_hubs_dist: hits_dist.hubs.into_vec(),
        hits_auth_dist: hits_dist.authorities.into_vec(),
        undir_edges: undir_spec_edges,
        betweenness_exact_cpu,
        closeness_exact_cpu,
        harmonic_exact_cpu,
        sampled_brandes,
    };

    // ========================================================================
    // 2. DISCRETE COMBINATORIAL & TOPOLOGICAL ZERO-ERROR SUITE (`N = 3,200`)
    // ========================================================================
    println!(
        "[accuracy_eval.rs] 2/4 Running Discrete Combinatorial & Path/Tree suite (N = 3,200)..."
    );
    let n_comb = 3_200_usize;
    let (comb_undir_edges, comb_dir_edges, comb_dag_edges) =
        build_combinatorial_edges(n_comb, 0x2026_1211_B001);

    let g_comb_undir = tg::import_edges(Some(n_comb), &comb_undir_edges, false)?;
    let g_comb_dir = tg::import_edges(Some(n_comb), &comb_dir_edges, true)?;
    let g_comb_dag = tg::import_edges(Some(n_comb), &comb_dag_edges, true)?;

    let comb_gar_dir = out_dir.join("comb_undir.graphar");
    let comb_ipc_path = out_dir.join("comb_undir.ipc");
    g_comb_undir.export_graphar(&comb_gar_dir, 600)?;
    g_comb_undir.export_ipc(&comb_ipc_path)?;
    let g_comb_ooc_gar = tg::import_graphar(&comb_gar_dir, tg::LoadMode::Lazy)?;
    let g_comb_ooc_ipc = tg::import_ipc(&comb_ipc_path, 600, tg::LoadMode::Lazy)?;

    let bfs_cpu = g_comb_undir.bfs_on(0, Engine::Cpu)?;
    let bfs_ooc = g_comb_ooc_gar.bfs_on(0, Engine::Cpu)?;
    let (bfs_gpu, bfs_gpu_ooc) = if gpu_ok {
        (
            Some(g_comb_undir.bfs_on(0, Engine::Gpu)?),
            Some(g_comb_ooc_gar.bfs_on(0, Engine::Gpu)?),
        )
    } else {
        (None, None)
    };
    let bfs_dist = g_comb_undir.bfs_on(0, dist_eng.clone())?;
    let bfs_dist_graphar = g_comb_ooc_gar.bfs_on(0, dist_eng.clone())?;

    let sssp_dijkstra_cpu = g_comb_undir.sssp_on(0, 0.0, Engine::Cpu)?;
    let mut sssp_deltas = Vec::new();
    for &delta in &[0.05_f32, 0.15, 0.35, 0.50, 1.00, 2.00] {
        sssp_deltas.push((delta, g_comb_undir.sssp_on(0, delta, Engine::Cpu)?));
    }
    let sssp_ooc = g_comb_ooc_gar.sssp_on(0, 0.5, Engine::Cpu)?;
    let (sssp_gpu, sssp_gpu_ooc) = if gpu_ok {
        (
            Some(g_comb_undir.sssp_on(0, 0.5, Engine::Gpu)?),
            Some(g_comb_ooc_gar.sssp_on(0, 0.5, Engine::Gpu)?),
        )
    } else {
        (None, None)
    };
    let sssp_dist = g_comb_undir.sssp_on(0, 0.5, dist_eng.clone())?;
    let sssp_dist_graphar = g_comb_ooc_gar.sssp_on(0, 0.5, dist_eng.clone())?;

    let mut astar_queries = Vec::new();
    for &(src, dst) in &[
        (0_u32, 500_u32),
        (3, 1800),
        (12, 2950),
        (25, 3050),
        (3080, 3095),
        (0, 3150),
    ] {
        let ans = g_comb_undir.astar_with_heuristic_on(src, dst, |_| 0.0, Engine::Cpu)?;
        astar_queries.push((src, dst, ans));
    }

    let wcc_cpu = g_comb_undir.wcc_on(Engine::Cpu)?;
    let wcc_ooc_graphar = g_comb_ooc_gar.wcc_on(Engine::Cpu)?;
    let wcc_ooc_ipc = g_comb_ooc_ipc.wcc_on(Engine::Cpu)?;
    let (wcc_gpu, wcc_gpu_ooc) = if gpu_ok {
        (
            Some(g_comb_undir.wcc_on(Engine::Gpu)?),
            Some(g_comb_ooc_gar.wcc_on(Engine::Gpu)?),
        )
    } else {
        (None, None)
    };
    let wcc_dist = g_comb_undir.wcc_on(dist_eng.clone())?;
    let wcc_dist_graphar = g_comb_ooc_gar.wcc_on(dist_eng.clone())?;

    let scc_cpu = g_comb_dir.scc_on(Engine::Cpu)?;
    let toposort_cpu = g_comb_dag.toposort_on(Engine::Cpu)?;
    let mst_edges_cpu = g_comb_undir.mst_on(Engine::Cpu)?.into_edges();
    let articulation_points_cpu = g_comb_undir.articulation_points_on(Engine::Cpu)?;
    let bridges_cpu = g_comb_undir.bridges_on(Engine::Cpu)?;
    let k_core_cpu = g_comb_undir.k_core_on(Engine::Cpu)?;
    let k_core_dist = g_comb_undir.k_core_on(dist_eng.clone())?;
    let k_core_dist_graphar = g_comb_ooc_gar.k_core_on(dist_eng.clone())?;

    let lpa_cpu = g_comb_undir.lpa_on(30, Engine::Cpu)?;
    let lpa_dist = g_comb_ooc_gar.lpa_on(30, dist_eng.clone())?;

    let tris_cpu = g_comb_undir.triangles_on(Engine::Cpu)?;
    let tris_dist = g_comb_ooc_gar.triangles_on(dist_eng.clone())?;
    let cc_dist = g_comb_ooc_gar.clustering_coefficient_on(dist_eng.clone())?;
    let total_triangles_gpu: Option<u64> = None;

    let sub_mem = g_comb_undir.subgraph(&[0, 120], 2)?;
    let sub_ooc = g_comb_ooc_gar.subgraph(&[0, 120], 2)?;

    let combinatorial = CombinatorialSuiteDump {
        num_nodes: n_comb,
        undir_edges: comb_undir_edges,
        dir_edges: comb_dir_edges,
        dag_edges: comb_dag_edges,
        bfs_cpu,
        bfs_ooc,
        bfs_gpu,
        bfs_gpu_ooc,
        bfs_dist,
        bfs_dist_graphar,
        sssp_dijkstra_cpu,
        sssp_deltas,
        sssp_ooc,
        sssp_gpu,
        sssp_gpu_ooc,
        sssp_dist,
        sssp_dist_graphar,
        astar_queries,
        wcc_cpu,
        wcc_ooc_graphar,
        wcc_ooc_ipc,
        wcc_gpu,
        wcc_gpu_ooc,
        wcc_dist,
        wcc_dist_graphar,
        scc_cpu,
        toposort_cpu,
        mst_edges_cpu,
        articulation_points_cpu,
        bridges_cpu,
        k_core_cpu,
        k_core_dist,
        k_core_dist_graphar,
        lpa_labels_cpu: lpa_cpu.labels,
        lpa_modularity_cpu: lpa_cpu.modularity,
        lpa_labels_dist: lpa_dist.labels,
        lpa_modularity_dist: lpa_dist.modularity,
        total_triangles_cpu: tris_cpu.total_triangles,
        total_triangles_gpu,
        total_triangles_dist: tris_dist.total_triangles,
        per_node_triangles_cpu: tris_cpu.per_node_triangles,
        per_node_triangles_dist: tris_dist.per_node_triangles,
        local_clustering_cpu: tris_cpu.local_clustering,
        local_clustering_dist: cc_dist,
        average_clustering_cpu: tris_cpu.average_clustering,
        average_clustering_dist: tris_dist.average_clustering,
        transitivity_cpu: tris_cpu.transitivity,
        transitivity_dist: tris_dist.transitivity,
        subgraph_2hop_mem: CsrDump::from_csr(sub_mem.as_csr()?),
        subgraph_2hop_ooc: CsrDump::from_csr(sub_ooc.as_csr()?),
    };

    // ========================================================================
    // 3. FUSED SIMILARITY CONSTRUCTION & MINHASH PARETO SUITE (`N = 2,400`)
    // ========================================================================
    println!(
        "[accuracy_eval.rs] 3/4 Running Fused Jaccard PPJoin, Flight Ring, MinHash & Cosine GEMM suite..."
    );
    let n_sim = 2_400_usize;
    let features = build_powerlaw_features(n_sim, 0x2026_1211_C001)?;
    let top_k = 20_usize;
    let tau = 0.32_f32;

    let t_j = Instant::now();
    let g_j_simd = features.build_jaccard_on(
        &BuildOpts::new(top_k, tau).with_tile_nodes(n_sim),
        Engine::CpuSimd,
    )?;
    let jaccard_simd_ms = t_j.elapsed().as_secs_f64() * 1000.0;

    let g_j_roaring = features.build_jaccard_on(
        &BuildOpts::new(top_k, tau).with_tile_nodes(n_sim),
        Engine::CpuRoaring,
    )?;

    let ooc_work = out_dir.join("jaccard_nvme_work");
    let ooc_gar = out_dir.join("jaccard_ooc.graphar");
    let g_j_ooc = features.build_jaccard_on(
        &BuildOpts::new(top_k, tau)
            .with_tile_nodes(380)
            .with_work_dir(&ooc_work)
            .with_out_dir(&ooc_gar),
        Engine::CpuSimd,
    )?;

    let (ring_csr, ring_tx_bytes) = run_three_node_ring_jaccard(&features, top_k, tau)?;

    let imp_seeds = vec![0_u32, 24, 48];
    let imp_res = features.implicit_ppr_on(&imp_seeds, 0.85, 120, 1e-8, Engine::Cpu)?;
    let imp_res_dist = features.implicit_ppr_on(&imp_seeds, 0.85, 120, 1e-8, dist_eng.clone())?;
    let g_mh_dist_035 = features.build_minhash_on(
        &BuildOpts::new(16, 0.35).with_tile_nodes(600),
        dist_eng.clone(),
    )?;

    let mut minhash_curves = Vec::new();
    for &t_val in &[0.20_f32, 0.28, 0.35, 0.45, 0.55, 0.65] {
        let opts = BuildOpts::new(16, t_val).with_tile_nodes(600);
        let t0 = Instant::now();
        let g_ex = features.build_jaccard_on(&opts, Engine::CpuSimd)?;
        let exact_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let g_mh_cpu = features.build_minhash_on(&opts, Engine::Cpu)?;
        let minhash_cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let (minhash_gpu_ms, minhash_gpu_csr) = if gpu_ok {
            let t2 = Instant::now();
            let g_mh_gpu = features.build_minhash_on(&opts, Engine::Gpu)?;
            let ms = t2.elapsed().as_secs_f64() * 1000.0;
            (Some(ms), Some(CsrDump::from_csr(g_mh_gpu.as_csr()?)))
        } else {
            (None, None)
        };

        minhash_curves.push(MinHashThresholdPoint {
            threshold_tau: t_val,
            exact_ms,
            minhash_cpu_ms,
            minhash_gpu_ms,
            exact_csr: CsrDump::from_csr(g_ex.as_csr()?),
            minhash_cpu_csr: CsrDump::from_csr(g_mh_cpu.as_csr()?),
            minhash_gpu_csr,
        });
    }

    // Dense Cosine KNN (`N = 2,000, D = 128`) across single-tile, prime multi-tile (`397`), and GPU:
    let vec_n = 2_000_usize;
    let vec_dim = 128_usize;
    let mut vrng = 0x2026_1211_D001_u64;
    let mut flat = Vec::with_capacity(vec_n * vec_dim);
    for i in 0..vec_n {
        let cid = i % 16;
        for d in 0..vec_dim {
            let noise = ((next_u64(&mut vrng) % 2000) as f32 / 1000.0) - 1.0;
            let boost = if (d / 8) == cid { 1.85 } else { 0.0 };
            flat.push(boost + noise * 0.45);
        }
    }
    let vec_set = tg::load_vectors(&flat, vec_dim, None)?;
    let cosine_top_k = 16_usize;
    let cosine_tau = 0.40_f32;
    let g_cos_single = vec_set.build_cosine_knn_on(
        &BuildOpts::new(cosine_top_k, cosine_tau).with_tile_nodes(vec_n),
        Engine::CpuSimd,
    )?;
    let g_cos_prime = vec_set.build_cosine_knn_on(
        &BuildOpts::new(cosine_top_k, cosine_tau).with_tile_nodes(397),
        Engine::CpuSimd,
    )?;
    let cosine_gpu = if gpu_ok {
        let g_cos_gpu = vec_set.build_cosine_knn_on(
            &BuildOpts::new(cosine_top_k, cosine_tau).with_tile_nodes(512),
            Engine::Gpu,
        )?;
        Some(CsrDump::from_csr(g_cos_gpu.as_csr()?))
    } else {
        None
    };
    let g_cos_dist = vec_set.build_cosine_knn_on(
        &BuildOpts::new(cosine_top_k, cosine_tau).with_tile_nodes(397),
        dist_eng.clone(),
    )?;

    let raw_bi = features.try_as_raw()?;
    let similarity = SimilaritySuiteDump {
        num_nodes: raw_bi.num_nodes,
        num_features: raw_bi.num_entities,
        feature_indptr: raw_bi.indptr.clone(),
        feature_indices: raw_bi.indices.clone(),
        idf_weights: raw_bi.idf_weights.clone(),
        node_weight_sums: raw_bi.node_weight_sums.clone(),
        top_k,
        threshold_tau: tau,
        jaccard_simd_ms,
        jaccard_simd: CsrDump::from_csr(g_j_simd.as_csr()?),
        jaccard_roaring: CsrDump::from_csr(g_j_roaring.as_csr()?),
        jaccard_ooc: CsrDump::from_csr(g_j_ooc.as_csr()?),
        jaccard_ring3: CsrDump::from_csr(&ring_csr),
        ring3_transmitted_bytes: ring_tx_bytes,
        implicit_ppr_seeds: imp_seeds,
        implicit_ppr_nodes: imp_res.node_scores,
        implicit_ppr_entities: imp_res.entity_scores,
        implicit_ppr_nodes_dist: imp_res_dist.node_scores,
        implicit_ppr_entities_dist: imp_res_dist.entity_scores,
        minhash_dist_tau035: CsrDump::from_csr(g_mh_dist_035.as_csr()?),
        minhash_curves,
        vec_num_nodes: vec_n,
        vec_dim,
        vec_flat_normed: flat,
        cosine_top_k,
        cosine_tau,
        cosine_single_tile: CsrDump::from_csr(g_cos_single.as_csr()?),
        cosine_prime_multitile: CsrDump::from_csr(g_cos_prime.as_csr()?),
        cosine_gpu,
        cosine_dist: CsrDump::from_csr(g_cos_dist.as_csr()?),
    };

    dist_cluster.unregister();
    ckpt_cluster.unregister();
    for w in &mut dist_workers {
        w.shutdown();
    }

    // ========================================================================
    // 4. PLANTED-PARTITION SBM COMMUNITY RECOVERY SUITE (`mu = 0.05 .. 0.45`)
    // ========================================================================
    println!("[accuracy_eval.rs] 4/4 Running Planted-Partition SBM community recovery suite...");
    let mut sbm_trials = Vec::new();
    for (idx, &mu) in [0.05_f32, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
        .iter()
        .enumerate()
    {
        sbm_trials.push(build_sbm_trial(mu, 0x2026_1211_E100 + (idx as u64) * 97)?);
    }

    let payload = FullRustAccuracyPayload {
        gpu_available: gpu_ok,
        spectral,
        combinatorial,
        similarity,
        sbm_trials,
    };

    let json_path = out_dir.join("rust_accuracy_outputs.json");
    let writer = BufWriter::with_capacity(1 << 22, File::create(&json_path)?);
    serde_json::to_writer(writer, &payload)
        .map_err(|e| Error::Internal(format!("serialize JSON failed: {}", e)))?;
    println!(
        "[accuracy_eval.rs] Successfully wrote {}",
        json_path.display()
    );
    Ok(())
}
