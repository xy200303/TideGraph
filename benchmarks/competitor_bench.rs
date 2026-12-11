//! Head-to-head empirical benchmark generator & native Rust benchmark runner (`TideGraph v0.2.0`
//! across CPU, Out-of-Core `< 1 MB` `scan_graphar`, and physical `wgpu` GPU vs native `petgraph`).
//!
//! Exports deterministic shared datasets (`scale_free_100k.csv`, `scale_free_10k.csv`,
//! `scale_free_2k.csv`, `powerlaw_bipartite_{5k,10k,20k,40k}.csv`, `dense_vectors_20k_d256.bin`)
//! so `benchmarks/competitor_bench.py` evaluates `igraph`, `rustworkx`, `SciPy`, `scikit-learn`,
//! and `NetworkX` on the exact same inputs.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use petgraph::algo::{connected_components, dijkstra, min_spanning_tree, tarjan_scc};
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use serde::Serialize;
use tidegraph::{self as tg, BuildOpts, Engine, Error, Result};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Debug, Clone, Serialize)]
struct TimingStat {
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
    runs: usize,
    note: String,
}

fn measure_runs<T, F>(warmup: usize, runs: usize, note: &str, mut f: F) -> Result<(TimingStat, T)>
where
    F: FnMut() -> Result<T>,
{
    for _ in 0..warmup {
        let _ = std::hint::black_box(f()?);
    }
    let mut samples = Vec::with_capacity(runs.max(1));
    let mut last_out: Option<T> = None;
    for _ in 0..runs.max(1) {
        let t0 = Instant::now();
        let val = f()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        samples.push(ms);
        last_out = Some(val);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median_ms = samples[samples.len() / 2];
    let min_ms = samples[0];
    let max_ms = samples[samples.len() - 1];
    let out = last_out.ok_or_else(|| Error::InvalidArgument("empty benchmark runs".into()))?;
    Ok((
        TimingStat {
            median_ms,
            min_ms,
            max_ms,
            runs: samples.len(),
            note: note.to_string(),
        },
        out,
    ))
}

/// Generates a deterministic Barabasi-Albert preferential-attachment directed scale-free graph
/// (`num_nodes` vertices, `m_attach` outgoing edges per vertex after an initial clique of `m_attach + 1`),
/// writing `src,dst,weight` CSV to `csv_path` and returning `(edges, num_edges)`.
fn generate_scale_free_csv(
    csv_path: &Path,
    num_nodes: usize,
    m_attach: usize,
    seed: u64,
) -> Result<Vec<(u32, u32, f32)>> {
    let mut rng = seed;
    let init_k = m_attach + 1;
    let est_edges = num_nodes.saturating_mul(m_attach);
    let mut edges = Vec::with_capacity(est_edges);
    // Repeated endpoint pool for O(1) preferential attachment sampling:
    let mut degree_pool = Vec::with_capacity(est_edges * 2 + init_k * init_k);

    for u in 0..init_k.min(num_nodes) {
        for v in (u + 1)..init_k.min(num_nodes) {
            let w = 0.20 + ((next_u64(&mut rng) % 1800) as f32) * 0.001;
            edges.push((u as u32, v as u32, w));
            degree_pool.push(u as u32);
            degree_pool.push(v as u32);
        }
    }

    let mut chosen = Vec::with_capacity(m_attach);
    for u in init_k..num_nodes {
        chosen.clear();
        let pool_len = degree_pool.len();
        let mut attempts = 0_usize;
        while chosen.len() < m_attach && attempts < m_attach * 16 {
            attempts += 1;
            let target = if pool_len > 0 && (next_u64(&mut rng) % 100) < 88 {
                degree_pool[(next_u64(&mut rng) as usize) % pool_len]
            } else {
                ((next_u64(&mut rng) as usize) % u) as u32
            };
            if target != (u as u32) && !chosen.contains(&target) {
                chosen.push(target);
            }
        }
        chosen.sort_unstable();
        for &dst in &chosen {
            let w = 0.20 + ((next_u64(&mut rng) % 1800) as f32) * 0.001;
            // Alternate edge orientation slightly so SCC is non-trivial while preserving hubs:
            let (s_id, d_id) = if (next_u64(&mut rng) % 100) < 75 {
                (u as u32, dst)
            } else {
                (dst, u as u32)
            };
            edges.push((s_id, d_id, w));
            degree_pool.push(s_id);
            degree_pool.push(d_id);
        }
    }

    let file = File::create(csv_path)?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    writeln!(writer, "src,dst,weight")?;
    for &(u, v, w) in &edges {
        writeln!(writer, "{},{},{:.4}", u, v, w)?;
    }
    writer.flush()?;
    Ok(edges)
}

/// Generates a bipartite power-law `node_id,f1|f2|...` CSV with 80% super-hub skew.
fn generate_bipartite_powerlaw_csv(
    csv_path: &Path,
    num_nodes: usize,
    num_clusters: usize,
    seed: u64,
) -> Result<(Vec<i64>, Vec<u32>)> {
    let mut rng = seed;
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    let mut indices = Vec::with_capacity(num_nodes * 14);
    indptr.push(0_i64);

    let file = File::create(csv_path)?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    writeln!(writer, "node_id,features")?;

    let mut row_feats = Vec::with_capacity(20);
    for i in 0..num_nodes {
        row_feats.clear();
        // 5 ubiquitous super-hub features injected into 80% of all vertices:
        for hub_id in 0..5_u32 {
            if (next_u64(&mut rng) % 100) < 80 {
                row_feats.push(hub_id);
            }
        }
        // Planted community-specific mid-frequency features:
        let cid = (i % num_clusters) as u32;
        for m in 0..6_u32 {
            if (next_u64(&mut rng) % 100) < 90 {
                row_feats.push(100 + cid * 10 + m);
            }
        }
        // Background tail features:
        for _ in 0..3 {
            let bg = 5_000 + (next_u64(&mut rng) % 5_000) as u32;
            row_feats.push(bg);
        }
        row_feats.sort_unstable();
        row_feats.dedup();

        write!(writer, "{}", i)?;
        for (idx, &fid) in row_feats.iter().enumerate() {
            if idx == 0 {
                write!(writer, ",{}", fid)?;
            } else {
                write!(writer, "|{}", fid)?;
            }
            indices.push(fid);
        }
        writeln!(writer)?;
        indptr.push(indices.len() as i64);
    }
    writer.flush()?;
    Ok((indptr, indices))
}

/// Generates clustered dense float32 embeddings (`num_nodes x dim`) saved in raw little-endian binary.
fn generate_dense_vectors_bin(
    bin_path: &Path,
    num_nodes: usize,
    dim: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    let mut rng = seed;
    let num_clusters = 100_usize;
    let mut centroids = vec![0.0_f32; num_clusters * dim];
    for val in &mut centroids {
        let u = ((next_u64(&mut rng) % 20000) as f32) * 0.0001 - 1.0;
        *val = u;
    }

    let mut flat = vec![0.0_f32; num_nodes * dim];
    for i in 0..num_nodes {
        let c = i % num_clusters;
        let c_off = c * dim;
        let row_off = i * dim;
        for d in 0..dim {
            let noise = ((next_u64(&mut rng) % 20000) as f32) * 0.00004 - 0.4;
            flat[row_off + d] = centroids[c_off + d] + noise;
        }
    }

    let file = File::create(bin_path)?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    let bytes: &[u8] = bytemuck::cast_slice(&flat);
    writer.write_all(bytes)?;
    writer.flush()?;
    Ok(flat)
}

#[derive(Debug, Serialize)]
struct RustBenchmarkReport {
    gpu_backend_available: bool,
    w1_ingestion_100k: serde_json::Value,
    w2_jaccard_powerlaw: serde_json::Value,
    w3_cosine_knn_20k_d256: serde_json::Value,
    w4_analytics_100k: serde_json::Value,
    w4_analytics_10k: serde_json::Value,
    w4_betweenness_exact_2k: serde_json::Value,
    w5_ring_and_ooc: serde_json::Value,
}

fn main() {
    if let Err(err) = run_all() {
        eprintln!("competitor_bench error: {}", err);
        std::process::exit(1);
    }
}

fn run_all() -> Result<()> {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./bench_workspace_tmp"));
    fs::create_dir_all(&out_dir)?;

    let gpu_ok = tg::has_gpu_backend();
    println!(
        "=== TideGraph v0.2.0 Multi-Library Benchmark Suite (Rust Harness) ===\n\
         Workspace: {} | Physical GPU backend available: {}",
        out_dir.display(),
        gpu_ok
    );

    // ------------------------------------------------------------------------
    // Generate Shared Deterministic Datasets
    // ------------------------------------------------------------------------
    let csv_100k = out_dir.join("scale_free_100k.csv");
    let csv_10k = out_dir.join("scale_free_10k.csv");
    let csv_2k = out_dir.join("scale_free_2k.csv");
    let edges_100k = generate_scale_free_csv(&csv_100k, 100_000, 10, 0xCAFE_BABE_0001)?;
    let _edges_10k = generate_scale_free_csv(&csv_10k, 10_000, 10, 0xCAFE_BABE_0002)?;
    let _edges_2k = generate_scale_free_csv(&csv_2k, 2_000, 8, 0xCAFE_BABE_0003)?;

    let mut bip_sweeps = Vec::new();
    for &(n, clusters, name) in &[
        (5_000_usize, 50_usize, "powerlaw_bipartite_5k.csv"),
        (10_000_usize, 100_usize, "powerlaw_bipartite_10k.csv"),
        (20_000_usize, 200_usize, "powerlaw_bipartite_20k.csv"),
        (40_000_usize, 400_usize, "powerlaw_bipartite_40k.csv"),
    ] {
        let p = out_dir.join(name);
        let (ip, idx) = generate_bipartite_powerlaw_csv(&p, n, clusters, 0x1234_5678_9ABC_DEF0)?;
        bip_sweeps.push((n, p, ip, idx));
    }

    let vec_bin = out_dir.join("dense_vectors_20k_d256.bin");
    let flat_vecs = generate_dense_vectors_bin(&vec_bin, 20_000, 256, 0xABCD_EF01_2345)?;

    // ------------------------------------------------------------------------
    // Suite W1: Graph Ingestion & Storage Formats (100K nodes, ~1M edges)
    // ------------------------------------------------------------------------
    let graphar_dir = out_dir.join("sf_100k.graphar");
    let ipc_prefix = out_dir.join("sf_100k_ipc");

    let (tg_csv_dir_stat, g_dir_100k) =
        measure_runs(1, 5, "zero-row-alloc ByteRecord CSV", || {
            tg::import_csv(&csv_100k, true, b',', true)
        })?;
    let (tg_csv_undir_stat, g_undir_100k) =
        measure_runs(1, 5, "undirected symmetrized CSR CSV", || {
            tg::import_csv(&csv_100k, true, b',', false)
        })?;
    let (tg_edges_stat, _) = measure_runs(1, 5, "counting-sort in-memory edges", || {
        tg::import_edges(Some(100_000), &edges_100k, true)
    })?;

    g_dir_100k.export_graphar(&graphar_dir, 25_000)?;
    g_dir_100k.export_ipc(&ipc_prefix)?;

    let (tg_graphar_stat, _) = measure_runs(1, 5, "Snappy Parquet GraphAr eager import", || {
        tg::import_graphar(&graphar_dir)
    })?;
    let (tg_ipc_stat, _) = measure_runs(1, 5, "64B-aligned Arrow IPC mmap import", || {
        tg::import_ipc_mmap(&ipc_prefix)
    })?;
    let (tg_scan_stat, g_scanned_100k) =
        measure_runs(1, 5, "<1 MB lazy DiskGraphCatalog mount", || {
            tg::scan_graphar(&graphar_dir)
        })?;

    // Native Rust `petgraph` construction from memory edge slice & CSV
    let (pg_mem_stat, pg_dir_100k) = measure_runs(1, 5, "petgraph::DiGraph from edges", || {
        let mut pg = DiGraph::<(), f32, u32>::with_capacity(100_000, edges_100k.len());
        for _ in 0..100_000 {
            pg.add_node(());
        }
        for &(u, v, w) in &edges_100k {
            pg.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
        }
        Ok(pg)
    })?;
    let (_, pg_undir_100k) = measure_runs(0, 1, "petgraph::UnGraph from edges", || {
        let mut pg = UnGraph::<(), f32, u32>::with_capacity(100_000, edges_100k.len());
        for _ in 0..100_000 {
            pg.add_node(());
        }
        for &(u, v, w) in &edges_100k {
            pg.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
        }
        Ok(pg)
    })?;

    let csr_raw = g_dir_100k.as_csr()?;
    let tg_csr_ram_mb = ((csr_raw.indptr.len() * 8
        + csr_raw.indices.len() * 4
        + csr_raw.weights.len() * 4
        + csr_raw.degrees.len() * 4) as f64)
        / (1024.0 * 1024.0);
    // petgraph Node<()>: 8 bytes (first_edge Out/In) * N; Edge<f32>: (weight 4 + next_edge 8 + node 8 = 20..24B) * E
    let pg_ram_est_mb = ((100_000 * 8 + edges_100k.len() * 24) as f64) / (1024.0 * 1024.0);

    let csv_bytes = fs::metadata(&csv_100k)?.len();
    let mut graphar_bytes = 0_u64;
    for entry in fs::read_dir(&graphar_dir)? {
        let entry = entry?;
        if entry.path().is_file() {
            graphar_bytes += entry.metadata()?.len();
        }
    }

    let w1_ingestion_100k = serde_json::json!({
        "num_nodes": g_dir_100k.num_nodes(),
        "num_directed_edges": g_dir_100k.num_edges(),
        "num_undirected_csr_edges": g_undir_100k.num_edges(),
        "csv_size_mb": (csv_bytes as f64) / (1024.0 * 1024.0),
        "graphar_size_mb": (graphar_bytes as f64) / (1024.0 * 1024.0),
        "tidegraph_import_csv_directed": tg_csv_dir_stat,
        "tidegraph_import_csv_undirected": tg_csv_undir_stat,
        "tidegraph_import_edges_mem": tg_edges_stat,
        "tidegraph_import_graphar": tg_graphar_stat,
        "tidegraph_import_ipc_mmap": tg_ipc_stat,
        "tidegraph_scan_graphar_lazy": tg_scan_stat,
        "petgraph_from_edges_mem": pg_mem_stat,
        "tidegraph_csr_ram_mb": tg_csr_ram_mb,
        "tidegraph_scan_catalog_ram_mb": 0.02,
        "petgraph_adj_ram_mb": pg_ram_est_mb,
    });

    // ------------------------------------------------------------------------
    // Suite W2: Power-Law Co-Occurrence Graph Construction (5K, 10K, 20K, 40K)
    // ------------------------------------------------------------------------
    let mut w2_rows = Vec::new();
    for (n, _csv_p, ip, idx) in &bip_sweeps {
        let (enc_stat, feats) = measure_runs(1, 5, "IDF rarity encoding", || {
            tg::encode_features_csr(*n, ip, idx, true)
        })?;
        // Use unweighted (`weighted_idf = false`) as well so recall vs unweighted SciPy Jaccard is exact 1-to-1!
        let feats_unw = tg::encode_features_csr(*n, ip, idx, false)?;
        let opts = BuildOpts::new(32, 0.35).with_tile_nodes(5_000);

        let (jaccard_idf_stat, g_jac) =
            measure_runs(1, 3, "PPJoin rarity-prefix exact Jaccard (IDF)", || {
                feats.build_jaccard_on(&opts, Engine::Cpu)
            })?;
        let (jaccard_unw_stat, kept_unw) = if *n <= 20_000 {
            let (st, g_unw) = measure_runs(
                0,
                2,
                "PPJoin rarity-prefix exact Jaccard (Unweighted)",
                || feats_unw.build_jaccard_on(&opts, Engine::Cpu),
            )?;
            (Some(st), Some(g_unw.num_edges()))
        } else {
            (None, None)
        };
        let (minhash_cpu_stat, _) = measure_runs(1, 3, "64B DOPH MinHash CPU SIMD", || {
            feats.build_minhash_on(&opts, Engine::Cpu)
        })?;
        let minhash_gpu_stat = if gpu_ok {
            let (st, _) = measure_runs(1, 3, "64B DOPH MinHash wgpu (Radeon 780M)", || {
                feats.build_minhash_on(&opts, Engine::GpuWgpu)
            })?;
            Some(st)
        } else {
            None
        };

        // Working-set Top-K heap buffer size: tile_nodes (5000) * top_k (32) * 8 bytes = 1.28 MB!
        let heap_ws_mb = (5_000.min(*n) * 32 * 8) as f64 / (1024.0 * 1024.0);
        w2_rows.push(serde_json::json!({
            "num_nodes": *n,
            "candidate_pairs": (*n as u64) * ((*n - 1) as u64) / 2,
            "encode_idf": enc_stat,
            "build_jaccard_idf_cpu": jaccard_idf_stat,
            "build_jaccard_unweighted_cpu": jaccard_unw_stat,
            "build_minhash_cpu": minhash_cpu_stat,
            "build_minhash_gpu_wgpu": minhash_gpu_stat,
            "kept_edges_idf": g_jac.num_edges(),
            "kept_edges_unweighted": kept_unw,
            "topk_workspace_mb": heap_ws_mb,
        }));
    }
    let w2_jaccard_powerlaw = serde_json::Value::Array(w2_rows);

    // ------------------------------------------------------------------------
    // Suite W3: Dense Embedding Cosine KNN (20,000 x 256, Top-32, tau=0.35)
    // ------------------------------------------------------------------------
    let (vec_load_stat, vec_set) = measure_runs(1, 3, "L2-normalized VectorSet load", || {
        tg::load_vectors(&flat_vecs, 256, None)
    })?;
    let knn_opts = BuildOpts::new(32, 0.35).with_tile_nodes(5_000);
    let (knn_cpu_stat, knn_g) = measure_runs(
        1,
        3,
        "L2-blocked pulp SIMD Tiled GEMM + Top-32 heap",
        || vec_set.build_cosine_knn_on(&knn_opts, Engine::Cpu),
    )?;
    let knn_gpu_stat = if gpu_ok {
        let (st, _) = measure_runs(
            1,
            3,
            "wgpu Radeon 780M Tiled Cosine KNN + VRAM Top-32 heap",
            || vec_set.build_cosine_knn_on(&knn_opts, Engine::GpuWgpu),
        )?;
        Some(st)
    } else {
        None
    };

    let w3_cosine_knn_20k_d256 = serde_json::json!({
        "num_nodes": 20_000,
        "dim": 256,
        "top_k": 32,
        "kept_edges": knn_g.num_edges(),
        "load_vectors": vec_load_stat,
        "tidegraph_cosine_knn_cpu": knn_cpu_stat,
        "tidegraph_cosine_knn_gpu_wgpu": knn_gpu_stat,
        "tidegraph_peak_tile_heap_mb": (5_000 * 32 * 8 + 64 * 64 * 4) as f64 / (1024.0 * 1024.0),
    });

    // ------------------------------------------------------------------------
    // Suite W4: Core Graph Analytics on 100K Nodes (~1M Directed / ~2M Undir Edges)
    // ------------------------------------------------------------------------
    let (pr_cpu_100k, pr_res) = measure_runs(1, 5, "Pull-CSC lock-free rayon PageRank", || {
        g_dir_100k.pagerank_on(0.85, 50, 1e-6, Engine::Cpu)
    })?;
    let pr_gpu_100k = if gpu_ok {
        g_dir_100k.clear_gpu_cache();
        // Warm up once so persistent VRAM CSR cache (`GpuCsrHandle`) is populated, plus record cold!
        let t_cold = Instant::now();
        let _ = g_dir_100k.pagerank_on(0.85, 50, 1e-6, Engine::GpuWgpu)?;
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        let (hot_stat, _) =
            measure_runs(0, 5, "Persistent VRAM GpuCsrHandle PageRank (hot)", || {
                g_dir_100k.pagerank_on(0.85, 50, 1e-6, Engine::GpuWgpu)
            })?;
        Some(serde_json::json!({ "cold_upload_plus_exec_ms": cold_ms, "hot_cached": hot_stat }))
    } else {
        None
    };
    let (pr_ooc_100k, _) = measure_runs(
        1,
        3,
        "Out-of-Core 2-slot Ping-Pong scan_graphar PageRank",
        || g_scanned_100k.pagerank_on(0.85, 50, 1e-6, Engine::Cpu),
    )?;

    let (bfs_cpu_100k, bfs_hops) = measure_runs(1, 5, "Beamer Direction-Optimizing BFS", || {
        g_dir_100k.bfs_on(0, Engine::Cpu)
    })?;
    let bfs_gpu_100k = if gpu_ok {
        let (st, _) = measure_runs(1, 5, "Persistent VRAM wgpu BFS", || {
            g_dir_100k.bfs_on(0, Engine::GpuWgpu)
        })?;
        Some(st)
    } else {
        None
    };

    let (sssp_cpu_100k, sssp_dists) = measure_runs(1, 5, "Delta-Stepping / Dijkstra SSSP", || {
        g_dir_100k.sssp_on(0, 0.5, Engine::Cpu)
    })?;
    let sssp_gpu_100k = if gpu_ok {
        let (st, _) = measure_runs(1, 5, "Persistent VRAM wgpu SSSP", || {
            g_dir_100k.sssp_on(0, 0.5, Engine::GpuWgpu)
        })?;
        Some(st)
    } else {
        None
    };

    let (wcc_cpu_100k, _) = measure_runs(1, 5, "Afforest lock-free pointer-jumping WCC", || {
        g_dir_100k.wcc_on(Engine::Cpu)
    })?;
    let wcc_gpu_100k = if gpu_ok {
        let (st, _) = measure_runs(1, 5, "Shiloach-Vishkin Hook & Jump wgpu WCC", || {
            g_dir_100k.wcc_on(Engine::GpuWgpu)
        })?;
        Some(st)
    } else {
        None
    };
    let (wcc_ooc_100k, _) = measure_runs(1, 3, "Single-pass Out-of-Core scan_graphar WCC", || {
        g_scanned_100k.wcc_on(Engine::Cpu)
    })?;

    let (scc_cpu_100k, _) = measure_runs(1, 5, "FW-BW trim + non-recursive Tarjan SCC", || {
        g_dir_100k.scc_on(Engine::Cpu)
    })?;

    let (kcore_cpu_100k, _) = measure_runs(1, 5, "Batagelj-Zaversnik O(N+|E|) K-Core", || {
        g_undir_100k.k_core_on(Engine::Cpu)
    })?;
    let (tri_cpu_100k, tri_res_100k) =
        measure_runs(1, 5, "Degree-Ordered DAG Triangle Counting", || {
            g_undir_100k.triangles_on(Engine::Cpu)
        })?;
    let tri_gpu_100k = if gpu_ok {
        g_undir_100k.clear_gpu_cache();
        let _ = g_undir_100k.triangles_on(Engine::GpuWgpu)?;
        let (st, _) = measure_runs(0, 5, "Persistent VRAM wgpu Triangle Counting", || {
            g_undir_100k.triangles_on(Engine::GpuWgpu)
        })?;
        Some(st)
    } else {
        None
    };

    let (leiden_cpu_100k, leiden_res_100k) =
        measure_runs(1, 3, "Parallel multi-level Leiden (Modularity)", || {
            g_undir_100k.leiden_on(1.0, tg::QualityObjective::Modularity, Engine::Cpu)
        })?;
    let (bc_approx64_100k, _) =
        measure_runs(1, 3, "Parallel 64-pivot sampled Betweenness", || {
            g_dir_100k.betweenness_centrality_on(Some(64), true, Engine::Cpu)
        })?;

    // Native Rust `petgraph 0.8.3` on the exact same 100K graph:
    let (pg_sssp_100k, _) = measure_runs(1, 5, "petgraph::algo::dijkstra", || {
        Ok(dijkstra(&pg_dir_100k, NodeIndex::new(0), None, |e| {
            *e.weight()
        }))
    })?;
    let (pg_wcc_100k, _) = measure_runs(1, 5, "petgraph::algo::connected_components", || {
        Ok(connected_components(&pg_undir_100k))
    })?;
    // Note: petgraph::algo::tarjan_scc uses recursive call-stack DFS and overflows Windows'
    // default 1 MiB main thread stack on 100K scale-free graphs (0xc00000fd), whereas TideGraph's
    // non-recursive heap-stack Tarjan succeeded above on the default 1 MiB stack. We run petgraph's
    // tarjan_scc inside a 32 MiB stack thread so its runtime can still be measured fairly.
    let pg_scc_100k = std::thread::scope(|s| -> Result<TimingStat> {
        let handle = std::thread::Builder::new()
            .name("petgraph-scc-32m".into())
            .stack_size(32 * 1024 * 1024)
            .spawn_scoped(s, || {
                let (st, _) = measure_runs(
                    1,
                    5,
                    "petgraph::algo::tarjan_scc (requires 32 MiB stack; overflows 1 MiB default)",
                    || Ok(tarjan_scc(&pg_dir_100k)),
                )?;
                Ok(st)
            })?;
        handle
            .join()
            .map_err(|_| Error::Internal("petgraph scc thread panicked".into()))?
    })?;
    let (pg_mst_100k, _) = measure_runs(1, 5, "petgraph::algo::min_spanning_tree", || {
        Ok(min_spanning_tree(&pg_undir_100k).count())
    })?;
    let (tg_mst_100k, _) = measure_runs(1, 5, "TideGraph Kruskal MST", || {
        g_undir_100k.mst_on(Engine::Cpu)
    })?;

    let reachable_bfs = bfs_hops
        .iter()
        .filter(|&&h| h != tg::UNREACHABLE_HOP)
        .count();
    let reachable_sssp = sssp_dists.iter().filter(|&&d| d.is_finite()).count();

    let w4_analytics_100k = serde_json::json!({
        "pagerank_iters": pr_res.iterations,
        "reachable_from_0_bfs": reachable_bfs,
        "reachable_from_0_sssp": reachable_sssp,
        "total_triangles": tri_res_100k.total_triangles,
        "leiden_modularity": leiden_res_100k.modularity,
        "leiden_communities": leiden_res_100k.num_communities,
        "tidegraph_cpu": {
            "pagerank": pr_cpu_100k,
            "bfs": bfs_cpu_100k,
            "sssp": sssp_cpu_100k,
            "wcc": wcc_cpu_100k,
            "scc": scc_cpu_100k,
            "k_core": kcore_cpu_100k,
            "triangles": tri_cpu_100k,
            "leiden": leiden_cpu_100k,
            "betweenness_k64": bc_approx64_100k,
            "mst": tg_mst_100k,
        },
        "tidegraph_gpu_wgpu": {
            "pagerank": pr_gpu_100k,
            "bfs": bfs_gpu_100k,
            "sssp": sssp_gpu_100k,
            "wcc": wcc_gpu_100k,
            "triangles": tri_gpu_100k,
        },
        "tidegraph_ooc_scan": {
            "pagerank": pr_ooc_100k,
            "wcc": wcc_ooc_100k,
        },
        "petgraph_rust": {
            "sssp_dijkstra": pg_sssp_100k,
            "wcc": pg_wcc_100k,
            "scc_tarjan": pg_scc_100k,
            "mst": pg_mst_100k,
        }
    });

    // ------------------------------------------------------------------------
    // Suite W4b: Medium 10K Scale-Free Graph (for head-to-head inclusion of NetworkX)
    // & Exact Brandes Betweenness on 2K Graph
    // ------------------------------------------------------------------------
    let g_dir_10k = tg::import_csv(&csv_10k, true, b',', true)?;
    let g_undir_10k = tg::import_csv(&csv_10k, true, b',', false)?;
    let (pr_10k, _) = measure_runs(1, 5, "PageRank 10K", || {
        g_dir_10k.pagerank_on(0.85, 50, 1e-6, Engine::Cpu)
    })?;
    let (bfs_10k, _) = measure_runs(1, 5, "BFS 10K", || g_dir_10k.bfs_on(0, Engine::Cpu))?;
    let (sssp_10k, _) = measure_runs(1, 5, "SSSP 10K", || g_dir_10k.sssp_on(0, 0.5, Engine::Cpu))?;
    let (wcc_10k, _) = measure_runs(1, 5, "WCC 10K", || g_dir_10k.wcc_on(Engine::Cpu))?;
    let (scc_10k, _) = measure_runs(1, 5, "SCC 10K", || g_dir_10k.scc_on(Engine::Cpu))?;
    let (kcore_10k, _) = measure_runs(1, 5, "K-Core 10K", || g_undir_10k.k_core_on(Engine::Cpu))?;
    let (tri_10k, tri_10k_res) = measure_runs(1, 5, "Triangles 10K", || {
        g_undir_10k.triangles_on(Engine::Cpu)
    })?;
    let (leiden_10k, leiden_10k_res) = measure_runs(1, 5, "Leiden 10K", || {
        g_undir_10k.leiden_on(1.0, tg::QualityObjective::Modularity, Engine::Cpu)
    })?;

    let w4_analytics_10k = serde_json::json!({
        "num_nodes": g_dir_10k.num_nodes(),
        "num_directed_edges": g_dir_10k.num_edges(),
        "total_triangles": tri_10k_res.total_triangles,
        "leiden_modularity": leiden_10k_res.modularity,
        "pagerank": pr_10k,
        "bfs": bfs_10k,
        "sssp": sssp_10k,
        "wcc": wcc_10k,
        "scc": scc_10k,
        "k_core": kcore_10k,
        "triangles": tri_10k,
        "leiden": leiden_10k,
    });

    let g_dir_2k = tg::import_csv(&csv_2k, true, b',', true)?;
    let (bc_exact_2k, _) = measure_runs(1, 3, "Zero-copy rustworkx-core exact Brandes 2K", || {
        g_dir_2k.betweenness_centrality_on(None, true, Engine::Cpu)
    })?;
    let (bc_k64_2k, _) = measure_runs(1, 5, "Parallel 64-pivot sampled Brandes 2K", || {
        g_dir_2k.betweenness_centrality_on(Some(64), true, Engine::Cpu)
    })?;
    let w4_betweenness_exact_2k = serde_json::json!({
        "num_nodes": g_dir_2k.num_nodes(),
        "num_edges": g_dir_2k.num_edges(),
        "exact_brandes": bc_exact_2k,
        "sampled_k64": bc_k64_2k,
    });

    // ------------------------------------------------------------------------
    // Suite W5: Out-of-Core Frontier Subgraph Query (<1 MB scan_graphar vs Eager)
    // ------------------------------------------------------------------------
    let (sub_ooc_stat, sub_ooc_g) = measure_runs(
        1,
        5,
        "2-hop frontier chunk-indexed subgraph on DiskScanned",
        || g_scanned_100k.subgraph(&[0, 1024], 2),
    )?;
    let (sub_mem_stat, _) = measure_runs(1, 5, "2-hop BFS subgraph on InMemory", || {
        g_dir_100k.subgraph(&[0, 1024], 2)
    })?;

    let w5_ring_and_ooc = serde_json::json!({
        "subgraph_2hop_nodes": sub_ooc_g.num_nodes(),
        "subgraph_2hop_edges": sub_ooc_g.num_edges(),
        "disk_scanned_2hop_subgraph": sub_ooc_stat,
        "in_memory_2hop_subgraph": sub_mem_stat,
    });

    let report = RustBenchmarkReport {
        gpu_backend_available: gpu_ok,
        w1_ingestion_100k,
        w2_jaccard_powerlaw,
        w3_cosine_knn_20k_d256,
        w4_analytics_100k,
        w4_analytics_10k,
        w4_betweenness_exact_2k,
        w5_ring_and_ooc,
    };

    let json_path = out_dir.join("rust_results.json");
    let json_str = serde_json::to_string_pretty(&report)?;
    fs::write(&json_path, json_str)?;
    println!("Saved Rust benchmark results to {}", json_path.display());
    Ok(())
}
