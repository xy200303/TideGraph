//! Deterministic synthetic graph, bipartite power-law feature, dense vector, and pathological builders.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use tidegraph::{self as tg, FeatureSet, Graph, Result};

pub type EdgeList = Vec<(u32, u32, f32)>;

pub fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn next_f64(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) / ((1_u64 << 53) as f64)
}

pub fn build_clustered_homophily_graph(
    n: usize,
    seed: u64,
) -> tg::Result<(Graph, Vec<f64>, usize)> {
    let groups: Vec<u16> = (0..n).map(|i| (i % 8) as u16).collect();
    let mut rng = seed;
    let cov: Vec<f64> = (0..n)
        .map(|i| ((i % 8) as f64) * 0.25 + (next_f64(&mut rng) - 0.5) * 0.4)
        .collect();

    let mut edges: Vec<(u32, u32, f32, u16, i64)> = Vec::with_capacity(n * 8);
    let mut seen: HashSet<(u32, u32)> = HashSet::with_capacity(n * 8);
    let mut seq = 1_i64;

    for u in 0..n {
        // Local intra-cluster triadic links
        for step in 1..=10 {
            let v = (u + step * 8) % n;
            if u < v && next_f64(&mut rng) < 0.42 && seen.insert((u as u32, v as u32)) {
                edges.push((u as u32, v as u32, 1.0, 1, seq));
                seq += 1;
            }
        }
        // Long-range cross-cluster bridges
        for _ in 0..2 {
            let v = (next_u64(&mut rng) as usize) % n;
            if u != v && next_f64(&mut rng) < 0.35 {
                let pair = if u < v {
                    (u as u32, v as u32)
                } else {
                    (v as u32, u as u32)
                };
                if seen.insert(pair) {
                    edges.push((pair.0, pair.1, 1.0, 1, seq));
                    seq += 1;
                }
            }
        }
    }
    let num_undir_edges = edges.len();
    let g = tg::import_typed_edges(Some(n), &edges, Some(groups), false)?;
    Ok((g, cov, num_undir_edges))
}

pub fn build_scale_free_edges(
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
pub fn build_combinatorial_edges(num_nodes: usize, seed: u64) -> (EdgeList, EdgeList, EdgeList) {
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

pub fn build_powerlaw_features(num_nodes: usize, seed: u64) -> Result<FeatureSet> {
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

pub fn build_sbm_edges(mu: f32, seed: u64) -> (usize, Vec<u32>, EdgeList) {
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
    (num_nodes, ground_truth, edges)
}

/// Generates a deterministic Barabasi-Albert preferential-attachment directed scale-free graph
/// (`num_nodes` vertices, `m_attach` outgoing edges per vertex after an initial clique of `m_attach + 1`),
/// writing `src,dst,weight` CSV to `csv_path` and returning `(edges, num_edges)`.
pub fn generate_scale_free_csv(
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
pub fn generate_bipartite_powerlaw_csv(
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
pub fn generate_dense_vectors_bin(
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

pub fn build_star_50k() -> Result<Graph> {
    let mut star_edges = Vec::with_capacity(99_998);
    for leaf in 1..50_000_u32 {
        star_edges.push((0, leaf, 1.0));
        star_edges.push((leaf, 0, 1.0));
    }
    tg::import_edges(Some(50_000), &star_edges, true)
}

pub fn build_barbell_2xk120() -> Result<Graph> {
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
    tg::import_edges(Some(240), &barbell_edges, true)
}

pub fn build_bipartite_20kx20k() -> Result<Graph> {
    let mut rng = 0xB1FA_2717_u64;
    let mut bip_edges = Vec::with_capacity(200_000);
    for _ in 0..100_000 {
        let u = (next_u64(&mut rng) % 20_000) as u32;
        let v = 20_000 + (next_u64(&mut rng) % 20_000) as u32;
        bip_edges.push((u, v, 1.0));
        bip_edges.push((v, u, 1.0));
    }
    tg::import_edges(Some(40_000), &bip_edges, true)
}

pub fn build_lollipop_k100_10k() -> Result<Graph> {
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
    tg::import_edges(Some(10_100), &lolli_edges, true)
}

pub fn build_grid_2d(rows: u32, cols: u32) -> Result<Graph> {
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
    tg::import_edges(Some((rows * cols) as usize), &grid_edges, true)
}

pub fn build_archipelago_50k() -> Result<Graph> {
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
    tg::import_edges(Some(50_000), &arch_edges, true)
}

pub fn build_onion_core_5k() -> Result<Graph> {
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
    tg::import_edges(Some(5_000), &onion_edges, true)
}
