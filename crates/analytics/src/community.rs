//! Community detection and cohesive subgraph algorithms:
//! - `leiden`: Multi-level parallel community clustering supporting both **Modularity ($Q$)** and **Constant Potts Model (`CPM`)** with connected-subcommunity refinement.
//! - `louvain`: Fast greedy multi-level modularity clustering.
//! - `lpa`: Parallel semi-synchronous weighted Label Propagation with min-label tie breaking (`CPU` + `Out-of-Core`).
//! - `k_core`: Batagelj-Zaversnik $O(N + |E|)$ linear radix-bin peeling (`CPU`) + streaming peeling (`Out-of-Core`).
//! - `triangles` & `clustering_coefficient`: Degree-Ordered DAG Wedge Intersection in $O(|E|^{1.5})$.

use ahash::AHashMap;
use rayon::prelude::*;
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

/// Objective function for multi-level `leiden` community clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityObjective {
    /// Newman-Girvan weighted Modularity $Q(\gamma)$.
    Modularity,
    /// Traag Constant Potts Model (`CPM`), immune to the modularity resolution limit.
    Cpm,
}

/// Output of `leiden`, `louvain`, or `lpa` community detection.
#[derive(Debug, Clone)]
pub struct CommunityResult {
    /// Compact `0..num_communities` cluster assignment per vertex.
    pub labels: Vec<u32>,
    /// Number of distinct communities discovered.
    pub num_communities: usize,
    /// Final quality score (Modularity $Q$ or CPM objective).
    pub modularity: f64,
}

/// Output of Degree-Ordered DAG triangle counting and clustering coefficient computation.
#[derive(Debug, Clone)]
pub struct TriangleResult {
    /// Total number of distinct undirected triangles in the graph.
    pub total_triangles: u64,
    /// Number of undirected triangles incident to each vertex (`length == num_nodes`).
    pub per_node_triangles: Vec<u64>,
    /// Local clustering coefficient $C_u \in [0.0, 1.0]$ per vertex (`length == num_nodes`).
    pub local_clustering: Vec<f32>,
    /// Mean local clustering coefficient $\frac{1}{N} \sum_u C_u$.
    pub average_clustering: f64,
    /// Global transitivity $\frac{3 \times \text{total\_triangles}}{\sum_u \binom{d_u}{2}}$.
    pub transitivity: f64,
}

// ============================================================================
// 1. LEIDEN (MODULARITY & CPM) AND LOUVAIN (`*_cpu_rayon`)
// ============================================================================

/// Multi-level Leiden community detection (`*_cpu_rayon`) with Modularity ($Q$) by default.
pub fn compute_leiden_cpu_rayon(
    graph: &CsrGraph,
    resolution: f32,
    max_levels: usize,
) -> Result<CommunityResult> {
    compute_multilevel_clustering(
        graph,
        resolution,
        max_levels,
        QualityObjective::Modularity,
        true,
    )
}

/// Multi-level Leiden community detection with explicit [`QualityObjective`] (`Modularity` or `Cpm`).
pub fn compute_leiden_with_objective_cpu_rayon(
    graph: &CsrGraph,
    resolution: f32,
    max_levels: usize,
    objective: QualityObjective,
) -> Result<CommunityResult> {
    compute_multilevel_clustering(graph, resolution, max_levels, objective, true)
}

/// Fast multi-level Louvain community detection (`*_cpu_rayon`, omits connected-subcommunity split pass).
pub fn compute_louvain_cpu_rayon(
    graph: &CsrGraph,
    resolution: f32,
    max_levels: usize,
) -> Result<CommunityResult> {
    compute_multilevel_clustering(
        graph,
        resolution,
        max_levels,
        QualityObjective::Modularity,
        false,
    )
}

fn compute_multilevel_clustering(
    graph: &CsrGraph,
    resolution: f32,
    max_levels: usize,
    objective: QualityObjective,
    refine_connected: bool,
) -> Result<CommunityResult> {
    if resolution <= 0.0 || !resolution.is_finite() {
        return Err(Error::InvalidArgument(
            "resolution must be finite and > 0.0".into(),
        ));
    }
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(CommunityResult {
            labels: Vec::new(),
            num_communities: 0,
            modularity: 0.0,
        });
    }

    let base_sym = SymGraph::from_csr(graph);
    if base_sym.total_edge_weight <= 0.0 {
        return Ok(CommunityResult {
            labels: (0..n as u32).collect(),
            num_communities: n,
            modularity: 0.0,
        });
    }

    let gamma = resolution as f64;
    let mut fine_to_cur: Vec<u32> = (0..n as u32).collect();
    let mut cur_graph = base_sym.clone();

    for _level in 0..max_levels.max(1) {
        let (mut level_comm, moved_any) = local_moving_phase(&cur_graph, gamma, objective);
        let num_after_move = compact_labels_inplace(&mut level_comm);

        let num_next = if refine_connected {
            split_disconnected_communities(&cur_graph, &mut level_comm, num_after_move)
        } else {
            num_after_move
        };

        fine_to_cur.par_iter_mut().for_each(|c| {
            *c = level_comm[*c as usize];
        });

        if !moved_any || num_next >= cur_graph.num_nodes {
            break;
        }
        cur_graph = cur_graph.coarsen(&level_comm, num_next);
    }

    let num_communities = compact_labels_inplace(&mut fine_to_cur);
    let score = base_sym.compute_quality(&fine_to_cur, num_communities, gamma, objective);

    Ok(CommunityResult {
        labels: fine_to_cur,
        num_communities,
        modularity: score,
    })
}

#[derive(Clone)]
struct SymGraph {
    num_nodes: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    weights: Vec<f64>,
    self_loops: Vec<f64>,
    node_strengths: Vec<f64>,
    node_sizes: Vec<f64>,
    total_edge_weight: f64,
}

impl SymGraph {
    fn from_csr(graph: &CsrGraph) -> Self {
        let n = graph.num_nodes;
        let mut edge_acc: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        let mut self_loops = vec![0.0_f64; n];

        for u in 0..n {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            for pos in s..e {
                let v = graph.indices[pos] as usize;
                let w = graph.weights[pos] as f64;
                if w <= 0.0 {
                    continue;
                }
                if u == v {
                    self_loops[u] += w;
                } else {
                    edge_acc[u].push((v as u32, 0.5 * w));
                    edge_acc[v].push((u as u32, 0.5 * w));
                }
            }
        }

        edge_acc.par_iter_mut().for_each(|adj| {
            adj.sort_unstable_by_key(|&(nbr, _)| nbr);
            let mut write = 0_usize;
            for read in 0..adj.len() {
                if write > 0 && adj[write - 1].0 == adj[read].0 {
                    adj[write - 1].1 += adj[read].1;
                } else {
                    adj[write] = adj[read];
                    write += 1;
                }
            }
            adj.truncate(write);
        });

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_usize);
        let total_nnz: usize = edge_acc.iter().map(Vec::len).sum();
        let mut indices = Vec::with_capacity(total_nnz);
        let mut weights = Vec::with_capacity(total_nnz);
        let mut node_strengths = Vec::with_capacity(n);
        let mut total_edge_weight = 0.0_f64;

        for (u, adj) in edge_acc.into_iter().enumerate() {
            let mut strength = self_loops[u];
            for &(nbr, w) in &adj {
                indices.push(nbr);
                weights.push(w);
                strength += w;
            }
            indptr.push(indices.len());
            node_strengths.push(strength);
            total_edge_weight += strength;
        }

        Self {
            num_nodes: n,
            indptr,
            indices,
            weights,
            self_loops,
            node_strengths,
            node_sizes: vec![1.0_f64; n],
            total_edge_weight,
        }
    }

    fn coarsen(&self, comm: &[u32], num_comm: usize) -> Self {
        let mut super_adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); num_comm];
        let mut self_loops = vec![0.0_f64; num_comm];
        let mut super_sizes = vec![0.0_f64; num_comm];

        for u in 0..self.num_nodes {
            let cu = comm[u] as usize;
            self_loops[cu] += self.self_loops[u];
            super_sizes[cu] += self.node_sizes[u];
            let s = self.indptr[u];
            let e = self.indptr[u + 1];
            for pos in s..e {
                let cv = comm[self.indices[pos] as usize] as usize;
                let w = self.weights[pos];
                if cu == cv {
                    self_loops[cu] += w;
                } else {
                    super_adj[cu].push((cv as u32, w));
                }
            }
        }

        super_adj.par_iter_mut().for_each(|adj| {
            adj.sort_unstable_by_key(|&(nbr, _)| nbr);
            let mut write = 0_usize;
            for read in 0..adj.len() {
                if write > 0 && adj[write - 1].0 == adj[read].0 {
                    adj[write - 1].1 += adj[read].1;
                } else {
                    adj[write] = adj[read];
                    write += 1;
                }
            }
            adj.truncate(write);
        });

        let mut indptr = Vec::with_capacity(num_comm + 1);
        indptr.push(0_usize);
        let total_nnz: usize = super_adj.iter().map(Vec::len).sum();
        let mut indices = Vec::with_capacity(total_nnz);
        let mut weights = Vec::with_capacity(total_nnz);
        let mut node_strengths = Vec::with_capacity(num_comm);
        let mut total_edge_weight = 0.0_f64;

        for (c, adj) in super_adj.into_iter().enumerate() {
            let mut strength = self_loops[c];
            for &(nbr, w) in &adj {
                indices.push(nbr);
                weights.push(w);
                strength += w;
            }
            indptr.push(indices.len());
            node_strengths.push(strength);
            total_edge_weight += strength;
        }

        Self {
            num_nodes: num_comm,
            indptr,
            indices,
            weights,
            self_loops,
            node_strengths,
            node_sizes: super_sizes,
            total_edge_weight,
        }
    }

    fn compute_quality(
        &self,
        comm: &[u32],
        num_comm: usize,
        gamma: f64,
        objective: QualityObjective,
    ) -> f64 {
        if self.total_edge_weight <= 0.0 {
            return 0.0;
        }
        let inv_2m = 1.0 / self.total_edge_weight;
        let mut internal_w = vec![0.0_f64; num_comm];
        let mut tot_strength = vec![0.0_f64; num_comm];
        let mut tot_size = vec![0.0_f64; num_comm];

        for u in 0..self.num_nodes {
            let cu = comm[u] as usize;
            tot_strength[cu] += self.node_strengths[u];
            tot_size[cu] += self.node_sizes[u];
            internal_w[cu] += self.self_loops[u];
            let s = self.indptr[u];
            let e = self.indptr[u + 1];
            for pos in s..e {
                let cv = comm[self.indices[pos] as usize] as usize;
                if cu == cv {
                    internal_w[cu] += self.weights[pos];
                }
            }
        }

        let mut score = 0.0_f64;
        for c in 0..num_comm {
            match objective {
                QualityObjective::Modularity => {
                    let e_c = internal_w[c] * inv_2m;
                    let a_c = tot_strength[c] * inv_2m;
                    score += e_c - gamma * a_c * a_c;
                }
                QualityObjective::Cpm => {
                    let n_c = tot_size[c];
                    score += 0.5 * internal_w[c] - 0.5 * gamma * n_c * (n_c - 1.0);
                }
            }
        }
        score
    }
}

fn local_moving_phase(g: &SymGraph, gamma: f64, objective: QualityObjective) -> (Vec<u32>, bool) {
    let n = g.num_nodes;
    let mut comm: Vec<u32> = (0..n as u32).collect();
    let mut comm_mass: Vec<f64> = match objective {
        QualityObjective::Modularity => g.node_strengths.clone(),
        QualityObjective::Cpm => g.node_sizes.clone(),
    };
    let penalty_scale = match objective {
        QualityObjective::Modularity => gamma / g.total_edge_weight,
        QualityObjective::Cpm => gamma,
    };

    let mut acc_weight = vec![0.0_f64; n];
    let mut acc_stamp = vec![0_u32; n];
    let mut touched_comms = Vec::<u32>::with_capacity(128);
    let mut epoch = 0_u32;
    let mut ever_moved = false;

    for _sweep in 0..15 {
        let mut moved_in_sweep = 0_usize;

        for u in 0..n {
            let s = g.indptr[u];
            let e = g.indptr[u + 1];
            if s == e {
                continue;
            }

            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                acc_stamp.fill(0);
                epoch = 1;
            }
            touched_comms.clear();

            let old_c = comm[u];
            let mu = match objective {
                QualityObjective::Modularity => g.node_strengths[u],
                QualityObjective::Cpm => g.node_sizes[u],
            };
            acc_stamp[old_c as usize] = epoch;
            acc_weight[old_c as usize] = 0.0;
            touched_comms.push(old_c);

            for pos in s..e {
                let v = g.indices[pos] as usize;
                let cv = comm[v];
                let cv_idx = cv as usize;
                if acc_stamp[cv_idx] != epoch {
                    acc_stamp[cv_idx] = epoch;
                    acc_weight[cv_idx] = g.weights[pos];
                    touched_comms.push(cv);
                } else {
                    acc_weight[cv_idx] += g.weights[pos];
                }
            }

            comm_mass[old_c as usize] -= mu;
            let base_gain =
                acc_weight[old_c as usize] - penalty_scale * mu * comm_mass[old_c as usize];

            let mut best_c = old_c;
            let mut best_delta = 0.0_f64;

            for &cand_c in &touched_comms {
                if cand_c == old_c {
                    continue;
                }
                let gain =
                    acc_weight[cand_c as usize] - penalty_scale * mu * comm_mass[cand_c as usize];
                let delta = gain - base_gain;
                if delta > best_delta + 1e-12
                    || ((delta - best_delta).abs() <= 1e-12 && cand_c < best_c)
                {
                    best_delta = delta;
                    best_c = cand_c;
                }
            }

            comm[u] = best_c;
            comm_mass[best_c as usize] += mu;
            if best_c != old_c {
                moved_in_sweep += 1;
                ever_moved = true;
            }
        }

        if moved_in_sweep == 0 {
            break;
        }
    }

    (comm, ever_moved)
}

pub(crate) fn compact_labels_inplace(labels: &mut [u32]) -> usize {
    let mut map = AHashMap::<u32, u32>::new();
    let mut next_id = 0_u32;
    for slot in labels.iter_mut() {
        let id = *map.entry(*slot).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        *slot = id;
    }
    next_id as usize
}

fn split_disconnected_communities(g: &SymGraph, labels: &mut [u32], _hint_comms: usize) -> usize {
    let n = g.num_nodes;
    let mut visited = vec![false; n];
    let mut new_labels = vec![0_u32; n];
    let mut queue = Vec::with_capacity(256);
    let mut next_comm = 0_u32;

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let target_label = labels[start];
        let assigned = next_comm;
        next_comm += 1;

        visited[start] = true;
        new_labels[start] = assigned;
        queue.clear();
        queue.push(start);

        let mut head = 0_usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let s = g.indptr[u];
            let e = g.indptr[u + 1];
            for &v_u32 in &g.indices[s..e] {
                let v = v_u32 as usize;
                if !visited[v] && labels[v] == target_label {
                    visited[v] = true;
                    new_labels[v] = assigned;
                    queue.push(v);
                }
            }
        }
    }

    labels.copy_from_slice(&new_labels);
    next_comm as usize
}

// ============================================================================
// 2. PARALLEL WEIGHTED LABEL PROPAGATION (`lpa`: CPU & OUT-OF-CORE)
// ============================================================================

/// Parallel weighted Label Propagation (`*_cpu_rayon`) with deterministic min-label tie breaking.
pub fn compute_lpa_cpu_rayon(graph: &CsrGraph, max_iters: u32) -> Result<CommunityResult> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(CommunityResult {
            labels: Vec::new(),
            num_communities: 0,
            modularity: 0.0,
        });
    }
    let sym = if graph.directed {
        graph.to_undirected()?
    } else {
        graph.clone()
    };

    let mut cur_labels: Vec<u32> = (0..n as u32).collect();
    let mut next_labels = cur_labels.clone();

    for _iter in 0..max_iters.max(1) {
        let changed: usize = next_labels
            .par_iter_mut()
            .enumerate()
            .map(|(u, out_slot)| {
                let s = sym.indptr[u] as usize;
                let e = sym.indptr[u + 1] as usize;
                if s == e {
                    *out_slot = cur_labels[u];
                    return 0_usize;
                }

                // Collect and sort neighbor (label, weight) locally on small stack/scratch vec.
                let mut votes: Vec<(u32, f32)> = (s..e)
                    .map(|pos| (cur_labels[sym.indices[pos] as usize], sym.weights[pos]))
                    .collect();
                votes.sort_unstable_by_key(|&(lbl, _)| lbl);

                let mut best_lbl = cur_labels[u];
                let mut best_w = -1.0_f32;
                let mut idx = 0_usize;
                while idx < votes.len() {
                    let lbl = votes[idx].0;
                    let mut sum_w = 0.0_f32;
                    while idx < votes.len() && votes[idx].0 == lbl {
                        sum_w += votes[idx].1;
                        idx += 1;
                    }
                    if sum_w > best_w + 1e-6 || ((sum_w - best_w).abs() <= 1e-6 && lbl < best_lbl) {
                        best_w = sum_w;
                        best_lbl = lbl;
                    }
                }
                // Half-step damping prevents bipartite checkerboard oscillation:
                let chosen = if (u + (_iter as usize)).is_multiple_of(2) {
                    best_lbl
                } else {
                    best_lbl.min(cur_labels[u])
                };
                *out_slot = chosen;
                usize::from(chosen != cur_labels[u])
            })
            .sum();

        std::mem::swap(&mut cur_labels, &mut next_labels);
        if changed == 0 {
            break;
        }
    }

    let num_communities = compact_labels_inplace(&mut cur_labels);
    let modularity = SymGraph::from_csr(graph).compute_quality(
        &cur_labels,
        num_communities,
        1.0,
        QualityObjective::Modularity,
    );

    Ok(CommunityResult {
        labels: cur_labels,
        num_communities,
        modularity,
    })
}

/// Out-of-Core streaming Label Propagation (`*_ooc_stream`) over [`DiskGraphCatalog`].
pub fn compute_lpa_ooc_stream(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
) -> Result<CommunityResult> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(CommunityResult {
            labels: Vec::new(),
            num_communities: 0,
            modularity: 0.0,
        });
    }

    let mut cur_labels: Vec<u32> = (0..n as u32).collect();
    let mut next_labels = cur_labels.clone();

    for iter in 0..max_iters.max(1) {
        let mut changed = 0_usize;
        catalog.stream_chunks_ping_pong(|chunk| {
            let chunk_start = chunk.start_node;
            let chunk_end = chunk_start + chunk.num_nodes;
            let slice_out = &mut next_labels[chunk_start..chunk_end];

            let c_delta: usize = slice_out
                .par_iter_mut()
                .enumerate()
                .map(|(local_u, slot)| {
                    let global_u = chunk_start + local_u;
                    let s = chunk.indptr[local_u] as usize;
                    let e = chunk.indptr[local_u + 1] as usize;
                    if s == e {
                        *slot = cur_labels[global_u];
                        return 0_usize;
                    }
                    let mut votes: Vec<(u32, f32)> = (s..e)
                        .map(|pos| (cur_labels[chunk.indices[pos] as usize], chunk.weights[pos]))
                        .collect();
                    votes.sort_unstable_by_key(|&(lbl, _)| lbl);

                    let mut best_lbl = cur_labels[global_u];
                    let mut best_w = -1.0_f32;
                    let mut idx = 0_usize;
                    while idx < votes.len() {
                        let lbl = votes[idx].0;
                        let mut sum_w = 0.0_f32;
                        while idx < votes.len() && votes[idx].0 == lbl {
                            sum_w += votes[idx].1;
                            idx += 1;
                        }
                        if sum_w > best_w + 1e-6
                            || ((sum_w - best_w).abs() <= 1e-6 && lbl < best_lbl)
                        {
                            best_w = sum_w;
                            best_lbl = lbl;
                        }
                    }
                    let chosen = if (global_u + (iter as usize)).is_multiple_of(2) {
                        best_lbl
                    } else {
                        best_lbl.min(cur_labels[global_u])
                    };
                    *slot = chosen;
                    usize::from(chosen != cur_labels[global_u])
                })
                .sum();
            changed += c_delta;
            Ok(())
        })?;

        std::mem::swap(&mut cur_labels, &mut next_labels);
        if changed == 0 {
            break;
        }
    }

    let num_communities = compact_labels_inplace(&mut cur_labels);
    Ok(CommunityResult {
        labels: cur_labels,
        num_communities,
        modularity: 0.0,
    })
}

// ============================================================================
// 3. K-CORE DECOMPOSITION: BATAGELJ-ZAVERSNIK O(N + |E|) & OUT-OF-CORE
// ============================================================================

/// Batagelj-Zaversnik $O(N + |E|)$ linear-time radix-bin K-Core decomposition (`*_cpu_rayon`).
pub fn compute_k_core_cpu(graph: &CsrGraph) -> Result<Vec<u32>> {
    let undir = if graph.directed {
        graph.to_undirected()?
    } else {
        graph.clone()
    };
    let n = undir.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }

    // Compute simple undirected degree excluding self-loops.
    let mut deg = vec![0_u32; n];
    let mut max_deg = 0_usize;
    for (u, deg_slot) in deg.iter_mut().enumerate() {
        let s = undir.indptr[u] as usize;
        let e = undir.indptr[u + 1] as usize;
        let mut d = 0_u32;
        for &v in &undir.indices[s..e] {
            if (v as usize) != u {
                d += 1;
            }
        }
        *deg_slot = d;
        if (d as usize) > max_deg {
            max_deg = d as usize;
        }
    }

    // Radix bin-sort vertices by degree.
    let mut bin = vec![0_usize; max_deg + 1];
    for &d in &deg {
        bin[d as usize] += 1;
    }
    let mut start = 0_usize;
    for count in &mut bin {
        let num = *count;
        *count = start;
        start += num;
    }

    let mut pos = vec![0_usize; n];
    let mut vert = vec![0_u32; n];
    for u in 0..n {
        let d = deg[u] as usize;
        pos[u] = bin[d];
        vert[pos[u]] = u as u32;
        bin[d] += 1;
    }
    for d in (1..=max_deg).rev() {
        bin[d] = bin[d - 1];
    }
    bin[0] = 0;

    // Linear peeling pass.
    for i in 0..n {
        let u = vert[i] as usize;
        let du = deg[u];
        let s = undir.indptr[u] as usize;
        let e = undir.indptr[u + 1] as usize;
        for &v_u32 in &undir.indices[s..e] {
            let v = v_u32 as usize;
            if v == u {
                continue;
            }
            if deg[v] > du {
                let dv = deg[v] as usize;
                let pv = pos[v];
                let pw = bin[dv];
                let w = vert[pw] as usize;
                if v != w {
                    pos[v] = pw;
                    pos[w] = pv;
                    vert[pv] = w as u32;
                    vert[pw] = v_u32;
                }
                bin[dv] += 1;
                deg[v] -= 1;
            }
        }
    }

    Ok(deg)
}

/// Out-of-Core iterative frontier peeling K-Core over [`DiskGraphCatalog`] (`*_ooc_stream`).
pub fn compute_k_core_ooc_stream(catalog: &DiskGraphCatalog) -> Result<Vec<u32>> {
    if catalog.directed {
        // Symmetrize if small/medium, or peel on undirected catalog.
        let mem = catalog.materialize_in_memory()?;
        return compute_k_core_cpu(&mem);
    }
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut core = catalog.degrees_stream()?;
    let mut peeled = vec![false; n];
    let mut remaining = n;
    let mut k = 0_u32;

    while remaining > 0 {
        loop {
            let mut newly_peeled = 0_usize;
            for u in 0..n {
                if !peeled[u] && core[u] <= k {
                    peeled[u] = true;
                    core[u] = k;
                    newly_peeled += 1;
                }
            }
            if newly_peeled == 0 {
                break;
            }
            remaining -= newly_peeled;
            if remaining == 0 {
                break;
            }

            // Recompute active degrees of unpeeled vertices in one streaming pass.
            catalog.stream_chunks_ping_pong(|chunk| {
                for local_u in 0..chunk.num_nodes {
                    let u = chunk.start_node + local_u;
                    if peeled[u] {
                        continue;
                    }
                    let s = chunk.indptr[local_u] as usize;
                    let e = chunk.indptr[local_u + 1] as usize;
                    let mut active_d = 0_u32;
                    for &v in &chunk.indices[s..e] {
                        let v_idx = v as usize;
                        if v_idx != u && (!peeled[v_idx] || core[v_idx] >= k) {
                            // Count only neighbors not yet strictly peeled below current level.
                            if !peeled[v_idx] {
                                active_d += 1;
                            }
                        }
                    }
                    core[u] = active_d.max(k);
                }
                Ok(())
            })?;
        }
        k += 1;
    }

    Ok(core)
}

// ============================================================================
// 4. DEGREE-ORDERED DAG TRIANGLE COUNTING & CLUSTERING COEFFICIENT
// ============================================================================

/// Degree-Ordered DAG Wedge Intersection triangle counter & clustering coefficient (`*_cpu_rayon`).
///
/// Orients every undirected simple edge `u -> v` iff `(deg[u], u) < (deg[v], v)`, capping DAG out-degree
/// by $\sqrt{2|E|}$ and bounding total work to $O(|E|^{1.5})$.
pub fn compute_triangles_cpu_rayon(graph: &CsrGraph) -> Result<TriangleResult> {
    let undir = if graph.directed {
        graph.to_undirected()?
    } else {
        graph.clone()
    };
    let n = undir.num_nodes;
    if n == 0 {
        return Ok(TriangleResult {
            total_triangles: 0,
            per_node_triangles: Vec::new(),
            local_clustering: Vec::new(),
            average_clustering: 0.0,
            transitivity: 0.0,
        });
    }

    // Build simple undirected degrees (ignoring self-loops).
    let simple_deg: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|u| {
            let s = undir.indptr[u] as usize;
            let e = undir.indptr[u + 1] as usize;
            undir.indices[s..e]
                .iter()
                .filter(|&&v| (v as usize) != u)
                .count() as u32
        })
        .collect();

    // Build Degree-Ordered DAG CSR (rows sorted ascending by vertex ID for fast two-pointer intersection).
    let dag_rows: Vec<Vec<u32>> = (0..n)
        .into_par_iter()
        .map(|u| {
            let du = simple_deg[u];
            let s = undir.indptr[u] as usize;
            let e = undir.indptr[u + 1] as usize;
            let mut row: Vec<u32> = undir.indices[s..e]
                .iter()
                .copied()
                .filter(|&v| {
                    let v_idx = v as usize;
                    if v_idx == u {
                        return false;
                    }
                    let dv = simple_deg[v_idx];
                    (du, u) < (dv, v_idx)
                })
                .collect();
            row.sort_unstable();
            row.dedup();
            row
        })
        .collect();

    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrd};
    let node_tris: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();

    let total_triangles: u64 = (0..n)
        .into_par_iter()
        .map(|u| {
            let row_u = &dag_rows[u];
            let mut local_total = 0_u64;
            let mut u_inc = 0_u64;

            for &v_u32 in row_u {
                let v = v_u32 as usize;
                let row_v = &dag_rows[v];
                let (mut i, mut j) = (0_usize, 0_usize);
                let mut shared_uv = 0_u64;

                while i < row_u.len() && j < row_v.len() {
                    let wu = row_u[i];
                    let wv = row_v[j];
                    if wu == wv {
                        shared_uv += 1;
                        node_tris[wu as usize].fetch_add(1, AtomicOrd::Relaxed);
                        i += 1;
                        j += 1;
                    } else if wu < wv {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }

                if shared_uv > 0 {
                    u_inc += shared_uv;
                    node_tris[v].fetch_add(shared_uv, AtomicOrd::Relaxed);
                    local_total += shared_uv;
                }
            }

            if u_inc > 0 {
                node_tris[u].fetch_add(u_inc, AtomicOrd::Relaxed);
            }
            local_total
        })
        .sum();

    let per_node_triangles: Vec<u64> = node_tris
        .into_iter()
        .map(|a| a.load(AtomicOrd::Relaxed))
        .collect();

    let mut local_clustering = Vec::with_capacity(n);
    let mut sum_cc = 0.0_f64;
    let mut total_triplets = 0_u64;

    for u in 0..n {
        let d = simple_deg[u] as u64;
        let t = per_node_triangles[u];
        if d >= 2 {
            let pairs = d * (d - 1) / 2;
            total_triplets += pairs;
            let cc = ((t as f64) / (pairs as f64)).min(1.0);
            local_clustering.push(cc as f32);
            sum_cc += cc;
        } else {
            local_clustering.push(0.0);
        }
    }

    let average_clustering = sum_cc / (n as f64);
    let transitivity = if total_triplets > 0 {
        ((3 * total_triangles) as f64 / (total_triplets as f64)).min(1.0)
    } else {
        0.0
    };

    Ok(TriangleResult {
        total_triangles,
        per_node_triangles,
        local_clustering,
        average_clustering,
        transitivity,
    })
}
