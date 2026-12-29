//! Community detection and cohesive subgraph algorithms:
//! - `leiden`: Multi-level parallel community clustering supporting both **Modularity ($Q$)** and **Constant Potts Model (`CPM`)** with connected-subcommunity refinement.
//! - `louvain`: Fast greedy multi-level modularity clustering.
//! - `lpa`: Parallel semi-synchronous weighted Label Propagation with min-label tie breaking (`CPU` + `Out-of-Core`).
//! - `k_core`: Batagelj-Zaversnik $O(N + |E|)$ linear radix-bin peeling (`CPU`) + streaming peeling (`Out-of-Core`).
//! - `triangles` & `clustering_coefficient`: Degree-Ordered DAG Wedge Intersection in $O(|E|^{1.5})$.

use rayon::prelude::*;
pub use tg_backend::{CommunityResult, QualityObjective, TriangleResult, compact_labels_inplace};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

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
// 2. WEIGHTED LABEL PROPAGATION
// ============================================================================

mod lpa;
pub use lpa::{compute_lpa_cpu_rayon, compute_lpa_ooc_stream};
use tg_backend::symmetric::{self as stream, column};

// ============================================================================
// 3. K-CORE DECOMPOSITION: BATAGELJ-ZAVERSNIK O(N + |E|) & OUT-OF-CORE
// ============================================================================

/// Batagelj-Zaversnik $O(N + |E|)$ linear-time radix-bin K-Core decomposition (`*_cpu_rayon`).
pub fn compute_k_core_cpu(graph: &CsrGraph) -> Result<Vec<u32>> {
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    let budget = graph.resource_budget();
    let _output = budget.reserve_output::<u32>(n)?;
    let _seen = budget.reserve_output::<u32>(n)?;
    let incoming = graph.directed.then(|| graph.incoming_csc()).transpose()?;
    let mut seen = column(n, u32::MAX)?;
    let mut degrees = column(n, 0u32)?;
    let neighbors = |u: usize| {
        let out = &graph.indices[graph.indptr[u] as usize..graph.indptr[u + 1] as usize];
        let reverse = incoming
            .as_ref()
            .map_or(&[][..], |csc| &csc.srcs[csc.indptr[u]..csc.indptr[u + 1]]);
        out.iter()
            .chain(reverse)
            .map(|&v| v as usize)
            .filter(move |&v| v != u)
    };
    for (u, degree) in degrees.iter_mut().enumerate() {
        for v in neighbors(u) {
            if seen[v] != u as u32 {
                seen[v] = u as u32;
                *degree += 1;
            }
        }
    }
    let max_degree = degrees.iter().copied().max().unwrap_or_default();
    let _scratch = budget.reserve_output::<u32>(n * 2 + max_degree as usize + 1)?;
    let mut buckets = tg_backend::k_core::Buckets::new(n, max_degree)?;
    buckets.reset(&degrees);
    seen.fill(u32::MAX);
    for i in 0..n {
        let u = buckets.at(i);
        let k = degrees[u];
        for v in neighbors(u) {
            if seen[v] != u as u32 {
                seen[v] = u as u32;
                buckets.remove_neighbor(&mut degrees, v, k);
            }
        }
    }
    Ok(degrees)
}

/// Peel by active simple degree. When a level is exhausted, jump to
/// the minimum surviving degree instead of scanning every empty level.
pub fn compute_k_core_ooc_stream(catalog: &DiskGraphCatalog) -> Result<Vec<u32>> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    let budget = catalog.resource_budget();
    let _output = budget.reserve_output::<u32>(n)?;
    let _seen = budget.reserve_output::<u32>(n)?;
    let mut core = column(n, u32::MAX)?;
    let mut seen = column(n, u32::MAX)?;
    let mut rows = stream::Rows::new(catalog)?;
    let mut remaining = n;
    let mut k = 0;
    while remaining > 0 {
        seen.fill(u32::MAX);
        let before = remaining;
        let mut min = u32::MAX;
        rows.visit(|u, indices, _, incoming| {
            if core[u] != u32::MAX {
                return Ok(());
            }
            let mut degree = 0u32;
            let mut count = |v: u32| {
                let v = v as usize;
                if u != v && core[v] == u32::MAX && seen[v] != u as u32 {
                    seen[v] = u as u32;
                    degree += 1;
                }
            };
            for &v in indices {
                count(v);
            }
            if let Some(reverse) = incoming {
                reverse.visit(u, |v, _| count(v))?;
            }
            if degree <= k {
                core[u] = k;
                remaining -= 1;
            } else {
                min = min.min(degree);
            }
            Ok(())
        })?;
        if remaining == before {
            if min == u32::MAX {
                return Err(Error::InvalidArgument("incomplete disk rows".into()));
            }
            k = min;
        }
    }
    Ok(core)
}

mod triangles;
pub(crate) use triangles::compute_triangles_ooc_stream;
pub use triangles::{CpuIntersection, compute_triangles_cpu_rayon};
