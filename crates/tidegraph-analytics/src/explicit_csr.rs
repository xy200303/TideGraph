//! Built-in parallel CSR graph analytics (`*_cpu_rayon`): PageRank, Afforest WCC, and Leiden/Louvain clustering.

use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

use ahash::AHashMap;
use rayon::prelude::*;
use tidegraph_core::{CsrSimGraph, Result, TideGraphError};

/// Result of CSR PageRank computation.
#[derive(Debug, Clone)]
pub struct PageRankResult {
    /// Stationary PageRank score per vertex (sums to `1.0`).
    pub scores: Vec<f32>,
    /// Number of iterations executed.
    pub iterations: u32,
    /// Final $L_1$ residual norm.
    pub residual_l1: f32,
}

/// Result of Leiden / modularity community detection.
#[derive(Debug, Clone)]
pub struct CommunityResult {
    /// Compact `0..num_communities` cluster assignment for each node in the original graph.
    pub labels: Vec<u32>,
    /// Number of distinct communities discovered.
    pub num_communities: usize,
    /// Weighted modularity score $Q \in [-0.5, 1.0]$ at the requested resolution.
    pub modularity: f64,
}

/// Parallel CSR PageRank (`*_cpu_rayon`) with weighted outgoing transitions and zero inner-loop heap allocations.
pub fn compute_pagerank_cpu_rayon(
    graph: &CsrSimGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
) -> Result<PageRankResult> {
    if !(0.0..1.0).contains(&alpha) {
        return Err(TideGraphError::InvalidArgument(format!(
            "alpha {} must lie in [0.0, 1.0)",
            alpha
        )));
    }
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Vec::new(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }

    // Build incoming CSC view once so each iteration performs lock-free parallel Pull without atomics!
    let out_weight_sums: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|u| {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            graph.weights[s..e].iter().copied().sum::<f32>()
        })
        .collect();

    let mut in_counts = vec![0_usize; n];
    for &dst in &graph.indices {
        in_counts[dst as usize] += 1;
    }
    let mut csc_indptr = Vec::with_capacity(n + 1);
    csc_indptr.push(0_usize);
    let mut acc = 0_usize;
    for &c in &in_counts {
        acc += c;
        csc_indptr.push(acc);
    }
    let mut cursor = csc_indptr[..n].to_vec();
    let mut csc_srcs = vec![0_u32; acc];
    let mut csc_norm_w = vec![0.0_f32; acc];

    for (u, &out_sum) in out_weight_sums.iter().enumerate() {
        if out_sum <= 0.0 {
            continue;
        }
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        for pos in s..e {
            let v = graph.indices[pos] as usize;
            let slot = cursor[v];
            csc_srcs[slot] = u as u32;
            csc_norm_w[slot] = graph.weights[pos] / out_sum;
            cursor[v] = slot + 1;
        }
    }

    let inv_n = 1.0 / (n as f32);
    let mut cur_pr = vec![inv_n; n];
    let mut next_pr = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        let dangling_sum: f32 = cur_pr
            .par_iter()
            .zip(out_weight_sums.par_iter())
            .map(|(&pr, &w_sum)| if w_sum <= 0.0 { pr } else { 0.0 })
            .sum();

        let base_teleport = ((1.0 - alpha) + alpha * dangling_sum) * inv_n;

        residual = next_pr
            .par_iter_mut()
            .enumerate()
            .map(|(v, dst_slot)| {
                let s = csc_indptr[v];
                let e = csc_indptr[v + 1];
                let mut incoming = 0.0_f32;
                for pos in s..e {
                    incoming += cur_pr[csc_srcs[pos] as usize] * csc_norm_w[pos];
                }
                let val = base_teleport + alpha * incoming;
                let diff = (val - cur_pr[v]).abs();
                *dst_slot = val;
                diff
            })
            .sum();

        std::mem::swap(&mut cur_pr, &mut next_pr);
        iterations = iter + 1;
        if residual <= tol_l1 {
            break;
        }
    }

    Ok(PageRankResult {
        scores: cur_pr,
        iterations,
        residual_l1: residual,
    })
}

/// Lock-free parallel Afforest / Shiloach-Vishkin Weakly Connected Components (`*_cpu_rayon`).
///
/// Treats every CSR edge `(u, v)` as undirected and returns compact `0..num_components` component labels.
pub fn compute_wcc_cpu_rayon(graph: &CsrSimGraph) -> Vec<u32> {
    let n = graph.num_nodes;
    if n == 0 {
        return Vec::new();
    }

    let parents: Vec<AtomicU32> = (0..n).map(|i| AtomicU32::new(i as u32)).collect();

    // Subgraph sampling round (first 2 neighbors per vertex, Afforest heuristic)
    for neighbor_round in 0..2_usize {
        (0..n).into_par_iter().for_each(|u| {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            if s + neighbor_round < e {
                let v = graph.indices[s + neighbor_round] as usize;
                link_atomic(&parents, u as u32, v as u32);
            }
        });
        compress_atomic(&parents);
    }

    // Find largest sampled component to skip already-unified giant component interiors.
    let mut sample_counts = AHashMap::<u32, usize>::new();
    for p in parents.iter().take(n.min(4096)) {
        *sample_counts
            .entry(p.load(AtomicOrdering::Relaxed))
            .or_insert(0) += 1;
    }
    let giant_root = sample_counts
        .into_iter()
        .max_by_key(|&(_, cnt)| cnt)
        .map(|(root, _)| root);

    // Remaining edges pass.
    (0..n).into_par_iter().for_each(|u| {
        if Some(parents[u].load(AtomicOrdering::Relaxed)) == giant_root {
            // Still must link outgoing edges that reach non-giant vertices:
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            for &v in &graph.indices[(s + 2).min(e)..e] {
                if Some(parents[v as usize].load(AtomicOrdering::Relaxed)) != giant_root {
                    link_atomic(&parents, u as u32, v);
                }
            }
        } else {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            for &v in &graph.indices[(s + 2).min(e)..e] {
                link_atomic(&parents, u as u32, v);
            }
        }
    });
    compress_atomic(&parents);

    // Relabel roots into compact `0..num_components`.
    let mut root_to_id = AHashMap::<u32, u32>::new();
    let mut labels = Vec::with_capacity(n);
    let mut next_id = 0_u32;
    for p in &parents {
        let root = p.load(AtomicOrdering::Relaxed);
        let cid = *root_to_id.entry(root).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        labels.push(cid);
    }
    labels
}

#[inline]
fn link_atomic(parents: &[AtomicU32], mut u: u32, mut v: u32) {
    let mut p1 = parents[u as usize].load(AtomicOrdering::Relaxed);
    let mut p2 = parents[v as usize].load(AtomicOrdering::Relaxed);
    while p1 != p2 {
        let high = p1.max(p2);
        let low = p1.min(p2);
        match parents[high as usize].compare_exchange_weak(
            high,
            low,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => {
                p1 = parents[actual as usize].load(AtomicOrdering::Relaxed);
                p2 = parents[low as usize].load(AtomicOrdering::Relaxed);
                u = actual;
                v = low;
                let _ = (u, v);
            }
        }
    }
}

fn compress_atomic(parents: &[AtomicU32]) {
    parents.par_iter().for_each(|slot| {
        let mut p = slot.load(AtomicOrdering::Relaxed);
        loop {
            let gp = parents[p as usize].load(AtomicOrdering::Relaxed);
            if gp == p {
                break;
            }
            slot.store(gp, AtomicOrdering::Relaxed);
            p = gp;
        }
    });
}

/// Multi-level symmetrized Leiden / Modularity community detection (`*_cpu_rayon`).
///
/// Symmetrizes directed Top-K CSR edges into an undirected weighted graph, runs multi-pass local
/// modularity optimization with resolution $\gamma$, enforces connected-subcommunity refinement
/// (the core Leiden guarantee preventing disconnected communities!), and coarsens across hierarchy levels.
pub fn compute_leiden_cpu_rayon(
    graph: &CsrSimGraph,
    resolution: f32,
    max_levels: usize,
) -> Result<CommunityResult> {
    if resolution <= 0.0 {
        return Err(TideGraphError::InvalidArgument(
            "resolution must be > 0.0".into(),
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

    let base_sym = SymGraph::from_directed_csr(graph);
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
        let (mut level_comm, moved_any) = local_moving_phase(&cur_graph, gamma);
        let num_after_move = compact_labels_inplace(&mut level_comm);

        // Leiden Refinement Guarantee: split any community that became internally disconnected!
        let num_refined =
            split_disconnected_communities(&cur_graph, &mut level_comm, num_after_move);

        // Compose mapping from original vertices to current refined communities.
        fine_to_cur.par_iter_mut().for_each(|c| {
            *c = level_comm[*c as usize];
        });

        if !moved_any || num_refined >= cur_graph.num_nodes {
            break;
        }
        cur_graph = cur_graph.coarsen(&level_comm, num_refined);
    }

    let num_communities = compact_labels_inplace(&mut fine_to_cur);
    let modularity = base_sym.compute_modularity(&fine_to_cur, num_communities, gamma);

    Ok(CommunityResult {
        labels: fine_to_cur,
        num_communities,
        modularity,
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
    total_edge_weight: f64, // 2m = sum_u node_strengths[u]
}

impl SymGraph {
    fn from_directed_csr(graph: &CsrSimGraph) -> Self {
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
                    // Symmetrize: average bidirectional weight (each direction adds 0.5 * w to both endpoints).
                    edge_acc[u].push((v as u32, 0.5 * w));
                    edge_acc[v].push((u as u32, 0.5 * w));
                }
            }
        }

        // Parallel deduplicate & sum parallel edges per row.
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
            total_edge_weight,
        }
    }

    fn coarsen(&self, comm: &[u32], num_comm: usize) -> Self {
        let mut super_adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); num_comm];
        let mut self_loops = vec![0.0_f64; num_comm];

        for u in 0..self.num_nodes {
            let cu = comm[u] as usize;
            self_loops[cu] += self.self_loops[u];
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
            total_edge_weight,
        }
    }

    fn compute_modularity(&self, comm: &[u32], num_comm: usize, gamma: f64) -> f64 {
        if self.total_edge_weight <= 0.0 {
            return 0.0;
        }
        let inv_2m = 1.0 / self.total_edge_weight;
        let mut internal_w = vec![0.0_f64; num_comm];
        let mut tot_strength = vec![0.0_f64; num_comm];

        for u in 0..self.num_nodes {
            let cu = comm[u] as usize;
            tot_strength[cu] += self.node_strengths[u];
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

        let mut q = 0.0_f64;
        for c in 0..num_comm {
            let e_c = internal_w[c] * inv_2m;
            let a_c = tot_strength[c] * inv_2m;
            q += e_c - gamma * a_c * a_c;
        }
        q
    }
}

fn local_moving_phase(g: &SymGraph, gamma: f64) -> (Vec<u32>, bool) {
    let n = g.num_nodes;
    let mut comm: Vec<u32> = (0..n as u32).collect();
    let mut comm_tot: Vec<f64> = g.node_strengths.clone();
    let inv_2m = 1.0 / g.total_edge_weight;

    // Pre-allocated epoch-stamped accumulator outside the vertex loop (zero per-vertex heap allocation!).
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
            let ku = g.node_strengths[u];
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

            // Temporarily remove `u` from `old_c`.
            comm_tot[old_c as usize] -= ku;
            let base_gain =
                acc_weight[old_c as usize] - gamma * ku * comm_tot[old_c as usize] * inv_2m;

            let mut best_c = old_c;
            let mut best_delta = 0.0_f64;

            for &cand_c in &touched_comms {
                if cand_c == old_c {
                    continue;
                }
                let gain =
                    acc_weight[cand_c as usize] - gamma * ku * comm_tot[cand_c as usize] * inv_2m;
                let delta = gain - base_gain;
                if delta > best_delta + 1e-12
                    || ((delta - best_delta).abs() <= 1e-12 && cand_c < best_c)
                {
                    best_delta = delta;
                    best_c = cand_c;
                }
            }

            comm[u] = best_c;
            comm_tot[best_c as usize] += ku;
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

fn compact_labels_inplace(labels: &mut [u32]) -> usize {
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

/// Leiden refinement step: ensures every returned community induces a connected subgraph.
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
