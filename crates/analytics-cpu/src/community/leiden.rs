//! Multi-level parallel Leiden (Modularity & CPM) and fast Louvain community clustering
//! with per-level dynamic [`Workspace`] management.

use rayon::prelude::*;
use tg_backend::{CommunityResult, QualityObjective};
use tg_core::{CsrGraph, Error, Result, Workspace, WorkspaceBuffer};

/// Multi-level Leiden community detection (`*_cpu_rayon`) with Modularity ($Q$) by default.
pub fn compute_leiden_cpu_rayon(
    graph: &CsrGraph,
    ws: &Workspace,
    resolution: f32,
    max_levels: usize,
) -> Result<CommunityResult> {
    compute_multilevel_clustering(
        graph,
        ws,
        resolution,
        max_levels,
        QualityObjective::Modularity,
        true,
    )
}

/// Multi-level Leiden community detection with explicit [`QualityObjective`] (`Modularity` or `Cpm`).
pub fn compute_leiden_with_objective_cpu_rayon(
    graph: &CsrGraph,
    ws: &Workspace,
    resolution: f32,
    max_levels: usize,
    objective: QualityObjective,
) -> Result<CommunityResult> {
    compute_multilevel_clustering(graph, ws, resolution, max_levels, objective, true)
}

/// Fast multi-level Louvain community detection (`*_cpu_rayon`, omits connected-subcommunity split pass).
pub fn compute_louvain_cpu_rayon(
    graph: &CsrGraph,
    ws: &Workspace,
    resolution: f32,
    max_levels: usize,
) -> Result<CommunityResult> {
    compute_multilevel_clustering(
        graph,
        ws,
        resolution,
        max_levels,
        QualityObjective::Modularity,
        false,
    )
}

fn compute_multilevel_clustering(
    graph: &CsrGraph,
    ws: &Workspace,
    resolution: f32,
    max_levels: usize,
    objective: QualityObjective,
    refine_connected: bool,
) -> Result<CommunityResult> {
    ws.check_cancelled()?;
    if resolution <= 0.0 || !resolution.is_finite() {
        return Err(Error::InvalidArgument(
            "resolution must be finite and > 0.0".into(),
        ));
    }
    let n = graph.num_nodes;
    if n == 0 {
        return Ok(CommunityResult {
            labels: ws.buffer::<u32>()?.into_result()?,
            num_communities: 0,
            modularity: 0.0,
        });
    }

    let mut fine_to_cur = ws.with_capacity::<u32>(n)?;
    for i in 0..n {
        if (i & 16383) == 0 {
            ws.check_cancelled()?;
        }
        fine_to_cur.push(i as u32)?;
    }

    let mut cur_graph = SymGraph::from_csr(ws, graph)?;
    if cur_graph.total_edge_weight <= 0.0 {
        return Ok(CommunityResult {
            labels: fine_to_cur.into_result()?,
            num_communities: n,
            modularity: 0.0,
        });
    }

    let gamma = resolution as f64;

    for _level in 0..max_levels.max(1) {
        ws.check_cancelled()?;
        let cur_n = cur_graph.num_nodes;
        let (mut level_comm, moved_any) = local_moving_phase(ws, &cur_graph, gamma, objective)?;
        let num_after_move = compact_bounded_labels(ws, level_comm.as_mut_slice(), cur_n)?;

        let num_next = if refine_connected {
            split_disconnected_communities(ws, &cur_graph, level_comm.as_mut_slice())?
        } else {
            num_after_move
        };

        fine_to_cur.as_mut_slice().par_iter_mut().for_each(|c| {
            *c = level_comm[*c as usize];
        });

        if !moved_any || num_next >= cur_n {
            break;
        }
        // Coarsen `cur_graph` into `next_graph` while both levels briefly coexist in `Workspace`,
        // then drop `level_comm` and the previous `cur_graph` immediately to release old-level quota.
        let next_graph = cur_graph.coarsen(ws, level_comm.as_slice(), num_next)?;
        drop(level_comm);
        cur_graph = next_graph;
    }

    // Release the final level's symmetrized graph before allocating the `num_communities` quality accumulators.
    drop(cur_graph);

    let num_communities = compact_bounded_labels(ws, fine_to_cur.as_mut_slice(), n)?;
    let score = compute_quality_from_csr(
        ws,
        graph,
        fine_to_cur.as_slice(),
        num_communities,
        gamma,
        objective,
    )?;

    Ok(CommunityResult {
        labels: fine_to_cur.into_result()?,
        num_communities,
        modularity: score,
    })
}

fn compact_bounded_labels(ws: &Workspace, labels: &mut [u32], domain_len: usize) -> Result<usize> {
    ws.check_cancelled()?;
    if labels.is_empty() {
        return Ok(0);
    }
    let mut remap = ws.alloc_filled::<u32>(domain_len, u32::MAX)?;
    let mut next_id = 0_u32;
    for (idx, slot) in labels.iter_mut().enumerate() {
        if (idx & 16383) == 0 {
            ws.check_cancelled()?;
        }
        let key = *slot as usize;
        let mapped = remap[key];
        let id = if mapped != u32::MAX {
            mapped
        } else {
            let assigned = next_id;
            next_id += 1;
            remap[key] = assigned;
            assigned
        };
        *slot = id;
    }
    Ok(next_id as usize)
}

struct SymGraph {
    num_nodes: usize,
    indptr: WorkspaceBuffer<usize>,
    indices: WorkspaceBuffer<u32>,
    weights: WorkspaceBuffer<f64>,
    self_loops: WorkspaceBuffer<f64>,
    node_strengths: WorkspaceBuffer<f64>,
    /// `None` on Level 0 (every vertex has unit size `1.0`), `Some` on coarsened levels `1..`.
    node_sizes: Option<WorkspaceBuffer<f64>>,
    total_edge_weight: f64,
}

impl SymGraph {
    #[inline]
    fn node_size(&self, u: usize) -> f64 {
        match &self.node_sizes {
            Some(sizes) => sizes[u],
            None => 1.0,
        }
    }

    fn from_csr(ws: &Workspace, graph: &CsrGraph) -> Result<Self> {
        ws.check_cancelled()?;
        let n = graph.num_nodes;
        let mut row_offsets = ws.alloc_filled::<usize>(n + 1, 0)?;
        let mut self_loops = ws.alloc_filled::<f64>(n, 0.0)?;
        let mut any_positive = false;

        for u in 0..n {
            if (u & 8191) == 0 {
                ws.check_cancelled()?;
            }
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            for pos in s..e {
                let v = graph.indices[pos] as usize;
                let w = graph.weights[pos] as f64;
                if v >= n || w <= 0.0 || !w.is_finite() {
                    continue;
                }
                any_positive = true;
                if u == v {
                    self_loops[u] += w;
                } else {
                    row_offsets[u + 1] += 1;
                    row_offsets[v + 1] += 1;
                }
            }
        }

        if !any_positive {
            return Ok(Self {
                num_nodes: n,
                indptr: row_offsets,
                indices: ws.buffer::<u32>()?,
                weights: ws.buffer::<f64>()?,
                self_loops,
                node_strengths: ws.alloc_filled::<f64>(n, 0.0)?,
                node_sizes: None,
                total_edge_weight: 0.0,
            });
        }

        for u in 0..n {
            row_offsets[u + 1] = row_offsets[u]
                .checked_add(row_offsets[u + 1])
                .ok_or_else(|| Error::InvalidArgument("symmetric CSR offset overflow".into()))?;
        }
        let raw_nnz = row_offsets[n];
        let mut raw_edges = ws.alloc_filled::<(u32, f64)>(raw_nnz, (0, 0.0))?;
        {
            let mut cursor = ws.with_capacity::<usize>(n)?;
            cursor.extend_from_slice(&row_offsets[..n])?;
            for u in 0..n {
                if (u & 8191) == 0 {
                    ws.check_cancelled()?;
                }
                let s = graph.indptr[u] as usize;
                let e = graph.indptr[u + 1] as usize;
                for pos in s..e {
                    let v = graph.indices[pos] as usize;
                    let w = graph.weights[pos] as f64;
                    if v >= n || w <= 0.0 || !w.is_finite() || u == v {
                        continue;
                    }
                    let half = 0.5 * w;
                    let su = cursor[u];
                    raw_edges[su] = (v as u32, half);
                    cursor[u] = su + 1;

                    let sv = cursor[v];
                    raw_edges[sv] = (u as u32, half);
                    cursor[v] = sv + 1;
                }
            }
        }

        Self::assemble_from_scattered(ws, n, row_offsets, raw_edges, self_loops, None)
    }

    fn coarsen(&self, ws: &Workspace, comm: &[u32], num_comm: usize) -> Result<Self> {
        ws.check_cancelled()?;
        let mut row_offsets = ws.alloc_filled::<usize>(num_comm + 1, 0)?;
        let mut self_loops = ws.alloc_filled::<f64>(num_comm, 0.0)?;
        let mut super_sizes = ws.alloc_filled::<f64>(num_comm, 0.0)?;

        for u in 0..self.num_nodes {
            if (u & 8191) == 0 {
                ws.check_cancelled()?;
            }
            let cu = comm[u] as usize;
            self_loops[cu] += self.self_loops[u];
            super_sizes[cu] += self.node_size(u);
            let s = self.indptr[u];
            let e = self.indptr[u + 1];
            for pos in s..e {
                let cv = comm[self.indices[pos] as usize] as usize;
                let w = self.weights[pos];
                if cu == cv {
                    self_loops[cu] += w;
                } else {
                    row_offsets[cu + 1] += 1;
                }
            }
        }

        for c in 0..num_comm {
            row_offsets[c + 1] = row_offsets[c]
                .checked_add(row_offsets[c + 1])
                .ok_or_else(|| Error::InvalidArgument("coarsened CSR offset overflow".into()))?;
        }
        let raw_nnz = row_offsets[num_comm];
        let mut raw_edges = ws.alloc_filled::<(u32, f64)>(raw_nnz, (0, 0.0))?;
        {
            let mut cursor = ws.with_capacity::<usize>(num_comm)?;
            cursor.extend_from_slice(&row_offsets[..num_comm])?;
            for u in 0..self.num_nodes {
                if (u & 8191) == 0 {
                    ws.check_cancelled()?;
                }
                let cu = comm[u] as usize;
                let s = self.indptr[u];
                let e = self.indptr[u + 1];
                for pos in s..e {
                    let cv = comm[self.indices[pos] as usize] as usize;
                    if cu != cv {
                        let slot = cursor[cu];
                        raw_edges[slot] = (cv as u32, self.weights[pos]);
                        cursor[cu] = slot + 1;
                    }
                }
            }
        }

        Self::assemble_from_scattered(
            ws,
            num_comm,
            row_offsets,
            raw_edges,
            self_loops,
            Some(super_sizes),
        )
    }

    fn assemble_from_scattered(
        ws: &Workspace,
        n: usize,
        row_offsets: WorkspaceBuffer<usize>,
        mut raw_edges: WorkspaceBuffer<(u32, f64)>,
        self_loops: WorkspaceBuffer<f64>,
        node_sizes: Option<WorkspaceBuffer<f64>>,
    ) -> Result<Self> {
        struct RowSortChunk<'a> {
            u_start: usize,
            edge_start: usize,
            len_slice: &'a mut [usize],
            edge_slice: &'a mut [(u32, f64)],
        }

        let mut dedup_len = ws.alloc_filled::<usize>(n, 0)?;
        if n > 0 && !raw_edges.is_empty() {
            let num_chunks = (rayon::current_num_threads().max(1) * 4).min(n);
            let rows_per_chunk = n.div_ceil(num_chunks);
            let mut chunks: Vec<RowSortChunk<'_>> = Vec::with_capacity(num_chunks);
            let mut rest_lens = dedup_len.as_mut_slice();
            let mut rest_edges = raw_edges.as_mut_slice();
            let mut u_start = 0_usize;
            while u_start < n {
                let u_end = (u_start + rows_per_chunk).min(n);
                let edge_start = row_offsets[u_start];
                let edge_end = row_offsets[u_end];
                let (len_slice, tail_lens) = rest_lens.split_at_mut(u_end - u_start);
                let (edge_slice, tail_edges) = rest_edges.split_at_mut(edge_end - edge_start);
                chunks.push(RowSortChunk {
                    u_start,
                    edge_start,
                    len_slice,
                    edge_slice,
                });
                rest_lens = tail_lens;
                rest_edges = tail_edges;
                u_start = u_end;
            }

            chunks.into_par_iter().try_for_each(|chunk| -> Result<()> {
                ws.check_cancelled()?;
                for (local_i, out_len) in chunk.len_slice.iter_mut().enumerate() {
                    if (local_i & 2047) == 0 {
                        ws.check_cancelled()?;
                    }
                    let u = chunk.u_start + local_i;
                    let s = row_offsets[u] - chunk.edge_start;
                    let e = row_offsets[u + 1] - chunk.edge_start;
                    let adj = &mut chunk.edge_slice[s..e];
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
                    *out_len = write;
                }
                Ok(())
            })?;
        }

        let mut indptr = ws.alloc_filled::<usize>(n + 1, 0)?;
        for u in 0..n {
            indptr[u + 1] = indptr[u] + dedup_len[u];
        }
        let total_nnz = indptr[n];
        let mut indices = ws.with_capacity::<u32>(total_nnz)?;
        let mut weights = ws.with_capacity::<f64>(total_nnz)?;
        let mut node_strengths = ws.with_capacity::<f64>(n)?;
        let mut total_edge_weight = 0.0_f64;

        for u in 0..n {
            if (u & 8191) == 0 {
                ws.check_cancelled()?;
            }
            let raw_s = row_offsets[u];
            let count = dedup_len[u];
            let mut strength = self_loops[u];
            for &(nbr, w) in &raw_edges[raw_s..raw_s + count] {
                indices.push(nbr)?;
                weights.push(w)?;
                strength += w;
            }
            node_strengths.push(strength)?;
            total_edge_weight += strength;
        }

        drop(raw_edges);
        drop(dedup_len);
        drop(row_offsets);

        Ok(Self {
            num_nodes: n,
            indptr,
            indices,
            weights,
            self_loops,
            node_strengths,
            node_sizes,
            total_edge_weight,
        })
    }
}

fn compute_quality_from_csr(
    ws: &Workspace,
    graph: &CsrGraph,
    comm: &[u32],
    num_comm: usize,
    gamma: f64,
    objective: QualityObjective,
) -> Result<f64> {
    ws.check_cancelled()?;
    let n = graph.num_nodes;
    let mut internal_w = ws.alloc_filled::<f64>(num_comm, 0.0)?;
    let mut tot_strength = ws.alloc_filled::<f64>(num_comm, 0.0)?;
    let mut tot_size = ws.alloc_filled::<f64>(num_comm, 0.0)?;
    let mut total_edge_weight = 0.0_f64;

    for u in 0..n {
        if (u & 8191) == 0 {
            ws.check_cancelled()?;
        }
        let cu = comm[u] as usize;
        tot_size[cu] += 1.0;
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        for pos in s..e {
            let v = graph.indices[pos] as usize;
            let w = graph.weights[pos] as f64;
            if v >= n || w <= 0.0 || !w.is_finite() {
                continue;
            }
            total_edge_weight += w;
            let cv = comm[v] as usize;
            tot_strength[cu] += 0.5 * w;
            tot_strength[cv] += 0.5 * w;
            if cu == cv {
                internal_w[cu] += w;
            }
        }
    }

    if total_edge_weight <= 0.0 {
        return Ok(0.0);
    }
    let inv_2m = 1.0 / total_edge_weight;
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
    Ok(score)
}

fn local_moving_phase(
    ws: &Workspace,
    g: &SymGraph,
    gamma: f64,
    objective: QualityObjective,
) -> Result<(WorkspaceBuffer<u32>, bool)> {
    ws.check_cancelled()?;
    let n = g.num_nodes;
    let mut comm = ws.with_capacity::<u32>(n)?;
    for i in 0..n {
        comm.push(i as u32)?;
    }

    let mut comm_mass = ws.with_capacity::<f64>(n)?;
    match objective {
        QualityObjective::Modularity => comm_mass.extend_from_slice(g.node_strengths.as_slice())?,
        QualityObjective::Cpm => match &g.node_sizes {
            Some(sizes) => comm_mass.extend_from_slice(sizes.as_slice())?,
            None => comm_mass.resize(n, 1.0)?,
        },
    }
    let penalty_scale = match objective {
        QualityObjective::Modularity => gamma / g.total_edge_weight,
        QualityObjective::Cpm => gamma,
    };

    let mut acc_weight = ws.alloc_filled::<f64>(n, 0.0)?;
    let mut acc_stamp = ws.alloc_filled::<u32>(n, 0)?;
    let mut touched_comms = ws.with_capacity::<u32>(128.min(n.max(1)))?;
    let mut epoch = 0_u32;
    let mut ever_moved = false;

    for _sweep in 0..15 {
        ws.check_cancelled()?;
        let mut moved_in_sweep = 0_usize;

        for u in 0..n {
            if (u & 4095) == 0 {
                ws.check_cancelled()?;
            }
            let s = g.indptr[u];
            let e = g.indptr[u + 1];
            if s == e {
                continue;
            }

            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                acc_stamp.as_mut_slice().fill(0);
                epoch = 1;
            }
            touched_comms.clear();

            let old_c = comm[u];
            let mu = match objective {
                QualityObjective::Modularity => g.node_strengths[u],
                QualityObjective::Cpm => g.node_size(u),
            };
            acc_stamp[old_c as usize] = epoch;
            acc_weight[old_c as usize] = 0.0;
            touched_comms.push(old_c)?;

            for pos in s..e {
                let v = g.indices[pos] as usize;
                let cv = comm[v];
                let cv_idx = cv as usize;
                if acc_stamp[cv_idx] != epoch {
                    acc_stamp[cv_idx] = epoch;
                    acc_weight[cv_idx] = g.weights[pos];
                    touched_comms.push(cv)?;
                } else {
                    acc_weight[cv_idx] += g.weights[pos];
                }
            }

            comm_mass[old_c as usize] -= mu;
            let base_gain =
                acc_weight[old_c as usize] - penalty_scale * mu * comm_mass[old_c as usize];

            let mut best_c = old_c;
            let mut best_delta = 0.0_f64;

            for &cand_c in touched_comms.as_slice() {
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

    Ok((comm, ever_moved))
}

fn split_disconnected_communities(
    ws: &Workspace,
    g: &SymGraph,
    labels: &mut [u32],
) -> Result<usize> {
    ws.check_cancelled()?;
    let n = g.num_nodes;
    let mut visited = ws.alloc_filled::<u8>(n, 0)?;
    let mut new_labels = ws.alloc_filled::<u32>(n, 0)?;
    let mut queue = ws.with_capacity::<u32>(256.min(n.max(1)))?;
    let mut next_comm = 0_u32;

    for start in 0..n {
        if (start & 4095) == 0 {
            ws.check_cancelled()?;
        }
        if visited[start] != 0 {
            continue;
        }
        let target_label = labels[start];
        let assigned = next_comm;
        next_comm += 1;

        visited[start] = 1;
        new_labels[start] = assigned;
        queue.clear();
        queue.push(start as u32)?;

        let mut head = 0_usize;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            let s = g.indptr[u];
            let e = g.indptr[u + 1];
            for &v_u32 in &g.indices[s..e] {
                let v = v_u32 as usize;
                if visited[v] == 0 && labels[v] == target_label {
                    visited[v] = 1;
                    new_labels[v] = assigned;
                    queue.push(v_u32)?;
                }
            }
        }
    }

    labels.copy_from_slice(new_labels.as_slice());
    Ok(next_comm as usize)
}
