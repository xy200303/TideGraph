//! Worker-local Leiden phases. Only completed wire columns leave the workspace.
use super::LocalSymShard;
use crate::wire::{CoarsenedShardPart, LeidenLevelShard, LeidenQualityPart};
use rayon::prelude::*;
use tg_core::{Result, Workspace, workspace::SearchMap};
impl LeidenLevelShard {
    pub(crate) fn from_local_sym(sym: &LocalSymShard) -> Result<Self> {
        let ws = Workspace::local();
        Ok(Self {
            start_node: sym.start_node,
            num_local_nodes: sym.num_local_nodes,
            mod_indptr: ws.copy(&sym.mod_indptr)?.into_column(),
            mod_indices: ws.copy(&sym.mod_indices)?.into_column(),
            mod_weights: ws.copy(&sym.mod_weights)?.into_column(),
            mod_self_loops: ws.copy(&sym.mod_self_loops)?.into_column(),
            mod_node_strengths: ws.copy(&sym.mod_node_strengths)?.into_column(),
            node_sizes: ws.alloc_filled(sym.num_local_nodes, 1.0)?.into_column(),
            local_total_weight: sym.mod_local_total_weight,
        })
    }
}

pub(crate) fn execute_leiden_move_shard(
    lsh: &LeidenLevelShard,
    labels: &[u32],
    comm_mass: &[f64],
    penalty_scale: f64,
    is_cpm: bool,
    color_bucket: u32,
    color_mod: u32,
) -> Result<(Vec<u32>, u64)> {
    let ws = Workspace::local();
    let n = labels.len();
    let m = lsh.num_local_nodes;
    let start = lsh.start_node;
    let cmod = color_mod.max(1);
    let mut labels = ws.copy(labels)?;
    let mut comm_mass = ws.copy(comm_mass)?;

    let mut acc_weight = ws.alloc_filled(n, 0.0_f64)?;
    let mut acc_stamp = ws.alloc_filled(n, 0_u32)?;
    let mut touched = ws.with_capacity::<u32>(64.min(n))?;
    let mut epoch = 0_u32;
    let mut moved = 0_u64;

    for local_u in 0..m {
        let u = start + local_u;
        let color = ((u as u32).wrapping_mul(2_654_435_761)) >> 28;
        if cmod > 1 && (color % cmod) != color_bucket {
            continue;
        }
        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        if s == e {
            continue;
        }

        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            acc_stamp.fill(0);
            epoch = 1;
        }
        touched.clear();

        let old_c = labels[u];
        let mu = if is_cpm {
            lsh.node_sizes[local_u]
        } else {
            lsh.mod_node_strengths[local_u]
        };

        acc_stamp[old_c as usize] = epoch;
        acc_weight[old_c as usize] = 0.0;
        touched.push(old_c)?;

        for pos in s..e {
            let v = lsh.mod_indices[pos] as usize;
            let cv = labels[v];
            let cv_idx = cv as usize;
            if acc_stamp[cv_idx] != epoch {
                acc_stamp[cv_idx] = epoch;
                acc_weight[cv_idx] = lsh.mod_weights[pos];
                touched.push(cv)?;
            } else {
                acc_weight[cv_idx] += lsh.mod_weights[pos];
            }
        }

        comm_mass[old_c as usize] -= mu;
        let base_gain = acc_weight[old_c as usize] - penalty_scale * mu * comm_mass[old_c as usize];

        let mut best_c = old_c;
        let mut best_delta = 0.0_f64;

        for &cand_c in &touched {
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

        labels[u] = best_c;
        comm_mass[best_c as usize] += mu;
        if best_c != old_c {
            moved += 1;
        }
    }

    Ok((ws.copy(&labels[start..(start + m)])?.into_column(), moved))
}

pub(crate) fn execute_leiden_intra_wcc_shard(
    lsh: &LeidenLevelShard,
    comm_labels: &[u32],
    comp_labels: &[u32],
) -> Result<Vec<(u32, u32)>> {
    let ws = Workspace::local();
    let mut proposals = ws.buffer()?;
    for local_u in 0..lsh.num_local_nodes {
        let u = lsh.start_node + local_u;
        let cu = comm_labels[u];
        let lu = comp_labels[u];
        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        for &v_u32 in &lsh.mod_indices[s..e] {
            let v = v_u32 as usize;
            if comm_labels[v] != cu {
                continue;
            }
            let lv = comp_labels[v];
            if lu < lv {
                proposals.push((v_u32, lu))?;
            } else if lv < lu {
                proposals.push((u as u32, lv))?;
            }
        }
    }
    Ok(proposals.into_column())
}

pub(crate) fn execute_leiden_coarsen_shard(
    lsh: &LeidenLevelShard,
    num_comm: usize,
    labels: &[u32],
) -> Result<CoarsenedShardPart> {
    let ws = Workspace::local();
    let mut self_loops = ws.alloc_filled(num_comm, 0.0_f64)?;
    let mut super_sizes = ws.alloc_filled(num_comm, 0.0_f64)?;
    let mut edge_agg: SearchMap<(u32, u32), f64> = SearchMap::new(&ws);

    for local_u in 0..lsh.num_local_nodes {
        let u = lsh.start_node + local_u;
        let cu = labels[u];
        let cu_idx = cu as usize;
        self_loops[cu_idx] += lsh.mod_self_loops[local_u];
        super_sizes[cu_idx] += lsh.node_sizes[local_u];

        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        for pos in s..e {
            let cv = labels[lsh.mod_indices[pos] as usize];
            let w = lsh.mod_weights[pos];
            if cu == cv {
                self_loops[cu_idx] += w;
            } else {
                *edge_agg.entry((cu, cv))?.or_insert(0.0) += w;
            }
        }
    }

    let mut super_edges = ws.collect(edge_agg.iter().map(|(&(u, v), &w)| (u, v, w)))?;
    super_edges.sort_unstable_by_key(|&(u, v, _)| (u, v));
    Ok((
        self_loops.into_column(),
        super_sizes.into_column(),
        super_edges.into_column(),
    ))
}

pub(crate) fn execute_leiden_quality_shard(
    lsh: &LeidenLevelShard,
    num_comm: usize,
    labels: &[u32],
) -> Result<LeidenQualityPart> {
    let ws = Workspace::local();
    let mut internal_w = ws.alloc_filled(num_comm, 0.0_f64)?;
    let mut tot_strength = ws.alloc_filled(num_comm, 0.0_f64)?;
    let mut tot_size = ws.alloc_filled(num_comm, 0.0_f64)?;

    for local_u in 0..lsh.num_local_nodes {
        let u = lsh.start_node + local_u;
        let cu = labels[u] as usize;
        tot_strength[cu] += lsh.mod_node_strengths[local_u];
        tot_size[cu] += lsh.node_sizes[local_u];
        internal_w[cu] += lsh.mod_self_loops[local_u];

        let s = lsh.mod_indptr[local_u];
        let e = lsh.mod_indptr[local_u + 1];
        for pos in s..e {
            let cv = labels[lsh.mod_indices[pos] as usize] as usize;
            if cu == cv {
                internal_w[cu] += lsh.mod_weights[pos];
            }
        }
    }
    Ok((
        internal_w.into_column(),
        tot_strength.into_column(),
        tot_size.into_column(),
        lsh.local_total_weight,
    ))
}

pub(crate) fn build_coarsened_leiden_shards(
    num_comm: usize,
    world_size: usize,
    parts: Vec<CoarsenedShardPart>,
) -> Result<Vec<LeidenLevelShard>> {
    let ws = Workspace::local();
    let mut self_loops = ws.alloc_filled(num_comm, 0.0_f64)?;
    let mut super_sizes = ws.alloc_filled(num_comm, 0.0_f64)?;
    // One contiguous edge buffer avoids allocating an adjacency list per community.
    let total = parts
        .iter()
        .try_fold(0usize, |count, part| count.checked_add(part.2.len()))
        .ok_or_else(|| tg_core::Error::InvalidArgument("coarsening edge count overflow".into()))?;
    let mut edges = ws.with_capacity(total)?;
    for (sl, sz, part) in parts {
        for c in 0..num_comm {
            self_loops[c] += sl[c];
            super_sizes[c] += sz[c];
        }
        edges.extend_from_slice(&part)?;
    }
    edges.par_sort_unstable_by_key(|&(u, v, _)| (u, v));
    let mut write = 0;
    for read in 0..edges.len() {
        let (u, v, w) = edges[read];
        if write > 0 && (edges[write - 1].0, edges[write - 1].1) == (u, v) {
            edges[write - 1].2 += w;
        } else {
            edges[write] = (u, v, w);
            write += 1;
        }
    }
    edges.truncate(write);
    let mut cursor = 0;
    let chunk = if num_comm == 0 {
        1
    } else {
        num_comm.div_ceil(world_size.max(1)).max(1)
    };
    let mut shards = ws.with_capacity(world_size)?;
    for rank in 0..world_size {
        let start = (rank * chunk).min(num_comm);
        let end = ((rank + 1) * chunk).min(num_comm);
        let m = end - start;
        let nnz = edges[cursor..].partition_point(|&(u, _, _)| (u as usize) < end);
        let mut mod_indptr = ws.with_capacity(m + 1)?;
        mod_indptr.push(0_usize)?;
        let mut mod_indices = ws.with_capacity(nnz)?;
        let mut mod_weights = ws.with_capacity(nnz)?;
        let mut mod_node_strengths = ws.with_capacity(m)?;
        let mut local_total_weight = 0.0_f64;

        for c in start..end {
            let mut st = self_loops[c];
            while cursor < edges.len() && edges[cursor].0 as usize == c {
                let (_, nbr, w) = edges[cursor];
                cursor += 1;
                mod_indices.push(nbr)?;
                mod_weights.push(w)?;
                st += w;
            }
            mod_indptr.push(mod_indices.len())?;
            mod_node_strengths.push(st)?;
            local_total_weight += st;
        }

        shards.push(LeidenLevelShard {
            start_node: start,
            num_local_nodes: m,
            mod_indptr: mod_indptr.into_column(),
            mod_indices: mod_indices.into_column(),
            mod_weights: mod_weights.into_column(),
            mod_self_loops: ws.copy(&self_loops[start..end])?.into_column(),
            mod_node_strengths: mod_node_strengths.into_column(),
            node_sizes: ws.copy(&super_sizes[start..end])?.into_column(),
            local_total_weight,
        })?;
    }
    Ok(shards.into_column())
}
