//! Worker-local $1/P$-partitioned shard execution kernels for extended distributed operators:
//! - `hits` (forward CSR Hub step paired with Pull CSC Authority step)
//! - `sssp` (non-negative weight check + active-frontier sparse edge relaxation)
//! - `k_core` (Montresor-De Pellegrini-Miorandi distributed $h$-index coreness convergence)
//! - `lpa` (synchronous weighted Label Propagation + distributed Modularity $Q$ reduction)
//! - `triangles` & `clustering_coefficient` (2-phase Degree-Ordered DAG wedge intersection with 1-hop mirror DAG rows)
//! - `implicit_ppr` (2-step bipartite `Node -> Feature -> Node` scatter/gather without $O(N^2)$ projection)
//! - `build_cosine_knn` (distributed L2-normalized `VectorTileShard` Top-$K$ Cosine KNN)

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ahash::AHashMap;
use rayon::prelude::*;
use tg_backend::{
    BipartiteShardView, DagShardView, Engine, KernelOp, OpaqueDeviceShard, ShardComputePlugin,
    SymShardView, TopKHeapWorkspace, global_registry,
};
use tg_core::{EntityTileShard, Error, Result, VectorTileShard};

use crate::partitioner::GraphPartitionShard;
use crate::protocol::CsrTileWire;

/// Worker-local symmetrized neighborhood cache derived 100% locally from a [`GraphPartitionShard`]'s
/// outgoing CSR + incoming CSC slices (zero cross-worker edge shuffle required).
#[derive(Debug, Clone)]
pub(crate) struct LocalSymShard {
    pub start_node: usize,
    pub num_local_nodes: usize,
    /// Symmetrized CSR `indptr` (`max(w_out, w_in)` per neighbor, matching `CsrGraph::to_undirected`).
    pub sym_indptr: Vec<usize>,
    pub sym_indices: Vec<u32>,
    pub sym_weights: Vec<f32>,
    /// Simple undirected degree per owned vertex (excluding self-loops `v == u`).
    pub simple_deg: Vec<u32>,
    /// Symmetrized modularity CSR (`0.5 * (w_out + w_in)` for `v != u`, `self_loops` for `v == u`),
    /// matching `SymGraph::from_csr` on both directed and undirected graphs.
    pub mod_indptr: Vec<usize>,
    pub mod_indices: Vec<u32>,
    pub mod_weights: Vec<f64>,
    pub mod_self_loops: Vec<f64>,
    pub mod_node_strengths: Vec<f64>,
    pub mod_local_total_weight: f64,
    pub device_cache: Arc<OnceLock<OpaqueDeviceShard>>,
}

impl LocalSymShard {
    pub fn from_partition_shard(shard: &GraphPartitionShard) -> Self {
        let m = shard.num_local_nodes;
        let start = shard.start_node;

        struct SymRowBuild {
            max_row: Vec<(u32, f32)>,
            simple_d: u32,
            mod_row: Vec<(u32, f64)>,
            self_loop_w: f64,
            strength: f64,
        }

        let rows: Vec<SymRowBuild> = (0..m)
            .into_par_iter()
            .map(|local_u| {
                let gid_u = (start + local_u) as u32;
                let os = shard.out_indptr[local_u] as usize;
                let oe = shard.out_indptr[local_u + 1] as usize;
                let is = shard.in_indptr[local_u] as usize;
                let ie = shard.in_indptr[local_u + 1] as usize;
                let cap = (oe - os) + (ie - is);

                let mut max_row: Vec<(u32, f32)> = Vec::with_capacity(cap);
                let mut mod_row: Vec<(u32, f64)> = Vec::with_capacity(cap);
                let mut self_loop_w = 0.0_f64;

                for pos in os..oe {
                    let v = shard.out_indices[pos];
                    let w = shard.out_weights[pos];
                    max_row.push((v, w));
                    if w > 0.0 {
                        if v == gid_u {
                            self_loop_w += w as f64;
                        } else {
                            mod_row.push((v, 0.5 * (w as f64)));
                        }
                    }
                }

                for pos in is..ie {
                    let mapped = shard.in_local_or_mirror_srcs[pos] as usize;
                    let src_gid = if mapped < m {
                        (start + mapped) as u32
                    } else {
                        shard.mirror_gids[mapped - m]
                    };
                    if src_gid == gid_u {
                        continue;
                    }
                    let rw = shard.in_raw_weights[pos];
                    max_row.push((src_gid, rw));
                    if rw > 0.0 {
                        mod_row.push((src_gid, 0.5 * (rw as f64)));
                    }
                }

                max_row.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
                max_row.dedup_by(|a, b| a.0 == b.0);
                let simple_d = max_row.iter().filter(|&&(v, _)| v != gid_u).count() as u32;

                mod_row.sort_unstable_by_key(|&(v, _)| v);
                let mut write = 0_usize;
                for read in 0..mod_row.len() {
                    if write > 0 && mod_row[write - 1].0 == mod_row[read].0 {
                        mod_row[write - 1].1 += mod_row[read].1;
                    } else {
                        mod_row[write] = mod_row[read];
                        write += 1;
                    }
                }
                mod_row.truncate(write);
                let strength: f64 = self_loop_w + mod_row.iter().map(|&(_, w)| w).sum::<f64>();

                SymRowBuild {
                    max_row,
                    simple_d,
                    mod_row,
                    self_loop_w,
                    strength,
                }
            })
            .collect();

        let sym_nnz: usize = rows.iter().map(|r| r.max_row.len()).sum();
        let mod_nnz: usize = rows.iter().map(|r| r.mod_row.len()).sum();

        let mut sym_indptr = Vec::with_capacity(m + 1);
        sym_indptr.push(0);
        let mut sym_indices = Vec::with_capacity(sym_nnz);
        let mut sym_weights = Vec::with_capacity(sym_nnz);
        let mut simple_deg = Vec::with_capacity(m);

        let mut mod_indptr = Vec::with_capacity(m + 1);
        mod_indptr.push(0);
        let mut mod_indices = Vec::with_capacity(mod_nnz);
        let mut mod_weights = Vec::with_capacity(mod_nnz);
        let mut mod_self_loops = Vec::with_capacity(m);
        let mut mod_node_strengths = Vec::with_capacity(m);
        let mut mod_local_total_weight = 0.0_f64;

        for row in rows {
            for (v, w) in row.max_row {
                sym_indices.push(v);
                sym_weights.push(w);
            }
            sym_indptr.push(sym_indices.len());
            simple_deg.push(row.simple_d);

            for (v, w) in row.mod_row {
                mod_indices.push(v);
                mod_weights.push(w);
            }
            mod_indptr.push(mod_indices.len());
            mod_self_loops.push(row.self_loop_w);
            mod_node_strengths.push(row.strength);
            mod_local_total_weight += row.strength;
        }

        Self {
            start_node: start,
            num_local_nodes: m,
            sym_indptr,
            sym_indices,
            sym_weights,
            simple_deg,
            mod_indptr,
            mod_indices,
            mod_weights,
            mod_self_loops,
            mod_node_strengths,
            mod_local_total_weight,
            device_cache: Arc::new(OnceLock::new()),
        }
    }

    pub(crate) fn as_view(&self) -> SymShardView<'_> {
        SymShardView {
            start_node: self.start_node,
            num_local_nodes: self.num_local_nodes,
            sym_indptr: &self.sym_indptr,
            sym_indices: &self.sym_indices,
            sym_weights: &self.sym_weights,
            simple_deg: &self.simple_deg,
            mod_indptr: &self.mod_indptr,
            mod_indices: &self.mod_indices,
            mod_weights: &self.mod_weights,
            mod_self_loops: &self.mod_self_loops,
            mod_node_strengths: &self.mod_node_strengths,
            mod_local_total_weight: self.mod_local_total_weight,
        }
    }

    pub(crate) fn get_or_upload_device(
        &self,
        plugin: &dyn ShardComputePlugin,
    ) -> Result<OpaqueDeviceShard> {
        if let Some(existing) = self.device_cache.get() {
            return Ok(Arc::clone(existing));
        }
        let uploaded = plugin.upload_sym_shard(&self.as_view())?;
        let _ = self.device_cache.set(Arc::clone(&uploaded));
        Ok(self.device_cache.get().cloned().unwrap_or(uploaded))
    }
}

/// Worker-cached Degree-Ordered DAG slice for distributed 2-phase triangle counting.
#[derive(Debug, Clone)]
pub(crate) struct LocalDagShard {
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub dag_indptr: Vec<usize>,
    pub dag_indices: Vec<u32>,
    /// Deduplicated remote vertex IDs $v \notin [\text{start\_node}, \text{end\_node})$ appearing in `dag_indices`.
    pub mirror_vids: Vec<u32>,
    pub device_cache: Arc<OnceLock<OpaqueDeviceShard>>,
}

impl LocalDagShard {
    pub(crate) fn as_view(&self) -> DagShardView<'_> {
        DagShardView {
            start_node: self.start_node,
            num_local_nodes: self.num_local_nodes,
            dag_indptr: &self.dag_indptr,
            dag_indices: &self.dag_indices,
            mirror_vids: &self.mirror_vids,
        }
    }

    pub(crate) fn get_or_upload_device(
        &self,
        plugin: &dyn ShardComputePlugin,
    ) -> Result<OpaqueDeviceShard> {
        if let Some(existing) = self.device_cache.get() {
            return Ok(Arc::clone(existing));
        }
        let uploaded = plugin.upload_dag_shard(&self.as_view())?;
        let _ = self.device_cache.set(Arc::clone(&uploaded));
        Ok(self.device_cache.get().cloned().unwrap_or(uploaded))
    }
}

/// Worker-cached bipartite feature shard for zero-materialization distributed `implicit_ppr`.
#[derive(Debug, Clone)]
pub(crate) struct LocalBipartiteShard {
    pub tile: EntityTileShard,
    pub idf_weights: Vec<f32>,
    pub seed_slice: Vec<f32>,
    pub device_cache: Arc<OnceLock<OpaqueDeviceShard>>,
}

impl LocalBipartiteShard {
    pub(crate) fn as_view(&self) -> BipartiteShardView<'_> {
        BipartiteShardView {
            tile: &self.tile,
            idf_weights: &self.idf_weights,
            seed_slice: &self.seed_slice,
        }
    }

    pub(crate) fn get_or_upload_device(
        &self,
        plugin: &dyn ShardComputePlugin,
    ) -> Result<OpaqueDeviceShard> {
        if let Some(existing) = self.device_cache.get() {
            return Ok(Arc::clone(existing));
        }
        let uploaded = plugin.upload_bipartite_shard(&self.as_view())?;
        let _ = self.device_cache.set(Arc::clone(&uploaded));
        Ok(self.device_cache.get().cloned().unwrap_or(uploaded))
    }
}

// ============================================================================
// 1. HITS FORWARD CSR HUB STEP (`h = A * auth`)
// ============================================================================

pub(crate) fn execute_forward_spmv_step(
    local_engine: &Engine,
    shard: &GraphPartitionShard,
    auth_vec: &[f32],
) -> Result<(Vec<f32>, f64)> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, shard.edge_work_estimate())?
    {
        let dev = shard.get_or_upload_device(gpu.as_ref())?;
        return gpu.forward_spmv_step(&dev, auth_vec);
    }
    let m = shard.num_local_nodes;
    let mut next_hub = vec![0.0_f32; m];
    next_hub
        .par_iter_mut()
        .enumerate()
        .for_each(|(local_u, slot)| {
            let s = shard.out_indptr[local_u] as usize;
            let e = shard.out_indptr[local_u + 1] as usize;
            let mut acc = 0.0_f32;
            for pos in s..e {
                acc += shard.out_weights[pos] * auth_vec[shard.out_indices[pos] as usize];
            }
            *slot = acc;
        });
    let local_l2_sq: f64 = next_hub.iter().map(|&x| (x as f64) * (x as f64)).sum();
    Ok((next_hub, local_l2_sq))
}

// ============================================================================
// 2. SSSP NON-NEGATIVE WEIGHT VALIDATION & ACTIVE-FRONTIER RELAXATION
// ============================================================================

pub(crate) fn validate_nonneg_weights(shard: &GraphPartitionShard) -> Result<()> {
    for &w in &shard.out_weights {
        if w < 0.0 || !w.is_finite() {
            return Err(Error::InvalidArgument(
                "SSSP requires finite non-negative edge weights".into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn execute_sssp_relax(
    local_engine: &Engine,
    shard: &GraphPartitionShard,
    active_owned: &[(u32, f32)],
) -> Result<Vec<(u32, f32)>> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, shard.edge_work_estimate())?
    {
        let dev = shard.get_or_upload_device(gpu.as_ref())?;
        return gpu.sssp_relax(&dev, active_owned);
    }
    let mut best_by_dst: AHashMap<u32, f32> = AHashMap::with_capacity(active_owned.len() * 4);
    let end_node = shard.start_node + shard.num_local_nodes;
    for &(gid_u, dist_u) in active_owned {
        let u = gid_u as usize;
        if u < shard.start_node || u >= end_node {
            continue;
        }
        let local_u = u - shard.start_node;
        let s = shard.out_indptr[local_u] as usize;
        let e = shard.out_indptr[local_u + 1] as usize;
        for pos in s..e {
            let dst_v = shard.out_indices[pos];
            let cand = dist_u + shard.out_weights[pos];
            best_by_dst
                .entry(dst_v)
                .and_modify(|cur| {
                    if cand < *cur {
                        *cur = cand;
                    }
                })
                .or_insert(cand);
        }
    }
    let mut out: Vec<(u32, f32)> = best_by_dst.into_iter().collect();
    out.sort_unstable_by_key(|&(v, _)| v);
    Ok(out)
}

// ============================================================================
// 3. K-CORE DISTRIBUTED H-INDEX CORENESS CONVERGENCE
// ============================================================================

pub(crate) fn execute_kcore_hindex_step(
    local_engine: &Engine,
    sym: &LocalSymShard,
    global_core: &[u32],
) -> Result<(Vec<u32>, u64)> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, sym.sym_indices.len())?
    {
        let dev = sym.get_or_upload_device(gpu.as_ref())?;
        return gpu.kcore_hindex_step(&dev, global_core);
    }
    let m = sym.num_local_nodes;
    let mut next_owned = vec![0_u32; m];
    let changed: u64 = next_owned
        .par_iter_mut()
        .enumerate()
        .map(|(local_u, out_slot)| {
            let gid_u = (sym.start_node + local_u) as u32;
            let cur_k = global_core[gid_u as usize];
            if cur_k == 0 {
                *out_slot = 0;
                return 0_u64;
            }
            let s = sym.sym_indptr[local_u];
            let e = sym.sym_indptr[local_u + 1];
            let k_usize = cur_k as usize;
            let mut counts = vec![0_u32; k_usize + 1];
            for &nbr in &sym.sym_indices[s..e] {
                if nbr != gid_u {
                    let nk = global_core[nbr as usize].min(cur_k) as usize;
                    counts[nk] += 1;
                }
            }
            let mut acc = 0_u32;
            let mut new_k = 0_u32;
            for h in (1..=k_usize).rev() {
                acc += counts[h];
                if acc >= (h as u32) {
                    new_k = h as u32;
                    break;
                }
            }
            *out_slot = new_k;
            u64::from(new_k < cur_k)
        })
        .sum();
    Ok((next_owned, changed))
}

// ============================================================================
// 4. LPA SYNCHRONOUS WEIGHTED STEP & DISTRIBUTED MODULARITY REDUCTION
// ============================================================================

pub(crate) fn execute_lpa_step(
    local_engine: &Engine,
    sym: &LocalSymShard,
    iter: u32,
    cur_labels: &[u32],
) -> Result<(Vec<u32>, u64)> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, sym.sym_indices.len())?
    {
        let dev = sym.get_or_upload_device(gpu.as_ref())?;
        return gpu.lpa_step(&dev, iter, cur_labels);
    }
    let m = sym.num_local_nodes;
    let mut next_owned = vec![0_u32; m];
    let changed: u64 = next_owned
        .par_iter_mut()
        .enumerate()
        .map(|(local_u, out_slot)| {
            let global_u = sym.start_node + local_u;
            let s = sym.sym_indptr[local_u];
            let e = sym.sym_indptr[local_u + 1];
            if s == e {
                *out_slot = cur_labels[global_u];
                return 0_u64;
            }

            let mut votes: Vec<(u32, f32)> = (s..e)
                .map(|pos| {
                    (
                        cur_labels[sym.sym_indices[pos] as usize],
                        sym.sym_weights[pos],
                    )
                })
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
                if sum_w > best_w + 1e-6 || ((sum_w - best_w).abs() <= 1e-6 && lbl < best_lbl) {
                    best_w = sum_w;
                    best_lbl = lbl;
                }
            }
            let chosen = if (global_u + (iter as usize)) % 2 == 0 {
                best_lbl
            } else {
                best_lbl.min(cur_labels[global_u])
            };
            *out_slot = chosen;
            u64::from(chosen != cur_labels[global_u])
        })
        .sum();
    Ok((next_owned, changed))
}

pub(crate) fn execute_modularity_shard(
    local_engine: &Engine,
    sym: &LocalSymShard,
    num_comm: usize,
    comm_labels: &[u32],
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, sym.mod_indices.len())?
    {
        let dev = sym.get_or_upload_device(gpu.as_ref())?;
        return gpu.modularity_shard(&dev, num_comm, comm_labels);
    }
    let mut internal_w = vec![0.0_f64; num_comm];
    let mut tot_strength = vec![0.0_f64; num_comm];
    for local_u in 0..sym.num_local_nodes {
        let global_u = sym.start_node + local_u;
        let cu = comm_labels[global_u] as usize;
        tot_strength[cu] += sym.mod_node_strengths[local_u];
        internal_w[cu] += sym.mod_self_loops[local_u];
        let s = sym.mod_indptr[local_u];
        let e = sym.mod_indptr[local_u + 1];
        for pos in s..e {
            let cv = comm_labels[sym.mod_indices[pos] as usize] as usize;
            if cu == cv {
                internal_w[cu] += sym.mod_weights[pos];
            }
        }
    }
    Ok((internal_w, tot_strength, sym.mod_local_total_weight))
}

// ============================================================================
// 5. DISTRIBUTED 2-PHASE DEGREE-ORDERED DAG TRIANGLE COUNTING
// ============================================================================

pub(crate) fn build_local_dag_shard(
    sym: &LocalSymShard,
    global_simple_deg: &[u32],
) -> LocalDagShard {
    let m = sym.num_local_nodes;
    let start = sym.start_node;
    let end = start + m;

    let rows: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|local_u| {
            let u = start + local_u;
            let du = global_simple_deg[u];
            let s = sym.sym_indptr[local_u];
            let e = sym.sym_indptr[local_u + 1];
            let mut row: Vec<u32> = sym.sym_indices[s..e]
                .iter()
                .copied()
                .filter(|&v_u32| {
                    let v = v_u32 as usize;
                    v != u && (du, u) < (global_simple_deg[v], v)
                })
                .collect();
            row.sort_unstable();
            row.dedup();
            row
        })
        .collect();

    let total_nnz: usize = rows.iter().map(Vec::len).sum();
    let mut dag_indptr = Vec::with_capacity(m + 1);
    dag_indptr.push(0);
    let mut dag_indices = Vec::with_capacity(total_nnz);
    let mut mirror_vids = Vec::new();

    for row in rows {
        for v in row {
            let v_usize = v as usize;
            if v_usize < start || v_usize >= end {
                mirror_vids.push(v);
            }
            dag_indices.push(v);
        }
        dag_indptr.push(dag_indices.len());
    }
    mirror_vids.sort_unstable();
    mirror_vids.dedup();

    LocalDagShard {
        start_node: start,
        num_local_nodes: m,
        dag_indptr,
        dag_indices,
        mirror_vids,
        device_cache: Arc::new(OnceLock::new()),
    }
}

pub(crate) fn execute_triangles_shard(
    local_engine: &Engine,
    dag: &LocalDagShard,
    global_num_nodes: usize,
    mirror_dag_indptr: &[usize],
    mirror_dag_indices: &[u32],
) -> Result<(u64, Vec<(u32, u64)>)> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, dag.dag_indices.len())?
    {
        let dev = dag.get_or_upload_device(gpu.as_ref())?;
        return gpu.triangles_shard(
            &dev,
            global_num_nodes,
            mirror_dag_indptr,
            mirror_dag_indices,
        );
    }
    let start = dag.start_node;
    let end = start + dag.num_local_nodes;

    let mut mirror_lookup: AHashMap<u32, usize> = AHashMap::with_capacity(dag.mirror_vids.len());
    for (slot, &vid) in dag.mirror_vids.iter().enumerate() {
        mirror_lookup.insert(vid, slot);
    }

    let node_tris: Vec<AtomicU64> = (0..global_num_nodes).map(|_| AtomicU64::new(0)).collect();

    let local_total: u64 = (0..dag.num_local_nodes)
        .into_par_iter()
        .map(|local_u| {
            let u = start + local_u;
            let us = dag.dag_indptr[local_u];
            let ue = dag.dag_indptr[local_u + 1];
            let row_u = &dag.dag_indices[us..ue];

            let mut sum_tri = 0_u64;
            let mut u_inc = 0_u64;

            for &v_u32 in row_u {
                let v = v_u32 as usize;
                let row_v: &[u32] = if v >= start && v < end {
                    let lv = v - start;
                    &dag.dag_indices[dag.dag_indptr[lv]..dag.dag_indptr[lv + 1]]
                } else if let Some(&mslot) = mirror_lookup.get(&v_u32) {
                    &mirror_dag_indices[mirror_dag_indptr[mslot]..mirror_dag_indptr[mslot + 1]]
                } else {
                    &[]
                };

                let (mut i, mut j) = (0_usize, 0_usize);
                let mut shared_uv = 0_u64;
                while i < row_u.len() && j < row_v.len() {
                    let wu = row_u[i];
                    let wv = row_v[j];
                    if wu == wv {
                        shared_uv += 1;
                        node_tris[wu as usize].fetch_add(1, Ordering::Relaxed);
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
                    node_tris[v].fetch_add(shared_uv, Ordering::Relaxed);
                    sum_tri += shared_uv;
                }
            }
            if u_inc > 0 {
                node_tris[u].fetch_add(u_inc, Ordering::Relaxed);
            }
            sum_tri
        })
        .sum();

    let mut non_zero = Vec::new();
    for (vid, cell) in node_tris.into_iter().enumerate() {
        let count = cell.into_inner();
        if count > 0 {
            non_zero.push((vid as u32, count));
        }
    }
    Ok((local_total, non_zero))
}

// ============================================================================
// 6. BIPARTITE IMPLICIT PPR SCATTER & GATHER ON `EntityTileShard`
// ============================================================================

pub(crate) fn compute_bipartite_shard_df(bsh: &LocalBipartiteShard) -> Vec<u32> {
    let mut df = vec![0_u32; bsh.tile.num_entities];
    for &eid in &bsh.tile.indices {
        df[eid as usize] += 1;
    }
    df
}

pub(crate) fn execute_bipartite_scatter(
    local_engine: &Engine,
    bsh: &LocalBipartiteShard,
    cur_x_owned: &[f32],
) -> Result<(Vec<f32>, f32)> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, bsh.tile.indices.len())?
    {
        let dev = bsh.get_or_upload_device(gpu.as_ref())?;
        return gpu.bipartite_scatter(&dev, cur_x_owned);
    }
    let mut entity_z = vec![0.0_f32; bsh.tile.num_entities];
    let mut dangling_mass = 0.0_f32;

    for (local_u, &xu) in cur_x_owned.iter().enumerate().take(bsh.tile.num_nodes) {
        if xu == 0.0 {
            continue;
        }
        let du = bsh.tile.node_weight_sums[local_u];
        if du <= 0.0 {
            dangling_mass += xu;
            continue;
        }
        let scaled = xu / du;
        let s = bsh.tile.indptr[local_u] as usize;
        let e = bsh.tile.indptr[local_u + 1] as usize;
        for &eid in &bsh.tile.indices[s..e] {
            let e_idx = eid as usize;
            entity_z[e_idx] += scaled * bsh.idf_weights[e_idx];
        }
    }
    Ok((entity_z, dangling_mass))
}

pub(crate) fn execute_bipartite_gather(
    local_engine: &Engine,
    bsh: &LocalBipartiteShard,
    restart_coeff: f32,
    alpha: f32,
    cur_x_owned: &[f32],
    z_scaled: &[f32],
) -> Result<(Vec<f32>, f32)> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, bsh.tile.indices.len())?
    {
        let dev = bsh.get_or_upload_device(gpu.as_ref())?;
        return gpu.bipartite_gather(&dev, restart_coeff, alpha, cur_x_owned, z_scaled);
    }
    let m = bsh.tile.num_nodes;
    let mut next_x = vec![0.0_f32; m];
    let diff_sum: f32 = next_x
        .par_iter_mut()
        .enumerate()
        .map(|(local_u, out_val)| {
            let s = bsh.tile.indptr[local_u] as usize;
            let e = bsh.tile.indptr[local_u + 1] as usize;
            let mut walk_sum = 0.0_f32;
            for &eid in &bsh.tile.indices[s..e] {
                walk_sum += z_scaled[eid as usize];
            }
            let updated = restart_coeff * bsh.seed_slice[local_u] + alpha * walk_sum;
            let diff = (updated - cur_x_owned[local_u]).abs();
            *out_val = updated;
            diff
        })
        .sum();
    Ok((next_x, diff_sum))
}

// ============================================================================
// 7. DISTRIBUTED DENSE COSINE KNN TILE KERNEL
// ============================================================================

pub(crate) fn execute_build_cosine_tile(
    local_engine: &Engine,
    top_k: usize,
    threshold_tau: f32,
    anchor: VectorTileShard,
    all_shards: Vec<VectorTileShard>,
) -> Result<CsrTileWire> {
    let mut workspace = TopKHeapWorkspace::new(anchor.start_node_id, anchor.num_nodes, top_k)?;
    for incoming in all_shards {
        let work_est = anchor
            .num_nodes
            .saturating_mul(incoming.num_nodes)
            .saturating_mul(anchor.dim);
        let kernel =
            global_registry().resolve_kernel(local_engine, KernelOp::CosineKnn, work_est, top_k)?;
        kernel.cosine_knn_tile(&anchor, &incoming, threshold_tau, &mut workspace)?;
    }
    let csr = workspace.into_csr_tile()?;
    Ok(CsrTileWire {
        num_nodes: csr.num_nodes,
        indptr: csr.indptr,
        indices: csr.indices,
        weights: csr.weights,
    })
}
