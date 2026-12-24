//! Worker-local $1/P$-partitioned shard execution kernels for extended distributed operators:
//! - `hits` (forward CSR Hub step paired with Pull CSC Authority step)
//! - `sssp` (non-negative weight check + active-frontier sparse edge relaxation)
//! - `k_core` (Montresor-De Pellegrini-Miorandi distributed $h$-index coreness convergence)
//! - `lpa` (synchronous weighted Label Propagation + distributed Modularity $Q$ reduction)
//! - `triangles` & `clustering_coefficient` (2-phase Degree-Ordered DAG wedge intersection with 1-hop mirror DAG rows)
//! - `implicit_ppr` (2-step bipartite `Node -> Feature -> Node` scatter/gather without $O(N^2)$ projection)
//! - `build_cosine_knn` (distributed L2-normalized `VectorTileShard` Top-$K$ Cosine KNN)

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ahash::AHashMap;
use rayon::prelude::*;
use tg_backend::{
    BipartiteShardView, CandidateBlocking, CompiledExpr, DagShardView, EdgeDirectionMode,
    EdgeFeatureTable, EdgeKernelSpec, Engine, EvalContext, KernelExpr, KernelOp, NodeFeatureTable,
    OpaqueDeviceShard, PropagateDirection, PropagateReduceOp, PropagateSpec, ShardComputePlugin,
    SymShardView, TopKHeapWorkspace, global_registry,
};
use tg_core::{EntityTileShard, Error, Result, VectorTileShard};

use crate::partitioner::GraphPartitionShard;
use crate::protocol::CsrTileWire;
use crate::wire::{
    CoarsenedShardPart, DecodedLeidenMoveReq, LeidenLevelShard, LeidenQualityPart,
    ShardVertexNeighborhood,
};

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

// ============================================================================
// 8. DISTRIBUTED PROGRAMMABLE EDGE KERNEL & SPARSE-BOUNDARY PROPAGATE
// ============================================================================

pub(crate) fn expr_uses_extra_edge_meta(expr: &KernelExpr) -> bool {
    match expr {
        KernelExpr::EdgeAttr { .. } | KernelExpr::EdgeTimestamp => true,
        KernelExpr::Let { value, body, .. } => {
            expr_uses_extra_edge_meta(value) || expr_uses_extra_edge_meta(body)
        }
        KernelExpr::Unary { arg, .. } => expr_uses_extra_edge_meta(arg),
        KernelExpr::Binary { lhs, rhs, .. } => {
            expr_uses_extra_edge_meta(lhs) || expr_uses_extra_edge_meta(rhs)
        }
        KernelExpr::Clamp { val, lo, hi } => {
            expr_uses_extra_edge_meta(val)
                || expr_uses_extra_edge_meta(lo)
                || expr_uses_extra_edge_meta(hi)
        }
        KernelExpr::Select {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_uses_extra_edge_meta(cond)
                || expr_uses_extra_edge_meta(then_expr)
                || expr_uses_extra_edge_meta(else_expr)
        }
        _ => false,
    }
}

pub(crate) fn validate_distributed_propagate_spec(
    backend_name: &str,
    spec: &PropagateSpec,
) -> Result<()> {
    let uses_extra = spec
        .active_expr
        .as_ref()
        .is_some_and(expr_uses_extra_edge_meta)
        || expr_uses_extra_edge_meta(&spec.message_expr)
        || expr_uses_extra_edge_meta(&spec.update_expr);
    if uses_extra {
        return Err(Error::BackendUnsupported {
            backend: backend_name.to_string(),
            algorithm: "propagate".to_string(),
            reason: "distributed partitioned shards carry topological edge weights only; fold extra Arrow edge columns or timestamps via map_edges_kernel first, or run on Engine::Cpu / Engine::Gpu".into(),
        });
    }
    Ok(())
}

/// Evaluate a `1/P` anchor vertex slice `[anchor_start .. anchor_start + anchor_count)` of [`EdgeKernelSpec`]
/// on a worker using `local_engine` (GPU WGSL pipeline cache or multi-core CPU Rayon).
pub(crate) fn execute_build_custom_kernel_tile(
    local_engine: &Engine,
    anchor_start: usize,
    anchor_count: usize,
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
) -> Result<CsrTileWire> {
    let n = nodes.num_nodes;
    if anchor_count == 0 || n == 0 {
        return Ok(CsrTileWire {
            num_nodes: 0,
            indptr: vec![0],
            indices: Vec::new(),
            weights: Vec::new(),
        });
    }

    if matches!(spec.blocking, CandidateBlocking::AllPairs) && spec.top_k > 0 {
        let work_est = anchor_count.saturating_mul(n);
        let kernel = global_registry().resolve_kernel(
            local_engine,
            KernelOp::CustomEdgeKernel,
            work_est,
            spec.top_k,
        )?;
        let mut ws = TopKHeapWorkspace::new(anchor_start as u32, anchor_count, spec.top_k)?;
        let tile = spec.tile_nodes.max(1);
        let num_tiles = n.div_ceil(tile);
        for tb in 0..num_tiles {
            let b_start = tb * tile;
            let b_cnt = (b_start + tile).min(n) - b_start;
            kernel.custom_edge_kernel_tile(
                nodes,
                spec,
                anchor_start,
                anchor_count,
                b_start,
                b_cnt,
                &mut ws,
            )?;
        }
        let csr = ws.into_csr_tile()?;
        return Ok(CsrTileWire {
            num_nodes: csr.num_nodes,
            indptr: csr.indptr,
            indices: csr.indices,
            weights: csr.weights,
        });
    }

    if local_engine.is_explicit_gpu() {
        return Err(Error::BackendUnsupported {
            backend: local_engine.as_str().to_string(),
            algorithm: "build_from_kernel".to_string(),
            reason: "GPU worker custom_edge_kernel requires CandidateBlocking::AllPairs and 1 <= top_k <= 128".into(),
        });
    }

    let mut tile_spec = spec.clone();
    tile_spec.edge_attrs.clear();
    if tile_spec.direction == EdgeDirectionMode::Undirected {
        // Coordinator symmetrizes `to_undirected()` after concatenating all worker tiles; keep
        // undirected pair scoring `max(f(u,v), f(v,u))` per row via `custom_edge_kernel_tile` if `AllPairs`,
        // or slice rows `[anchor_start .. anchor_end)` from `build_from_kernel_cpu`.
    }
    let full_csr = tg_runtime::build_from_kernel_cpu(nodes, &tile_spec)?;
    let end_row = (anchor_start + anchor_count).min(n);
    let base_edge = full_csr.indptr[anchor_start];
    let end_edge = full_csr.indptr[end_row];
    let indptr: Vec<i64> = full_csr.indptr[anchor_start..=end_row]
        .iter()
        .map(|&p| p - base_edge)
        .collect();
    let indices = full_csr.indices[(base_edge as usize)..(end_edge as usize)].to_vec();
    let weights = full_csr.weights[(base_edge as usize)..(end_edge as usize)].to_vec();
    Ok(CsrTileWire {
        num_nodes: end_row - anchor_start,
        indptr,
        indices,
        weights,
    })
}

#[inline]
fn prop_l1_diff(a: f32, b: f32) -> f64 {
    if a.to_bits() == b.to_bits() {
        return 0.0;
    }
    let d = (a as f64) - (b as f64);
    if d.is_nan() { 0.0 } else { d.abs() }
}

/// Worker-cached state for [`PropagateSpec`] enabling sparse boundary mirror exchange per superstep.
pub(crate) struct LocalPropagateJob {
    pub spec: PropagateSpec,
    pub active_prog: Option<CompiledExpr>,
    pub msg_prog: CompiledExpr,
    pub upd_prog: CompiledExpr,
    pub global_out_degs: Vec<u32>,
    pub global_in_degs: Vec<u32>,
    pub global_out_wsums: Vec<f32>,
    /// Sorted unique remote vertex IDs (`gid < start_node || gid >= start_node + num_local_nodes`)
    /// pulled by this worker's edges.
    pub boundary_gids: Vec<u32>,
    /// Worker-local copy of `[global_num_nodes * channels]`, updated exclusively on `owned` + `boundary_gids` slots.
    pub cur_global_states: Mutex<Vec<f32>>,
}

impl LocalPropagateJob {
    pub fn new(
        mut spec: PropagateSpec,
        shard: &GraphPartitionShard,
        sym: Option<&LocalSymShard>,
        global_out_degs: Vec<u32>,
        global_in_degs: Vec<u32>,
        global_out_wsums: Vec<f32>,
    ) -> Result<Self> {
        validate_distributed_propagate_spec("distributed", &spec)?;
        if let Some(ref mut nt) = spec.node_features {
            nt.ensure_derived_caches()?;
        }
        let nodes_ref = spec.node_features.as_ref();
        let empty_edges = EdgeFeatureTable::default();
        let active_prog = match &spec.active_expr {
            Some(e) => Some(CompiledExpr::compile(e, nodes_ref, Some(&empty_edges))?),
            None => None,
        };
        let msg_prog = CompiledExpr::compile(&spec.message_expr, nodes_ref, Some(&empty_edges))?;
        let upd_prog = CompiledExpr::compile(&spec.update_expr, nodes_ref, Some(&empty_edges))?;

        let start = shard.start_node;
        let end = start + shard.num_local_nodes;
        let boundary_gids: Vec<u32> = match spec.direction {
            PropagateDirection::OutToIn => shard.mirror_gids.clone(),
            PropagateDirection::InToOut => {
                let mut v: Vec<u32> = shard
                    .out_indices
                    .iter()
                    .copied()
                    .filter(|&gid| (gid as usize) < start || (gid as usize) >= end)
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            }
            PropagateDirection::Undirected => {
                let sym_sh = sym.ok_or_else(|| {
                    Error::Internal("Undirected LocalPropagateJob requires LocalSymShard".into())
                })?;
                let mut v: Vec<u32> = sym_sh
                    .sym_indices
                    .iter()
                    .copied()
                    .filter(|&gid| (gid as usize) < start || (gid as usize) >= end)
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            }
        };

        let init_copy = spec.init_state.clone();
        Ok(Self {
            spec,
            active_prog,
            msg_prog,
            upd_prog,
            global_out_degs,
            global_in_degs,
            global_out_wsums,
            boundary_gids,
            cur_global_states: Mutex::new(init_copy),
        })
    }
}

pub(crate) fn execute_propagate_step(
    local_engine: &Engine,
    job: &LocalPropagateJob,
    shard: &GraphPartitionShard,
    sym: Option<&LocalSymShard>,
    iter: u32,
    boundary_states: &[f32],
) -> Result<(Vec<f32>, f64)> {
    let m = shard.num_local_nodes;
    let channels = job.spec.channels.max(1);
    if m == 0 {
        return Ok((Vec::new(), 0.0));
    }
    if boundary_states.len() != job.boundary_gids.len() * channels {
        return Err(Error::InvalidArgument(format!(
            "propagate boundary_states length {} != boundary_gids ({}) * channels ({})",
            boundary_states.len(),
            job.boundary_gids.len(),
            channels
        )));
    }

    let mut states_guard = job
        .cur_global_states
        .lock()
        .map_err(|_| Error::Internal("poisoned LocalPropagateJob state mutex".into()))?;
    for (b_idx, &gid_u32) in job.boundary_gids.iter().enumerate() {
        let gid = gid_u32 as usize;
        let dst = &mut states_guard[(gid * channels)..((gid + 1) * channels)];
        let src = &boundary_states[(b_idx * channels)..((b_idx + 1) * channels)];
        dst.copy_from_slice(src);
    }

    let work_est = match job.spec.direction {
        PropagateDirection::Undirected => sym.map_or(m, |s| s.sym_indices.len().max(m)),
        _ => shard.edge_work_estimate(),
    };

    if let Some(gpu) = global_registry().resolve_shard_plugin(local_engine, work_est)? {
        let dev = match job.spec.direction {
            PropagateDirection::Undirected => {
                let sym_sh = sym.ok_or_else(|| {
                    Error::Internal("Undirected GPU propagate_step requires LocalSymShard".into())
                })?;
                sym_sh.get_or_upload_device(gpu.as_ref())?
            }
            _ => shard.get_or_upload_device(gpu.as_ref())?,
        };
        let (next_owned, local_diff) = gpu.propagate_step(
            &dev,
            &job.spec,
            iter,
            &states_guard,
            &job.global_out_degs,
            &job.global_in_degs,
            &job.global_out_wsums,
        )?;
        let s_off = shard.start_node * channels;
        states_guard[s_off..(s_off + m * channels)].copy_from_slice(&next_owned);
        return Ok((next_owned, local_diff));
    }

    let cur_states: &[f32] = &states_guard;
    let nodes_ref = job.spec.node_features.as_ref();
    let empty_edges = EdgeFeatureTable::default();
    let mut next_owned = vec![0.0_f32; m * channels];

    next_owned
        .par_chunks_mut(channels)
        .enumerate()
        .for_each(|(local_v, out_row)| {
            let v_gid = shard.start_node + local_v;
            for (c, out_slot) in out_row.iter_mut().enumerate() {
                let mut acc = job.spec.reduce_op.identity();
                let mut active_cnt = 0_u32;

                match job.spec.direction {
                    PropagateDirection::OutToIn => {
                        let s = shard.in_indptr[local_v] as usize;
                        let e = shard.in_indptr[local_v + 1] as usize;
                        for pos in s..e {
                            let raw = shard.in_local_or_mirror_srcs[pos] as usize;
                            let u_gid = if raw < m {
                                shard.start_node + raw
                            } else {
                                shard.mirror_gids[raw - m] as usize
                            };
                            let w = shard.in_raw_weights[pos];
                            let ctx = EvalContext {
                                u: u_gid,
                                v: v_gid,
                                nodes: nodes_ref,
                                edges: Some(&empty_edges),
                                edge_idx: 0,
                                edge_weight: w,
                                edge_ts_ms: None,
                                states: cur_states,
                                init_states: &job.spec.init_state,
                                channels,
                                cur_channel: c,
                                agg_val: 0.0,
                                has_msg: false,
                                out_degrees: &job.global_out_degs,
                                in_degrees: &job.global_in_degs,
                                out_weight_sums: &job.global_out_wsums,
                                iter,
                            };
                            if let Some(ref ap) = job.active_prog
                                && ap.eval(&ctx) == 0.0
                            {
                                continue;
                            }
                            let msg = job.msg_prog.eval(&ctx);
                            acc = job.spec.reduce_op.combine(acc, msg);
                            active_cnt += 1;
                        }
                    }
                    PropagateDirection::InToOut => {
                        let s = shard.out_indptr[local_v] as usize;
                        let e = shard.out_indptr[local_v + 1] as usize;
                        for pos in s..e {
                            let u_gid = shard.out_indices[pos] as usize;
                            let w = shard.out_weights[pos];
                            let ctx = EvalContext {
                                u: u_gid,
                                v: v_gid,
                                nodes: nodes_ref,
                                edges: Some(&empty_edges),
                                edge_idx: 0,
                                edge_weight: w,
                                edge_ts_ms: None,
                                states: cur_states,
                                init_states: &job.spec.init_state,
                                channels,
                                cur_channel: c,
                                agg_val: 0.0,
                                has_msg: false,
                                out_degrees: &job.global_out_degs,
                                in_degrees: &job.global_in_degs,
                                out_weight_sums: &job.global_out_wsums,
                                iter,
                            };
                            if let Some(ref ap) = job.active_prog
                                && ap.eval(&ctx) == 0.0
                            {
                                continue;
                            }
                            let msg = job.msg_prog.eval(&ctx);
                            acc = job.spec.reduce_op.combine(acc, msg);
                            active_cnt += 1;
                        }
                    }
                    PropagateDirection::Undirected => {
                        if let Some(sym_sh) = sym {
                            let s = sym_sh.sym_indptr[local_v];
                            let e = sym_sh.sym_indptr[local_v + 1];
                            for pos in s..e {
                                let u_gid = sym_sh.sym_indices[pos] as usize;
                                let w = sym_sh.sym_weights[pos];
                                let ctx = EvalContext {
                                    u: u_gid,
                                    v: v_gid,
                                    nodes: nodes_ref,
                                    edges: Some(&empty_edges),
                                    edge_idx: 0,
                                    edge_weight: w,
                                    edge_ts_ms: None,
                                    states: cur_states,
                                    init_states: &job.spec.init_state,
                                    channels,
                                    cur_channel: c,
                                    agg_val: 0.0,
                                    has_msg: false,
                                    out_degrees: &job.global_out_degs,
                                    in_degrees: &job.global_in_degs,
                                    out_weight_sums: &job.global_out_wsums,
                                    iter,
                                };
                                if let Some(ref ap) = job.active_prog
                                    && ap.eval(&ctx) == 0.0
                                {
                                    continue;
                                }
                                let msg = job.msg_prog.eval(&ctx);
                                acc = job.spec.reduce_op.combine(acc, msg);
                                active_cnt += 1;
                            }
                        }
                    }
                }

                let has_msg = active_cnt > 0;
                let agg_val = if !has_msg {
                    0.0
                } else if job.spec.reduce_op == PropagateReduceOp::Mean {
                    acc / (active_cnt as f32)
                } else {
                    acc
                };
                let upd_ctx = EvalContext {
                    u: v_gid,
                    v: v_gid,
                    nodes: nodes_ref,
                    edges: Some(&empty_edges),
                    edge_idx: 0,
                    edge_weight: 0.0,
                    edge_ts_ms: None,
                    states: cur_states,
                    init_states: &job.spec.init_state,
                    channels,
                    cur_channel: c,
                    agg_val,
                    has_msg,
                    out_degrees: &job.global_out_degs,
                    in_degrees: &job.global_in_degs,
                    out_weight_sums: &job.global_out_wsums,
                    iter,
                };
                *out_slot = job.upd_prog.eval(&upd_ctx);
            }
        });

    let s_off = shard.start_node * channels;
    let prev_owned = &states_guard[s_off..(s_off + m * channels)];
    let local_diff: f64 = next_owned
        .iter()
        .zip(prev_owned.iter())
        .map(|(&a, &b)| prop_l1_diff(a, b))
        .sum();
    states_guard[s_off..(s_off + m * channels)].copy_from_slice(&next_owned);

    Ok((next_owned, local_diff))
}

// ============================================================================
// 9. CROSS-SHARD FRONTIER NEIGHBORHOOD LOOKUP (`OP_SHARD_NEIGHBORS`)
// ============================================================================

pub(crate) fn execute_shard_neighbors(
    shard: &GraphPartitionShard,
    include_incoming: bool,
    frontier: &[u32],
) -> Vec<ShardVertexNeighborhood> {
    let start = shard.start_node;
    let m = shard.num_local_nodes;
    let end = start + m;
    let mut rows = Vec::with_capacity(frontier.len());

    for &gid in frontier {
        let u = gid as usize;
        if u < start || u >= end {
            continue;
        }
        let local_u = u - start;
        let os = shard.out_indptr[local_u] as usize;
        let oe = shard.out_indptr[local_u + 1] as usize;
        let mut out_edges = Vec::with_capacity(oe - os);
        for pos in os..oe {
            out_edges.push((shard.out_indices[pos], shard.out_weights[pos]));
        }

        let is = shard.in_indptr[local_u] as usize;
        let ie = shard.in_indptr[local_u + 1] as usize;
        let total_deg = ((oe - os) + (ie - is)) as u32;

        let mut in_edges = Vec::new();
        if include_incoming && ie > is {
            in_edges.reserve(ie - is);
            for pos in is..ie {
                let mapped = shard.in_local_or_mirror_srcs[pos] as usize;
                let src_gid = if mapped < m {
                    (start + mapped) as u32
                } else {
                    shard.mirror_gids[mapped - m]
                };
                in_edges.push((src_gid, shard.in_raw_weights[pos]));
            }
        }

        rows.push(ShardVertexNeighborhood {
            vid: gid,
            total_deg,
            out_edges,
            in_edges,
        });
    }
    rows
}

// ============================================================================
// 10. MULTI-LEVEL COARSENING DISTRIBUTED LEIDEN (`OP_LEIDEN_*`)
// ============================================================================

impl LeidenLevelShard {
    pub(crate) fn from_local_sym(sym: &LocalSymShard) -> Self {
        Self {
            start_node: sym.start_node,
            num_local_nodes: sym.num_local_nodes,
            mod_indptr: sym.mod_indptr.clone(),
            mod_indices: sym.mod_indices.clone(),
            mod_weights: sym.mod_weights.clone(),
            mod_self_loops: sym.mod_self_loops.clone(),
            mod_node_strengths: sym.mod_node_strengths.clone(),
            node_sizes: vec![1.0_f64; sym.num_local_nodes],
            local_total_weight: sym.mod_local_total_weight,
        }
    }
}

pub(crate) fn execute_leiden_move_shard(
    lsh: &LeidenLevelShard,
    req: &DecodedLeidenMoveReq,
) -> (Vec<u32>, u64) {
    let n = req.labels.len();
    let m = lsh.num_local_nodes;
    let start = lsh.start_node;
    let cmod = req.color_mod.max(1);
    let mut labels = req.labels.clone();
    let mut comm_mass = req.comm_mass.clone();

    let mut acc_weight = vec![0.0_f64; n];
    let mut acc_stamp = vec![0_u32; n];
    let mut touched = Vec::<u32>::with_capacity(64);
    let mut epoch = 0_u32;
    let mut moved = 0_u64;

    for local_u in 0..m {
        let u = start + local_u;
        let color = ((u as u32).wrapping_mul(2_654_435_761)) >> 28;
        if cmod > 1 && (color % cmod) != req.color_bucket {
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
        let mu = if req.is_cpm {
            lsh.node_sizes[local_u]
        } else {
            lsh.mod_node_strengths[local_u]
        };

        acc_stamp[old_c as usize] = epoch;
        acc_weight[old_c as usize] = 0.0;
        touched.push(old_c);

        for pos in s..e {
            let v = lsh.mod_indices[pos] as usize;
            let cv = labels[v];
            let cv_idx = cv as usize;
            if acc_stamp[cv_idx] != epoch {
                acc_stamp[cv_idx] = epoch;
                acc_weight[cv_idx] = lsh.mod_weights[pos];
                touched.push(cv);
            } else {
                acc_weight[cv_idx] += lsh.mod_weights[pos];
            }
        }

        comm_mass[old_c as usize] -= mu;
        let base_gain =
            acc_weight[old_c as usize] - req.penalty_scale * mu * comm_mass[old_c as usize];

        let mut best_c = old_c;
        let mut best_delta = 0.0_f64;

        for &cand_c in &touched {
            if cand_c == old_c {
                continue;
            }
            let gain =
                acc_weight[cand_c as usize] - req.penalty_scale * mu * comm_mass[cand_c as usize];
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

    (labels[start..(start + m)].to_vec(), moved)
}

pub(crate) fn execute_leiden_intra_wcc_shard(
    lsh: &LeidenLevelShard,
    comm_labels: &[u32],
    comp_labels: &[u32],
) -> Vec<(u32, u32)> {
    let mut proposals = Vec::new();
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
                proposals.push((v_u32, lu));
            } else if lv < lu {
                proposals.push((u as u32, lv));
            }
        }
    }
    proposals
}

pub(crate) fn execute_leiden_coarsen_shard(
    lsh: &LeidenLevelShard,
    num_comm: usize,
    labels: &[u32],
) -> CoarsenedShardPart {
    let mut self_loops = vec![0.0_f64; num_comm];
    let mut super_sizes = vec![0.0_f64; num_comm];
    let mut edge_agg: AHashMap<(u32, u32), f64> = AHashMap::new();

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
                *edge_agg.entry((cu, cv)).or_insert(0.0) += w;
            }
        }
    }

    let mut super_edges: Vec<(u32, u32, f64)> =
        edge_agg.into_iter().map(|((u, v), w)| (u, v, w)).collect();
    super_edges.sort_unstable_by_key(|&(u, v, _)| (u, v));
    (self_loops, super_sizes, super_edges)
}

pub(crate) fn execute_leiden_quality_shard(
    lsh: &LeidenLevelShard,
    num_comm: usize,
    labels: &[u32],
) -> LeidenQualityPart {
    let mut internal_w = vec![0.0_f64; num_comm];
    let mut tot_strength = vec![0.0_f64; num_comm];
    let mut tot_size = vec![0.0_f64; num_comm];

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
    (internal_w, tot_strength, tot_size, lsh.local_total_weight)
}

pub(crate) fn build_coarsened_leiden_shards(
    num_comm: usize,
    world_size: usize,
    parts: Vec<CoarsenedShardPart>,
) -> Vec<LeidenLevelShard> {
    let mut self_loops = vec![0.0_f64; num_comm];
    let mut super_sizes = vec![0.0_f64; num_comm];
    let mut super_adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); num_comm];

    for (sl, sz, edges) in parts {
        for c in 0..num_comm {
            self_loops[c] += sl[c];
            super_sizes[c] += sz[c];
        }
        for (cu, cv, w) in edges {
            super_adj[cu as usize].push((cv, w));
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

    let chunk = if num_comm == 0 {
        1
    } else {
        num_comm.div_ceil(world_size.max(1)).max(1)
    };
    let mut shards = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let start = (rank * chunk).min(num_comm);
        let end = ((rank + 1) * chunk).min(num_comm);
        let m = end - start;
        let nnz: usize = super_adj[start..end].iter().map(Vec::len).sum();
        let mut mod_indptr = Vec::with_capacity(m + 1);
        mod_indptr.push(0_usize);
        let mut mod_indices = Vec::with_capacity(nnz);
        let mut mod_weights = Vec::with_capacity(nnz);
        let mut mod_node_strengths = Vec::with_capacity(m);
        let mut local_total_weight = 0.0_f64;

        for c in start..end {
            let mut st = self_loops[c];
            for &(nbr, w) in &super_adj[c] {
                mod_indices.push(nbr);
                mod_weights.push(w);
                st += w;
            }
            mod_indptr.push(mod_indices.len());
            mod_node_strengths.push(st);
            local_total_weight += st;
        }

        shards.push(LeidenLevelShard {
            start_node: start,
            num_local_nodes: m,
            mod_indptr,
            mod_indices,
            mod_weights,
            mod_self_loops: self_loops[start..end].to_vec(),
            mod_node_strengths,
            node_sizes: super_sizes[start..end].to_vec(),
            local_total_weight,
        });
    }
    shards
}
