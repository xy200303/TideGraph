use crate::{
    GraphPartitionShard,
    device::{Device, ShardDevice},
};
use tg_backend::{Engine, SymShardView};
use tg_core::Result;

/// Worker-local symmetrized neighborhood cache derived 100% locally from a [`GraphPartitionShard`]'s
/// outgoing CSR + incoming CSC slices (zero cross-worker edge shuffle required).
#[derive(Debug)]
pub(crate) struct LocalSymShard {
    pub start_node: usize,
    pub num_local_nodes: usize,
    /// Symmetrized CSR `indptr` (`max(w_out, w_in)` per neighbor, matching `CsrGraph::to_undirected`).
    pub sym_indptr: tg_core::WorkspaceBuffer<usize>,
    pub sym_indices: tg_core::WorkspaceBuffer<u32>,
    pub sym_weights: tg_core::WorkspaceBuffer<f32>,
    /// Simple undirected degree per owned vertex (excluding self-loops `v == u`).
    pub simple_deg: tg_core::WorkspaceBuffer<u32>,
    /// Symmetrized modularity CSR (`0.5 * (w_out + w_in)` for `v != u`, `self_loops` for `v == u`),
    /// matching `SymGraph::from_csr` on both directed and undirected graphs.
    pub mod_indptr: tg_core::WorkspaceBuffer<usize>,
    pub mod_indices: tg_core::WorkspaceBuffer<u32>,
    pub mod_weights: tg_core::WorkspaceBuffer<f64>,
    pub mod_self_loops: tg_core::WorkspaceBuffer<f64>,
    pub mod_node_strengths: tg_core::WorkspaceBuffer<f64>,
    pub mod_local_total_weight: f64,
    pub num_slots: usize,
    pub weighted: bool,
    pub device_cache: ShardDevice,
}

pub(super) fn sort_neighbors(row: &mut [(u32, f32)]) {
    row.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
}

impl LocalSymShard {
    pub fn from_partition_shard(s: &GraphPartitionShard) -> Result<Self> {
        Self::project(s, true, false)
    }

    // A single reusable row replaces per-vertex vectors. Directed voting
    // deduplicates by maximum weight. Undirected LPA keeps parallel votes.
    // The positive-weight modularity projection has a separate reduction.
    pub(crate) fn project(
        s: &GraphPartitionShard,
        weighted: bool,
        keep_parallel: bool,
    ) -> Result<Self> {
        s.validate_shape()?;
        let m = s.num_local_nodes;
        let cap = s.out_indices.len().saturating_add(if keep_parallel {
            0
        } else {
            s.in_local_or_mirror_srcs.len()
        });
        let max_row = (0..m)
            .map(|i| {
                (s.out_indptr[i + 1] - s.out_indptr[i]) as usize
                    + if keep_parallel {
                        0
                    } else {
                        (s.in_indptr[i + 1] - s.in_indptr[i]) as usize
                    }
            })
            .max()
            .unwrap_or_default();
        let ws = tg_core::Workspace::local();
        let mut row = ws.with_capacity(max_row)?;
        let mut out = Self {
            start_node: s.start_node,
            num_local_nodes: m,
            weighted,
            sym_indptr: ws.with_capacity(m + 1)?,
            sym_indices: ws.with_capacity(cap)?,
            simple_deg: ws.with_capacity(m)?,
            sym_weights: ws.with_capacity(if weighted { cap } else { 0 })?,
            mod_indptr: ws.with_capacity(if weighted { m + 1 } else { 0 })?,
            mod_indices: ws.with_capacity(if weighted { cap } else { 0 })?,
            mod_weights: ws.with_capacity(if weighted { cap } else { 0 })?,
            mod_self_loops: ws.with_capacity(if weighted { m } else { 0 })?,
            mod_node_strengths: ws.with_capacity(if weighted { m } else { 0 })?,
            mod_local_total_weight: 0.,
            num_slots: 0,
            device_cache: Default::default(),
        };
        if weighted {
            out.mod_indptr.push(0)?;
        }
        out.sym_indptr.push(0)?;
        for i in 0..m {
            let u = (s.start_node + i) as u32;
            row.clear();
            for pos in s.out_indptr[i] as usize..s.out_indptr[i + 1] as usize {
                row.push((s.out_indices[pos], s.out_weights[pos]))?;
            }
            if !keep_parallel {
                for pos in s.in_indptr[i] as usize..s.in_indptr[i + 1] as usize {
                    let slot = s.in_local_or_mirror_srcs[pos] as usize;
                    let v = if slot < m {
                        (s.start_node + slot) as u32
                    } else {
                        s.mirror_gids[slot - m]
                    };
                    if v != u {
                        row.push((v, s.in_raw_weights[pos]))?;
                    }
                }
            }
            if keep_parallel {
                for &(v, w) in &row {
                    out.sym_indices.push(v)?;
                    out.sym_weights.push(w)?;
                }
            }
            sort_neighbors(&mut row);
            let mut degree = 0;
            let mut loops = 0.;
            let mut strength = 0.;
            for group in row.chunk_by(|a, b| a.0 == b.0) {
                let (v, max_weight) = group[0];
                degree += u32::from(v != u);
                if !keep_parallel && (weighted || v != u) {
                    out.sym_indices.push(v)?;
                    if weighted {
                        out.sym_weights.push(max_weight)?;
                    }
                }
                if weighted {
                    let positive = group
                        .iter()
                        .filter(|(_, w)| *w > 0.)
                        .map(|&(_, w)| f64::from(w))
                        .sum::<f64>();
                    if u == v {
                        loops = positive;
                    } else if positive > 0. {
                        let w = if keep_parallel {
                            positive
                        } else {
                            positive * 0.5
                        };
                        out.mod_indices.push(v)?;
                        out.mod_weights.push(w)?;
                        strength += w;
                    }
                }
            }
            out.simple_deg.push(degree)?;
            out.sym_indptr.push(out.sym_indices.len())?;
            if weighted {
                out.mod_indptr.push(out.mod_indices.len())?;
                out.mod_self_loops.push(loops)?;
                out.mod_node_strengths.push(strength + loops)?;
                out.mod_local_total_weight += strength + loops;
            }
        }
        Ok(out)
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
            num_slots: self.num_slots,
            weighted: self.weighted,
        }
    }

    pub(crate) fn bind_device(&self, engine: &Engine) -> Result<Option<Device>> {
        self.device_cache.bind(
            engine,
            if self.weighted {
                tg_backend::ShardOp::Lpa
            } else {
                tg_backend::ShardOp::KCore
            },
            self.sym_indices.len().max(self.mod_indices.len()),
            |plugin| plugin.upload_sym_shard(&self.as_view()),
        )
    }
}
