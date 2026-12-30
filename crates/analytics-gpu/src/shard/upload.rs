//! Validate layouts, upload each shard once and check opaque handles at the plugin boundary.
use super::layout::{GpuBipartiteShard, GpuCompactShard, GpuPartitionShard, GpuSymShard, Matrix};
use super::wgpu::buffers::{storage_f32_buf, storage_u32_buf};
use super::wgpu::pipeline::shared_shard_pipelines;
use crate::resident::HUB_DEGREE_THRESHOLD;
use tg_backend::{BipartiteShardView, OpaqueDeviceShard, PartitionShardView, SymShardView};
use tg_core::{Error, Result};
use tg_kernels_gpu::wgpu::shared_wgpu_context;

#[cfg(test)]
std::thread_local! {
    pub(super) static MATRIX_UPLOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn pointers(indptr: &[i64], rows: usize, edges: usize) -> Result<Vec<u32>> {
    if edges > u32::MAX as usize {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "distributed_shard_upload".into(),
            reason: "worker shard exceeds 4.29B edges per partition".into(),
        });
    }
    if indptr.len() != rows.saturating_add(1)
        || indptr.first() != Some(&0)
        || indptr.last() != Some(&(edges as i64))
        || indptr.windows(2).any(|row| row[1] < row[0])
    {
        return Err(Error::InvalidArgument("invalid device shard indptr".into()));
    }
    tg_core::workspace::staging::map(indptr.iter().map(|&i| i as u32))
}

fn hubs(indptr: &[u32]) -> Result<tg_core::WorkspaceBuffer<u32>> {
    tg_core::Workspace::local().collect(
        indptr.windows(2).enumerate().filter_map(|(row, ptr)| {
            (ptr[1] - ptr[0] >= HUB_DEGREE_THRESHOLD).then_some(row as u32)
        }),
    )
}

fn remote_id(view: &PartitionShardView<'_>, id: u32) -> bool {
    let id = id as usize;
    id < view.global_num_nodes
        && (id < view.start_node || id - view.start_node >= view.num_local_nodes)
}

impl Matrix {
    pub(super) fn upload(view: &PartitionShardView<'_>, out_indices: &[u32]) -> Result<Self> {
        let m = view.num_local_nodes;
        let n = view.global_num_nodes;
        if n > u32::MAX as usize
            || view.start_node > n
            || m > n - view.start_node
            || view.mirror_gids.len() > n - m
            || view.mirror_gids.iter().any(|&id| !remote_id(view, id))
            || view.out_indices.iter().any(|&id| id as usize >= n)
        {
            return Err(Error::InvalidArgument(
                "invalid device shard vertex domain".into(),
            ));
        }
        let out_ptr = pointers(view.out_indptr, m, out_indices.len())?;
        let in_ptr = pointers(view.in_indptr, m, view.in_local_or_mirror_srcs.len())?;
        if out_indices.len() != view.out_weights.len()
            || view.in_local_or_mirror_srcs.len() != view.in_raw_weights.len()
            || view
                .in_local_or_mirror_srcs
                .iter()
                .any(|&id| id as usize >= m.saturating_add(view.mirror_gids.len()))
        {
            return Err(Error::InvalidArgument(
                "invalid device shard edge columns".into(),
            ));
        }
        let ctx = shared_wgpu_context()?;
        let _ = shared_shard_pipelines(&ctx);
        let d = &ctx.device;
        let out_hubs = hubs(&out_ptr)?;
        let in_hubs = hubs(&in_ptr)?;
        let quota = crate::resident::memory::neighbor_buffers(
            &ctx,
            tg_core::process_budget(),
            "distributed_shard_upload",
            &[
                out_ptr.len(),
                out_indices.len(),
                view.out_weights.len(),
                out_hubs.len(),
                in_ptr.len(),
                view.in_local_or_mirror_srcs.len(),
                view.in_raw_weights.len(),
                in_hubs.len(),
            ],
            0,
            0,
        )?;
        let matrix = Self {
            _quota: quota.finish()?,
            out_indptr_buf: storage_u32_buf(d, "sh_out_ip", &out_ptr),
            out_indices_buf: storage_u32_buf(d, "sh_out_idx", out_indices),
            out_weights_buf: storage_f32_buf(d, "sh_out_w", view.out_weights),
            out_hub_vids_buf: storage_u32_buf(d, "sh_out_hubs", &out_hubs),
            in_indptr_buf: storage_u32_buf(d, "sh_in_ip", &in_ptr),
            in_srcs_buf: storage_u32_buf(d, "sh_in_srcs", view.in_local_or_mirror_srcs),
            in_raw_w_buf: storage_f32_buf(d, "sh_in_raw_w", view.in_raw_weights),
            in_hub_vids_buf: storage_u32_buf(d, "sh_in_hubs", &in_hubs),
            num_local_nodes: m,
            in_mirrors: view.mirror_gids.len(),
            in_hub_count: in_hubs.len() as u32,
            out_hub_count: out_hubs.len() as u32,
            ctx,
        };
        #[cfg(test)]
        MATRIX_UPLOADS.with(|count| count.set(count.get() + 1));
        Ok(matrix)
    }
}

impl GpuCompactShard {
    pub(super) fn upload(
        view: &PartitionShardView<'_>,
        slots: &[u32],
        out_mirror_gids: &[u32],
    ) -> Result<Self> {
        let m = view.num_local_nodes;
        if slots.len() != view.out_indices.len()
            || !out_mirror_gids.is_sorted_by(|a, b| a < b)
            || out_mirror_gids.iter().any(|&id| !remote_id(view, id))
            || slots.iter().zip(view.out_indices).any(|(&slot, &id)| {
                let slot = slot as usize;
                if slot < m {
                    view.start_node.checked_add(slot) != Some(id as usize)
                } else {
                    out_mirror_gids.get(slot - m) != Some(&id)
                }
            })
        {
            return Err(Error::InvalidArgument(
                "invalid forward slot mapping".into(),
            ));
        }
        let matrix = Matrix::upload(view, slots)?;
        Ok(Self {
            matrix,
            out_mirrors: out_mirror_gids.len(),
        })
    }
}

impl GpuPartitionShard {
    pub(super) fn upload(view: &PartitionShardView<'_>) -> Result<Self> {
        let m = view.num_local_nodes;
        if view.local_out_weight_sums.len() != m
            || view.in_norm_weights.len() != view.in_raw_weights.len()
        {
            return Err(Error::InvalidArgument(
                "invalid device shard weight columns".into(),
            ));
        }
        let matrix = Matrix::upload(view, view.out_indices)?;
        let d = &matrix.ctx.device;
        Ok(Self {
            out_weight_sums_buf: storage_f32_buf(d, "sh_out_wsum", view.local_out_weight_sums),
            in_norm_w_buf: storage_f32_buf(d, "sh_in_norm_w", view.in_norm_weights),
            local_out_weight_sums: tg_core::workspace::staging::copy(view.local_out_weight_sums)?,
            matrix,
        })
    }
}

impl GpuSymShard {
    pub(super) fn upload(sym: &SymShardView<'_>) -> Result<Self> {
        let ctx = shared_wgpu_context()?;
        let _ = shared_shard_pipelines(&ctx);
        let d = &ctx.device;

        let m = sym.num_local_nodes;
        let valid = |p: &[usize], ix: &[u32]| {
            p.len() == m.saturating_add(1)
                && p.first() == Some(&0)
                && p.last() == Some(&ix.len())
                && p.is_sorted()
                && ix.len() <= u32::MAX as usize
                && ix.iter().all(|&id| (id as usize) < sym.num_slots)
        };
        if sym.num_slots < m
            || sym.num_slots > u32::MAX as usize
            || sym.start_node.saturating_add(m) > u32::MAX as usize
            || !valid(sym.sym_indptr, sym.sym_indices)
            || (sym.weighted
                && (sym.sym_weights.len() != sym.sym_indices.len()
                    || !valid(sym.mod_indptr, sym.mod_indices)
                    || sym.mod_weights.len() != sym.mod_indices.len()
                    || sym.mod_weights.iter().any(|w| !(*w as f32).is_finite())))
            || (!sym.weighted
                && !(sym.sym_weights.is_empty()
                    && sym.mod_indptr.is_empty()
                    && sym.mod_indices.is_empty()
                    && sym.mod_weights.is_empty()))
        {
            return Err(Error::InvalidArgument(
                "invalid symmetric shard columns".into(),
            ));
        }
        let e = sym.sym_weights.len();
        let quota = crate::resident::memory::symmetric(
            &ctx,
            &[
                sym.sym_indptr.len(),
                sym.sym_indices.len(),
                e,
                e,
                e,
                sym.mod_indptr.len(),
                sym.mod_indices.len(),
                sym.mod_weights.len(),
            ],
        )?;
        let sym_ip_u32: Vec<u32> =
            tg_core::workspace::staging::map(sym.sym_indptr.iter().map(|&p| p as u32))?;
        let mod_ip_u32: Vec<u32> =
            tg_core::workspace::staging::map(sym.mod_indptr.iter().map(|&p| p as u32))?;
        let mod_w_f32: Vec<f32> =
            tg_core::workspace::staging::map(sym.mod_weights.iter().map(|&w| w as f32))?;
        let scratch_bytes = ((sym.sym_weights.len().max(1)) * 4) as u64;

        let scratch_lbls_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_lpa_scratch_l"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scratch_ws_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_lpa_scratch_w"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        Ok(Self {
            sym_indptr_buf: storage_u32_buf(d, "sh_sym_ip", &sym_ip_u32),
            sym_indices_buf: storage_u32_buf(d, "sh_sym_idx", sym.sym_indices),
            sym_weights_buf: storage_f32_buf(d, "sh_sym_w", sym.sym_weights),
            scratch_lbls_buf,
            scratch_ws_buf,
            mod_indptr_buf: storage_u32_buf(d, "sh_mod_ip", &mod_ip_u32),
            mod_indices_buf: storage_u32_buf(d, "sh_mod_idx", sym.mod_indices),
            mod_weights_f32_buf: storage_f32_buf(d, "sh_mod_w", &mod_w_f32),
            start_node: sym.start_node,
            num_local_nodes: sym.num_local_nodes,
            num_slots: sym.num_slots,
            weighted: sym.weighted,
            _quota: quota,
            ctx,
        })
    }
}

impl GpuBipartiteShard {
    pub(super) fn upload(bsh: &BipartiteShardView<'_>) -> Result<Self> {
        let ctx = shared_wgpu_context()?;
        let _ = shared_shard_pipelines(&ctx);
        let d = &ctx.device;

        let num_nodes = bsh.tile.num_nodes;
        let num_entities = bsh.tile.num_entities;
        let edges = bsh.tile.indices.len();
        if num_nodes > u32::MAX as usize
            || num_entities > u32::MAX as usize
            || bsh.tile.node_weight_sums.len() != num_nodes
            || bsh.idf_weights.len() != num_entities
            || bsh.seed_slice.len() != num_nodes
            || bsh.tile.indices.iter().any(|&k| k as usize >= num_entities)
        {
            return Err(Error::InvalidArgument(
                "invalid bipartite shard dimensions".into(),
            ));
        }
        let quota = crate::resident::memory::neighbor_buffers(
            &ctx,
            tg_core::process_budget(),
            "implicit_ppr_shard",
            &[
                num_nodes + 1,
                edges,
                num_entities + 1,
                edges,
                num_entities,
                num_nodes,
            ],
            0,
            num_nodes,
        )?;
        let _staging =
            crate::resident::memory::upload_staging(num_nodes + 2 + 2 * num_entities + edges)?;
        let node_ip_u32 = pointers(&bsh.tile.indptr, num_nodes, edges)?;

        // Build transposed entity -> local_node CSR once for contention-free GPU scatter
        let mut counts = tg_core::workspace::staging::filled(num_entities, 0_u32)?;
        for local_u in 0..num_nodes {
            let s = bsh.tile.indptr[local_u] as usize;
            let e = bsh.tile.indptr[local_u + 1] as usize;
            for &eid in &bsh.tile.indices[s..e] {
                counts[eid as usize] += 1;
            }
        }
        let mut ent_indptr = tg_core::workspace::staging::filled(num_entities + 1, 0_u32)?;
        for eid in 0..num_entities {
            ent_indptr[eid + 1] = ent_indptr[eid] + counts[eid];
        }
        let mut cursor = counts;
        cursor.copy_from_slice(&ent_indptr[..num_entities]);
        let mut ent_nodes =
            tg_core::workspace::staging::filled(ent_indptr[num_entities] as usize, 0_u32)?;
        for local_u in 0..num_nodes {
            let s = bsh.tile.indptr[local_u] as usize;
            let e = bsh.tile.indptr[local_u + 1] as usize;
            for &eid in &bsh.tile.indices[s..e] {
                let pos = cursor[eid as usize] as usize;
                ent_nodes[pos] = local_u as u32;
                cursor[eid as usize] += 1;
            }
        }

        Ok(Self {
            num_nodes,
            num_entities,
            node_weight_sums: tg_core::workspace::staging::copy(&bsh.tile.node_weight_sums)?,
            node_indptr_buf: storage_u32_buf(d, "sh_bip_nip", &node_ip_u32),
            node_entities_buf: storage_u32_buf(d, "sh_bip_nents", &bsh.tile.indices),
            ent_indptr_buf: storage_u32_buf(d, "sh_bip_eip", &ent_indptr),
            ent_nodes_buf: storage_u32_buf(d, "sh_bip_enodes", &ent_nodes),
            idf_w_buf: storage_f32_buf(d, "sh_bip_idf", bsh.idf_weights),
            seed_buf: storage_f32_buf(d, "sh_bip_seed", bsh.seed_slice),
            _buffers: quota.finish()?,
            ctx,
        })
    }
}

pub(super) fn downcast_partition(h: &OpaqueDeviceShard) -> Result<&GpuPartitionShard> {
    h.downcast_ref::<GpuPartitionShard>().ok_or_else(|| {
        Error::Internal("OpaqueDeviceShard type mismatch (expected GpuPartitionShard)".into())
    })
}

pub(super) fn downcast_sym(h: &OpaqueDeviceShard) -> Result<&GpuSymShard> {
    h.downcast_ref::<GpuSymShard>().ok_or_else(|| {
        Error::Internal("OpaqueDeviceShard type mismatch (expected GpuSymShard)".into())
    })
}

pub(super) fn downcast_bip(h: &OpaqueDeviceShard) -> Result<&GpuBipartiteShard> {
    h.downcast_ref::<GpuBipartiteShard>().ok_or_else(|| {
        Error::Internal("OpaqueDeviceShard type mismatch (expected GpuBipartiteShard)".into())
    })
}
