//! Cached VRAM CSR/CSC topology handle (`GpuCsrHandle`) and static shader upload.

use super::dispatch::HUB_DEGREE_THRESHOLD;
use super::memory::{self, Upload};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use tg_core::{CsrGraph, Error, Result};
use tg_kernels_gpu::wgpu::{WgpuSharedContext, shared_wgpu_context};

const WGSL_PULL_SPMV_SHADER: &str = include_str!("shaders/pull_spmv.wgsl");
const WGSL_COOP_HUB_SPMV_SHADER: &str = include_str!("shaders/coop_hub_spmv.wgsl");
const WGSL_PULL_BFS_SHADER: &str = include_str!("shaders/pull_bfs.wgsl");
const WGSL_COOP_HUB_BFS_SHADER: &str = include_str!("shaders/coop_hub_bfs.wgsl");
const WGSL_PULL_SSSP_SHADER: &str = include_str!("shaders/pull_sssp.wgsl");
const WGSL_COOP_HUB_SSSP_SHADER: &str = include_str!("shaders/coop_hub_sssp.wgsl");
const WGSL_SV_HOOK_SHADER: &str = include_str!("shaders/sv_hook.wgsl");
pub(crate) const WGSL_SV_JUMP_SHADER: &str = include_str!("shaders/sv_jump.wgsl");

/// Cached VRAM representation of a [`CsrGraph`] stored inside `Graph`'s [`tg_model::BackendCache`].
pub struct GpuCsrHandle {
    pub(super) host_budget: Arc<tg_core::ResourceBudget>,
    pub(super) ctx: Arc<WgpuSharedContext>,
    /// Number of vertices $N$.
    pub num_nodes: usize,
    /// Number of stored directed edges $|E|$.
    pub num_edges: usize,
    pub(super) out_weight_sums: Vec<f32>,
    pub(super) csr_hub_count: u32,
    pub(super) csc_hub_count: u32,
    pub(super) csr_indptr_buf: wgpu::Buffer,
    pub(super) csr_indices_buf: wgpu::Buffer,
    pub(super) csr_weights_buf: wgpu::Buffer,
    pub(super) csr_hub_vids_buf: wgpu::Buffer,
    pub(super) csc_indptr_buf: wgpu::Buffer,
    pub(super) csc_srcs_buf: wgpu::Buffer,
    pub(super) csc_raw_w_buf: wgpu::Buffer,
    pub(super) csc_norm_w_buf: wgpu::Buffer,
    pub(super) csc_hub_vids_buf: wgpu::Buffer,
    pub(super) reduce_pipeline: wgpu::ComputePipeline,
    pub(super) spmv_pipeline: wgpu::ComputePipeline,
    pub(super) spmv_hub_pipeline: wgpu::ComputePipeline,
    pub(super) bfs_pipeline: wgpu::ComputePipeline,
    pub(super) bfs_hub_pipeline: wgpu::ComputePipeline,
    pub(super) sssp_pipeline: wgpu::ComputePipeline,
    pub(super) sssp_hub_pipeline: wgpu::ComputePipeline,
    pub(super) sv_hook_pipeline: wgpu::ComputePipeline,
    pub(super) sv_jump_pipeline: wgpu::ComputePipeline,
    // Drop after the last buffer and pipeline in the shared handle.
    pub(super) _quota: memory::Cached,
}

impl std::fmt::Debug for GpuCsrHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuCsrHandle")
            .field("adapter", &self.ctx.adapter_name)
            .field("num_nodes", &self.num_nodes)
            .field("num_edges", &self.num_edges)
            .field("csc_hub_count", &self.csc_hub_count)
            .field("csr_hub_count", &self.csr_hub_count)
            .finish()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct SpmvParams {
    pub(super) num_nodes: u32,
    pub(super) alpha_bits: u32,
    pub(super) beta_bits: u32,
    pub(super) use_teleport_vec: u32,
    pub(super) hub_count: u32,
    pub(super) split_hubs: u32,
    pub(super) reduction: u32,
    pub(super) scale_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct FrontierParams {
    pub(super) num_nodes: u32,
    pub(super) cur_depth: u32,
    pub(super) hub_count: u32,
    pub(super) split_hubs: u32,
}

impl GpuCsrHandle {
    /// Upload CSR, CSC, and degree-partitioned super-hub index lists to physical GPU VRAM once.
    pub fn upload(graph: &CsrGraph) -> Result<Arc<Self>> {
        if graph.num_edges() > (u32::MAX as usize) {
            return Err(Error::BackendUnsupported {
                backend: "gpu".into(),
                algorithm: "upload_csr".into(),
                reason: "single VRAM CSR buffer exceeds 4B edges; use import_graphar with mode=lazy for out-of-core GPU streaming".into(),
            });
        }
        let ctx = shared_wgpu_context()?;
        let device = &ctx.device;
        let n = graph.num_nodes;

        Upload::check_shape(&ctx, n, graph.num_edges())?;
        let csc = graph.incoming_csc()?;
        let out_hubs = graph
            .indptr
            .windows(2)
            .filter(|w| w[1] - w[0] >= i64::from(HUB_DEGREE_THRESHOLD))
            .count();
        let in_hubs = csc
            .in_degrees
            .iter()
            .filter(|&&d| d >= HUB_DEGREE_THRESHOLD)
            .count();
        let quota = Upload::begin(
            &ctx,
            graph.resource_budget(),
            n,
            graph.num_edges(),
            out_hubs,
            in_hubs,
        )?;
        let mut out_weight_sums = memory::staging(n)?;
        let mut csr_indptr_u32 = memory::staging(n + 1)?;
        let mut csc_indptr_u32 = memory::staging(n + 1)?;
        let mut csr_hub_vids = memory::staging(out_hubs)?;
        let mut csc_hub_vids = memory::staging(in_hubs)?;
        for u in 0..n {
            let start = graph.indptr[u] as usize;
            let end = graph.indptr[u + 1] as usize;
            out_weight_sums.push(graph.weights[start..end].iter().copied().sum::<f32>());
            csr_indptr_u32.push(start as u32);
            csc_indptr_u32.push(csc.indptr[u] as u32);
            if end - start >= HUB_DEGREE_THRESHOLD as usize {
                csr_hub_vids.push(u as u32);
            }
            if csc.in_degrees[u] >= HUB_DEGREE_THRESHOLD {
                csc_hub_vids.push(u as u32);
            }
        }
        csr_indptr_u32.push(graph.num_edges() as u32);
        csc_indptr_u32.push(graph.num_edges() as u32);

        let mut csc_raw_w = memory::staging(csc.edge_ids.len())?;
        let mut csc_norm_w = memory::staging(csc.edge_ids.len())?;
        for (&src_u32, &eid) in csc.srcs.iter().zip(csc.edge_ids.iter()) {
            let rw = graph.weights[eid];
            csc_raw_w.push(rw);
            let ow = out_weight_sums[src_u32 as usize];
            csc_norm_w.push(if ow > 0.0 { rw / ow } else { 0.0 });
        }

        let csr_indptr_buf = crate::upload_topology(device, "csr_indptr", &csr_indptr_u32);
        let csr_indices_buf = crate::upload_topology(device, "csr_indices", &graph.indices);
        let csr_weights_buf = crate::upload_topology(device, "csr_weights", &graph.weights);
        let csr_hub_vids_buf = crate::upload_topology(device, "csr_hub_vids", &csr_hub_vids);
        let csc_indptr_buf = crate::upload_topology(device, "csc_indptr", &csc_indptr_u32);
        let csc_srcs_buf = crate::upload_topology(device, "csc_srcs", &csc.srcs);
        let csc_raw_w_buf = crate::upload_topology(device, "csc_raw_w", &csc_raw_w);
        let csc_norm_w_buf = crate::upload_topology(device, "csc_norm_w", &csc_norm_w);
        let csc_hub_vids_buf = crate::upload_topology(device, "csc_hub_vids", &csc_hub_vids);

        drop((
            csr_indptr_u32,
            csc_indptr_u32,
            csr_hub_vids,
            csc_hub_vids,
            csc_raw_w,
            csc_norm_w,
            csc,
        ));
        let quota = quota.finish()?;
        let make_pipe = |label: &str, wgsl: &str| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let reduce_pipeline = make_pipe("spmv_reduce", include_str!("shaders/spmv_reduce.wgsl"));
        let spmv_pipeline = make_pipe("pull_spmv_pipe", WGSL_PULL_SPMV_SHADER);
        let spmv_hub_pipeline = make_pipe("coop_hub_spmv_pipe", WGSL_COOP_HUB_SPMV_SHADER);
        let bfs_pipeline = make_pipe("pull_bfs_pipe", WGSL_PULL_BFS_SHADER);
        let bfs_hub_pipeline = make_pipe("coop_hub_bfs_pipe", WGSL_COOP_HUB_BFS_SHADER);
        let sssp_pipeline = make_pipe("pull_sssp_pipe", WGSL_PULL_SSSP_SHADER);
        let sssp_hub_pipeline = make_pipe("coop_hub_sssp_pipe", WGSL_COOP_HUB_SSSP_SHADER);
        let sv_hook_pipeline = make_pipe("sv_hook_pipe", WGSL_SV_HOOK_SHADER);
        let sv_jump_pipeline = make_pipe("sv_jump_pipe", WGSL_SV_JUMP_SHADER);

        Ok(Arc::new(Self {
            ctx,
            num_nodes: n,
            host_budget: Arc::clone(graph.resource_budget()),
            num_edges: graph.num_edges(),
            out_weight_sums,
            _quota: quota,
            csr_hub_count: out_hubs as u32,
            csc_hub_count: in_hubs as u32,
            csr_indptr_buf,
            csr_indices_buf,
            csr_weights_buf,
            csr_hub_vids_buf,
            csc_indptr_buf,
            csc_srcs_buf,
            csc_raw_w_buf,
            csc_norm_w_buf,
            csc_hub_vids_buf,
            reduce_pipeline,
            spmv_pipeline,
            spmv_hub_pipeline,
            bfs_pipeline,
            bfs_hub_pipeline,
            sssp_pipeline,
            sssp_hub_pipeline,
            sv_hook_pipeline,
            sv_jump_pipeline,
        }))
    }
}
