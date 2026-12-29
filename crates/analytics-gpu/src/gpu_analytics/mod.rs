//! Persistent VRAM CSR/CSC cache (`GpuCsrHandle`) with hybrid degree-split cooperative workgroup
//! WGSL shaders for power-law super-hubs (`degree >= 64`) and 2D workgroup dispatch (`N > 4.19M`).
//!
//! - Vertices with degree `< 64` execute in the 1-thread-per-vertex fast path without stalling
//!   sibling lanes.
//! - High-degree hubs (`degree >= 64`) execute in dedicated 64-thread cooperative workgroups with
//!   strided coalesced edge loads and shared-memory tree reduction.

pub(crate) mod memory;
use memory::Upload;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use tg_backend::{HitsResult, PageRankResult, UNREACHABLE_HOP};
use tg_core::{CsrGraph, Error, Result};
use tg_kernels_gpu::gpu_wgpu::{WgpuSharedContext, shared_wgpu_context};
use wgpu::util::DeviceExt;

/// Degree threshold above which a vertex is routed to a 64-thread cooperative workgroup.
pub const HUB_DEGREE_THRESHOLD: u32 = 64;

/// Compute `(dispatch_x, dispatch_y)` respecting WebGPU's `65535` per-dimension workgroup limit.
#[inline]
pub(crate) fn dispatch_threads_2d(total_threads: usize, wg_size: u32) -> (u32, u32) {
    let total_wgs = (total_threads.div_ceil(wg_size as usize)) as u32;
    if total_wgs <= 65_535 {
        (total_wgs.max(1), 1)
    } else {
        (65_535, total_wgs.div_ceil(65_535))
    }
}

/// Compute `(dispatch_x, dispatch_y)` when launching 1 workgroup per item (e.g. per super-hub).
#[inline]
pub(crate) fn dispatch_workgroups_2d(total_wgs: u32) -> (u32, u32) {
    if total_wgs <= 65_535 {
        (total_wgs.max(1), 1)
    } else {
        (65_535, total_wgs.div_ceil(65_535))
    }
}

/// Cached VRAM representation of a [`CsrGraph`] stored inside `Graph`'s [`tg_model::BackendCache`].
pub struct GpuCsrHandle {
    host_budget: Arc<tg_core::ResourceBudget>,
    ctx: Arc<WgpuSharedContext>,
    /// Number of vertices $N$.
    pub num_nodes: usize,
    /// Number of stored directed edges $|E|$.
    pub num_edges: usize,
    out_weight_sums: Vec<f32>,
    csr_hub_count: u32,
    csc_hub_count: u32,
    csr_indptr_buf: wgpu::Buffer,
    csr_indices_buf: wgpu::Buffer,
    csr_weights_buf: wgpu::Buffer,
    csr_hub_vids_buf: wgpu::Buffer,
    csc_indptr_buf: wgpu::Buffer,
    csc_srcs_buf: wgpu::Buffer,
    csc_raw_w_buf: wgpu::Buffer,
    csc_norm_w_buf: wgpu::Buffer,
    csc_hub_vids_buf: wgpu::Buffer,
    spmv_pipeline: wgpu::ComputePipeline,
    spmv_hub_pipeline: wgpu::ComputePipeline,
    bfs_pipeline: wgpu::ComputePipeline,
    bfs_hub_pipeline: wgpu::ComputePipeline,
    sssp_pipeline: wgpu::ComputePipeline,
    sssp_hub_pipeline: wgpu::ComputePipeline,
    sv_hook_pipeline: wgpu::ComputePipeline,
    sv_jump_pipeline: wgpu::ComputePipeline,
    // Drop after the last buffer and pipeline in the shared handle.
    _quota: memory::Cached,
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
struct SpmvParams {
    num_nodes: u32,
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport_vec: u32,
    hub_count: u32,
    split_hubs: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrontierParams {
    num_nodes: u32,
    cur_depth: u32,
    hub_count: u32,
    split_hubs: u32,
}

const WGSL_PULL_SPMV_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport_vec: u32,
    hub_count: u32,
    split_hubs: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> indptr: array<u32>;
@group(0) @binding(2) var<storage, read> srcs: array<u32>;
@group(0) @binding(3) var<storage, read> edge_w: array<f32>;
@group(0) @binding(4) var<storage, read> cur_vec: array<f32>;
@group(0) @binding(5) var<storage, read> teleport_vec: array<f32>;
@group(0) @binding(6) var<storage, read_write> next_vec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * (65535u * 64u) + gid.x;
    if (v >= params.num_nodes) {
        return;
    }
    let s = indptr[v];
    let e = indptr[v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }
    let alpha = bitcast<f32>(params.alpha_bits);
    let beta = bitcast<f32>(params.beta_bits);
    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + cur_vec[srcs[pos]] * edge_w[pos];
    }
    if (params.use_teleport_vec != 0u) {
        next_vec[v] = beta * teleport_vec[v] + alpha * acc;
    } else {
        next_vec[v] = beta + alpha * acc;
    }
}
"#;

const WGSL_COOP_HUB_SPMV_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport_vec: u32,
    hub_count: u32,
    split_hubs: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> indptr: array<u32>;
@group(0) @binding(2) var<storage, read> srcs: array<u32>;
@group(0) @binding(3) var<storage, read> edge_w: array<f32>;
@group(0) @binding(4) var<storage, read> cur_vec: array<f32>;
@group(0) @binding(5) var<storage, read> teleport_vec: array<f32>;
@group(0) @binding(6) var<storage, read_write> next_vec: array<f32>;
@group(0) @binding(7) var<storage, read> hub_vids: array<u32>;

var<workgroup> wg_partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hub_idx = wgid.y * 65535u + wgid.x;
    let valid = hub_idx < params.hub_count;
    var v: u32 = 0u;
    var s: u32 = 0u;
    var e: u32 = 0u;
    if (valid) {
        v = hub_vids[hub_idx];
        s = indptr[v];
        e = indptr[v + 1u];
    }
    var local_acc: f32 = 0.0;
    for (var pos: u32 = s + lid.x; pos < e; pos = pos + 64u) {
        local_acc = local_acc + cur_vec[srcs[pos]] * edge_w[pos];
    }
    wg_partial[lid.x] = local_acc;
    workgroupBarrier();
    if (lid.x < 32u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 32u]; }
    workgroupBarrier();
    if (lid.x < 16u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 16u]; }
    workgroupBarrier();
    if (lid.x < 8u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 8u]; }
    workgroupBarrier();
    if (lid.x < 4u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 4u]; }
    workgroupBarrier();
    if (lid.x < 2u) { wg_partial[lid.x] = wg_partial[lid.x] + wg_partial[lid.x + 2u]; }
    workgroupBarrier();
    if (lid.x == 0u && valid) {
        let acc = wg_partial[0] + wg_partial[1];
        let alpha = bitcast<f32>(params.alpha_bits);
        let beta = bitcast<f32>(params.beta_bits);
        if (params.use_teleport_vec != 0u) {
            next_vec[v] = beta * teleport_vec[v] + alpha * acc;
        } else {
            next_vec[v] = beta + alpha * acc;
        }
    }
}
"#;

const WGSL_PULL_BFS_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    cur_depth: u32,
    hub_count: u32,
    split_hubs: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> csc_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> csc_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> dist_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> dist_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * (65535u * 64u) + gid.x;
    if (v >= params.num_nodes) {
        return;
    }
    let s = csc_indptr[v];
    let e = csc_indptr[v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }
    let cur = dist_in[v];
    if (cur != 0xFFFFFFFFu) {
        dist_out[v] = cur;
        return;
    }
    let target_pred_depth = params.cur_depth;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        if (dist_in[csc_srcs[pos]] == target_pred_depth) {
            dist_out[v] = target_pred_depth + 1u;
            atomicStore(&changed_flag[0], 1u);
            return;
        }
    }
    dist_out[v] = 0xFFFFFFFFu;
}
"#;

const WGSL_COOP_HUB_BFS_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    cur_depth: u32,
    hub_count: u32,
    split_hubs: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> csc_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> csc_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> dist_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> dist_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> changed_flag: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> hub_vids: array<u32>;

var<workgroup> wg_found: array<u32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hub_idx = wgid.y * 65535u + wgid.x;
    let valid = hub_idx < params.hub_count;
    var v: u32 = 0u;
    var cur: u32 = 0u;
    var s: u32 = 0u;
    var e: u32 = 0u;
    if (valid) {
        v = hub_vids[hub_idx];
        cur = dist_in[v];
        if (cur == 0xFFFFFFFFu) {
            s = csc_indptr[v];
            e = csc_indptr[v + 1u];
        }
    }
    var found: u32 = 0u;
    let target_pred_depth = params.cur_depth;
    for (var pos: u32 = s + lid.x; pos < e; pos = pos + 64u) {
        if (dist_in[csc_srcs[pos]] == target_pred_depth) {
            found = 1u;
            break;
        }
    }
    wg_found[lid.x] = found;
    workgroupBarrier();
    if (lid.x < 32u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 32u]; }
    workgroupBarrier();
    if (lid.x < 16u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 16u]; }
    workgroupBarrier();
    if (lid.x < 8u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 8u]; }
    workgroupBarrier();
    if (lid.x < 4u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 4u]; }
    workgroupBarrier();
    if (lid.x < 2u) { wg_found[lid.x] = wg_found[lid.x] | wg_found[lid.x + 2u]; }
    workgroupBarrier();
    if (lid.x == 0u && valid) {
        if (cur != 0xFFFFFFFFu) {
            dist_out[v] = cur;
        } else if ((wg_found[0] | wg_found[1]) != 0u) {
            dist_out[v] = target_pred_depth + 1u;
            atomicStore(&changed_flag[0], 1u);
        } else {
            dist_out[v] = 0xFFFFFFFFu;
        }
    }
}
"#;

const WGSL_PULL_SSSP_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    cur_depth: u32,
    hub_count: u32,
    split_hubs: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> csc_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> csc_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> csc_w: array<f32>;
@group(0) @binding(4) var<storage, read> dist_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> dist_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * (65535u * 64u) + gid.x;
    if (v >= params.num_nodes) {
        return;
    }
    let s = csc_indptr[v];
    let e = csc_indptr[v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }
    var best = dist_in[v];
    var improved = false;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let du = dist_in[csc_srcs[pos]];
        let cand = du + csc_w[pos];
        if (cand < best) {
            best = cand;
            improved = true;
        }
    }
    dist_out[v] = best;
    if (improved) {
        atomicStore(&changed_flag[0], 1u);
    }
}
"#;

const WGSL_COOP_HUB_SSSP_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    cur_depth: u32,
    hub_count: u32,
    split_hubs: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> csc_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> csc_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> csc_w: array<f32>;
@group(0) @binding(4) var<storage, read> dist_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> dist_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> changed_flag: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> hub_vids: array<u32>;

var<workgroup> wg_best: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hub_idx = wgid.y * 65535u + wgid.x;
    let valid = hub_idx < params.hub_count;
    var v: u32 = 0u;
    var prev_best: f32 = 3.402823e38;
    var s: u32 = 0u;
    var e: u32 = 0u;
    if (valid) {
        v = hub_vids[hub_idx];
        prev_best = dist_in[v];
        s = csc_indptr[v];
        e = csc_indptr[v + 1u];
    }
    var local_best: f32 = prev_best;
    for (var pos: u32 = s + lid.x; pos < e; pos = pos + 64u) {
        let cand = dist_in[csc_srcs[pos]] + csc_w[pos];
        if (cand < local_best) {
            local_best = cand;
        }
    }
    wg_best[lid.x] = local_best;
    workgroupBarrier();
    if (lid.x < 32u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 32u]); }
    workgroupBarrier();
    if (lid.x < 16u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 16u]); }
    workgroupBarrier();
    if (lid.x < 8u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 8u]); }
    workgroupBarrier();
    if (lid.x < 4u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 4u]); }
    workgroupBarrier();
    if (lid.x < 2u) { wg_best[lid.x] = min(wg_best[lid.x], wg_best[lid.x + 2u]); }
    workgroupBarrier();
    if (lid.x == 0u && valid) {
        let best = min(wg_best[0], wg_best[1]);
        if (best < prev_best) {
            dist_out[v] = best;
            atomicStore(&changed_flag[0], 1u);
        } else {
            dist_out[v] = prev_best;
        }
    }
}
"#;

const WGSL_SV_HOOK_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> csr_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> csr_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> parents: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_nodes) {
        return;
    }
    let s = csr_indptr[u];
    let e = csr_indptr[u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let v = csr_indices[pos];
        let pu = atomicLoad(&parents[u]);
        let pv = atomicLoad(&parents[v]);
        if (pu != pv) {
            let hi = max(pu, pv);
            let lo = min(pu, pv);
            let old = atomicMin(&parents[hi], lo);
            if (old > lo) {
                atomicStore(&changed_flag[0], 1u);
            }
        }
    }
}
"#;

pub(crate) const WGSL_SV_JUMP_SHADER: &str = r#"
struct Params {
    num_nodes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> parents: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_nodes) {
        return;
    }
    let p = atomicLoad(&parents[u]);
    let gp = atomicLoad(&parents[p]);
    if (gp < p) {
        atomicMin(&parents[u], gp);
    }
}
"#;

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

    fn run_spmv_step(
        &self,
        use_csc: bool,
        use_norm_w: bool,
        cur_vec: &[f32],
        alpha: f32,
        beta: f32,
        teleport_opt: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(Vec::new());
        }
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let hub_count = if use_csc {
            self.csc_hub_count
        } else {
            self.csr_hub_count
        };

        let params = SpmvParams {
            num_nodes: n as u32,
            alpha_bits: alpha.to_bits(),
            beta_bits: beta.to_bits(),
            use_teleport_vec: u32::from(teleport_opt.is_some()),
            hub_count,
            split_hubs: u32::from(hub_count > 0),
            _pad0: 0,
            _pad1: 0,
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spmv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cur_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cur_vec"),
            contents: bytemuck::cast_slice(cur_vec),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_tp = [0.0_f32];
        let tp_slice = teleport_opt.unwrap_or(&dummy_tp);
        let tp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tp_vec"),
            contents: bytemuck::cast_slice(tp_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let byte_len = (n * std::mem::size_of::<f32>()) as u64;
        let next_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("next_vec"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_vec"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (ip_buf, idx_buf, w_buf, hub_buf) = if use_csc {
            (
                &self.csc_indptr_buf,
                &self.csc_srcs_buf,
                if use_norm_w {
                    &self.csc_norm_w_buf
                } else {
                    &self.csc_raw_w_buf
                },
                &self.csc_hub_vids_buf,
            )
        } else {
            (
                &self.csr_indptr_buf,
                &self.csr_indices_buf,
                &self.csr_weights_buf,
                &self.csr_hub_vids_buf,
            )
        };

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spmv_bg"),
            layout: &self.spmv_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ip_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: idx_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cur_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: next_buf.as_entire_binding(),
                },
            ],
        });

        let hub_bg_opt = if hub_count > 0 {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spmv_hub_bg"),
                layout: &self.spmv_hub_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: ip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: idx_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: next_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: hub_buf.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spmv_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spmv_pass"),
                timestamp_writes: None,
            });
            let (wx, wy) = dispatch_threads_2d(n, 64);
            cpass.set_pipeline(&self.spmv_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(wx, wy, 1);

            if let Some(ref hub_bg) = hub_bg_opt {
                let (hx, hy) = dispatch_workgroups_2d(hub_count);
                cpass.set_pipeline(&self.spmv_hub_pipeline);
                cpass.set_bind_group(0, hub_bg, &[]);
                cpass.dispatch_workgroups(hx, hy, 1);
            }
        }
        enc.copy_buffer_to_buffer(&next_buf, 0, &stage_buf, 0, byte_len);
        queue.submit(Some(enc.finish()));

        read_back_f32(device, &stage_buf)
    }

    /// Execute lock-free Pull PageRank or Personalized PageRank on cached VRAM CSR (`*_gpu_wgpu`).
    pub fn pagerank_or_ppr_gpu_wgpu(
        &self,
        seeds_opt: Option<&[u32]>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = self.host_budget.reserve_output::<f32>(n)?;

        let _workspace = self.spmv_quota(
            if seeds_opt.is_some() {
                "ppr"
            } else {
                "pagerank"
            },
            seeds_opt.is_some(),
            false,
        )?;
        let tp_vec: Option<Vec<f32>> = match seeds_opt {
            None => None,
            Some(seeds) => {
                if seeds.is_empty() {
                    return Err(Error::InvalidArgument("PPR seeds cannot be empty".into()));
                }
                let mut tv = vec![0.0_f32; n];
                for &sid in seeds {
                    if (sid as usize) >= n {
                        return Err(Error::InvalidArgument(format!(
                            "PPR seed {} >= num_nodes {}",
                            sid, n
                        )));
                    }
                    tv[sid as usize] += 1.0;
                }
                let s: f32 = tv.iter().sum();
                for x in &mut tv {
                    *x /= s;
                }
                Some(tv)
            }
        };

        let inv_n = 1.0 / (n as f32);
        let mut cur = match &tp_vec {
            Some(tv) => tv.clone(),
            None => vec![inv_n; n],
        };
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        for iter in 0..max_iters.max(1) {
            let dangling_sum: f32 = cur
                .iter()
                .zip(self.out_weight_sums.iter())
                .map(|(&p, &ow)| if ow <= 0.0 { p } else { 0.0 })
                .sum();
            let restart_mass = (1.0 - alpha) + alpha * dangling_sum;
            let next = match &tp_vec {
                Some(tv) => self.run_spmv_step(true, true, &cur, alpha, restart_mass, Some(tv))?,
                None => self.run_spmv_step(true, true, &cur, alpha, restart_mass * inv_n, None)?,
            };
            residual = next
                .iter()
                .zip(cur.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            cur = next;
            iterations = iter + 1;
            if residual <= tol_l1 {
                break;
            }
        }

        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations,
            residual_l1: residual,
        })
    }

    /// Execute Eigenvector Centrality on cached VRAM CSR (`*_gpu_wgpu`).
    pub fn eigenvector_gpu_wgpu(&self, max_iters: u32, tol: f32) -> Result<PageRankResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = self.host_budget.reserve_output::<f32>(n)?;
        let _workspace = self.spmv_quota("eigenvector", false, false)?;
        let init = 1.0 / (n as f32).sqrt();
        let mut cur = vec![init; n];
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        for iter in 0..max_iters.max(1) {
            let mut next = self.run_spmv_step(true, false, &cur, 1.0, 0.0, None)?;
            let norm_sq: f64 = next.iter().map(|&x| (x as f64) * (x as f64)).sum();
            if norm_sq <= 1e-24 {
                next.fill(0.0);
                return Ok(PageRankResult {
                    scores: output.into_buffer(next)?,
                    iterations: iter + 1,
                    residual_l1: 0.0,
                });
            }
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            for x in &mut next {
                *x *= inv;
            }
            residual = next
                .iter()
                .zip(cur.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            cur = next;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }

        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations,
            residual_l1: residual,
        })
    }

    /// Execute Katz Centrality on cached VRAM CSR (`*_gpu_wgpu`).
    pub fn katz_gpu_wgpu(
        &self,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
            return Err(Error::InvalidArgument(
                "Katz alpha must be > 0 and finite, beta must be finite".into(),
            ));
        }
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = self.host_budget.reserve_output::<f32>(n)?;
        let _workspace = self.spmv_quota("katz", false, false)?;
        let mut cur = vec![0.0_f32; n];
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        for iter in 0..max_iters.max(1) {
            let next = self.run_spmv_step(true, false, &cur, alpha, beta, None)?;
            residual = next
                .iter()
                .zip(cur.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            cur = next;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }

        let norm_sq: f64 = cur.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if norm_sq > 1e-24 && norm_sq.is_finite() {
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            for x in &mut cur {
                *x *= inv;
            }
        }

        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations,
            residual_l1: residual,
        })
    }

    /// Execute HITS Hub & Authority power iteration on cached VRAM CSR & CSC (`*_gpu_wgpu`).
    pub fn hits_gpu_wgpu(&self, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(HitsResult {
                hubs: Default::default(),
                authorities: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let mut quota = self.host_budget.reserve_output::<[f32; 2]>(n)?;
        let _workspace = self.spmv_quota("hits", false, true)?;
        let init = 1.0 / (n as f32).sqrt();
        let mut hubs = vec![init; n];
        let mut auth = vec![init; n];
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        for iter in 0..max_iters.max(1) {
            let mut next_auth = self.run_spmv_step(true, false, &hubs, 1.0, 0.0, None)?;
            normalize_host_l2(&mut next_auth);
            let mut next_hubs = self.run_spmv_step(false, false, &next_auth, 1.0, 0.0, None)?;
            normalize_host_l2(&mut next_hubs);

            let dh: f32 = next_hubs
                .iter()
                .zip(hubs.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            let da: f32 = next_auth
                .iter()
                .zip(auth.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            residual = dh + da;
            hubs = next_hubs;
            auth = next_auth;
            iterations = iter + 1;
            if residual <= tol {
                break;
            }
        }

        Ok(HitsResult {
            hubs: quota.take_buffer(hubs)?,
            authorities: quota.take_buffer(auth)?,
            iterations,
            residual_l1: residual,
        })
    }

    /// Execute lock-free Pull BFS frontier expansion on cached VRAM CSC (`*_gpu_wgpu`).
    pub fn bfs_gpu_wgpu(&self, source: u32) -> Result<Vec<u32>> {
        let n = self.num_nodes;
        if (source as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "BFS source {} >= num_nodes {}",
                source, n
            )));
        }
        let _workspace = (n > 1 && self.num_edges > 0)
            .then(|| self.frontier_quota("bfs", 2, false))
            .transpose()?;
        let mut init_dist = vec![UNREACHABLE_HOP; n];
        init_dist[source as usize] = 0;
        if n <= 1 || self.num_edges == 0 {
            return Ok(init_dist);
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let dist_bytes = (n * std::mem::size_of::<u32>()) as u64;
        let hub_count = self.csc_hub_count;

        let mut buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bfs_dist_a"),
            contents: bytemuck::cast_slice(&init_dist),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bfs_dist_b"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bfs_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        for depth in 0..(n as u32) {
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bfs_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let params = FrontierParams {
                num_nodes: n as u32,
                cur_depth: depth,
                hub_count,
                split_hubs: u32::from(hub_count > 0),
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bfs_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bfs_bg"),
                layout: &self.bfs_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.csc_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.csc_srcs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });

            let hub_bg_opt = if hub_count > 0 {
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bfs_hub_bg"),
                    layout: &self.bfs_hub_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.csc_indptr_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.csc_srcs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: buf_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buf_b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: flag_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: self.csc_hub_vids_buf.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                None
            };

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bfs_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bfs_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(n, 64);
                cpass.set_pipeline(&self.bfs_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);

                if let Some(ref hub_bg) = hub_bg_opt {
                    let (hx, hy) = dispatch_workgroups_2d(hub_count);
                    cpass.set_pipeline(&self.bfs_hub_pipeline);
                    cpass.set_bind_group(0, hub_bg, &[]);
                    cpass.dispatch_workgroups(hx, hy, 1);
                }
            }
            enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
            queue.submit(Some(enc.finish()));

            std::mem::swap(&mut buf_a, &mut buf_b);
            let changed = read_back_u32(device, &flag_stage)?;
            if changed.first().copied().unwrap_or(0) == 0 {
                break;
            }
        }

        let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bfs_out_stage"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bfs_copy_out"),
        });
        enc.copy_buffer_to_buffer(&buf_a, 0, &out_stage, 0, dist_bytes);
        queue.submit(Some(enc.finish()));
        read_back_u32(device, &out_stage)
    }

    /// Execute parallel Pull SSSP relaxation on cached VRAM CSC (`*_gpu_wgpu`).
    pub fn sssp_gpu_wgpu(&self, graph: &CsrGraph, source: u32) -> Result<Vec<f32>> {
        let n = self.num_nodes;
        if (source as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "SSSP source {} >= num_nodes {}",
                source, n
            )));
        }
        for &w in &graph.weights {
            if w < 0.0 || !w.is_finite() {
                return Err(Error::InvalidArgument(
                    "SSSP requires finite non-negative edge weights".into(),
                ));
            }
        }
        let _workspace = (n > 1 && self.num_edges > 0)
            .then(|| self.frontier_quota("sssp", 2, true))
            .transpose()?;
        let mut init_dist = vec![f32::INFINITY; n];
        init_dist[source as usize] = 0.0;
        if n <= 1 || self.num_edges == 0 {
            return Ok(init_dist);
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let dist_bytes = (n * std::mem::size_of::<f32>()) as u64;
        let hub_count = self.csc_hub_count;

        let mut buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sssp_dist_a"),
            contents: bytemuck::cast_slice(&init_dist),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sssp_dist_b"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sssp_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = FrontierParams {
            num_nodes: n as u32,
            cur_depth: 0,
            hub_count,
            split_hubs: u32::from(hub_count > 0),
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sssp_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        for _step in 0..n {
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sssp_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sssp_bg"),
                layout: &self.sssp_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.csc_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.csc_srcs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.csc_raw_w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });

            let hub_bg_opt = if hub_count > 0 {
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sssp_hub_bg"),
                    layout: &self.sssp_hub_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.csc_indptr_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.csc_srcs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.csc_raw_w_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buf_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: buf_b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: flag_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.csc_hub_vids_buf.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                None
            };

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sssp_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sssp_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(n, 64);
                cpass.set_pipeline(&self.sssp_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);

                if let Some(ref hub_bg) = hub_bg_opt {
                    let (hx, hy) = dispatch_workgroups_2d(hub_count);
                    cpass.set_pipeline(&self.sssp_hub_pipeline);
                    cpass.set_bind_group(0, hub_bg, &[]);
                    cpass.dispatch_workgroups(hx, hy, 1);
                }
            }
            enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
            queue.submit(Some(enc.finish()));

            std::mem::swap(&mut buf_a, &mut buf_b);
            let changed = read_back_u32(device, &flag_stage)?;
            if changed.first().copied().unwrap_or(0) == 0 {
                break;
            }
        }

        let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sssp_out_stage"),
            size: dist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sssp_copy_out"),
        });
        enc.copy_buffer_to_buffer(&buf_a, 0, &out_stage, 0, dist_bytes);
        queue.submit(Some(enc.finish()));
        read_back_f32(device, &out_stage)
    }

    /// Execute Shiloach-Vishkin Hook & Pointer-Jumping Weakly Connected Components on GPU (`*_gpu_wgpu`).
    pub fn wcc_gpu_wgpu(&self) -> Result<Vec<u32>> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(Vec::new());
        }
        let _workspace = (self.num_edges > 0)
            .then(|| self.frontier_quota("wcc", 1, true))
            .transpose()?;
        let init_parents: Vec<u32> = (0..n as u32).collect();
        if self.num_edges == 0 {
            return Ok(init_parents);
        }

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let byte_len = (n * std::mem::size_of::<u32>()) as u64;

        let parents_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sv_parents"),
            contents: bytemuck::cast_slice(&init_parents),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        drop(init_parents);
        let params = FrontierParams {
            num_nodes: n as u32,
            cur_depth: 0,
            hub_count: 0,
            split_hubs: 0,
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sv_flag_stage"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let jump_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sv_jump_bg"),
            layout: &self.sv_jump_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: parents_buf.as_entire_binding(),
                },
            ],
        });

        let (wx, wy) = dispatch_threads_2d(n, 64);
        let jump_rounds = ((n as f32).log2().ceil() as usize).max(2);

        // Every successful hook strictly lowers a parent. An iteration cap can silently split a component.
        loop {
            let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sv_flag"),
                contents: bytemuck::bytes_of(&0_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let hook_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sv_hook_bg"),
                layout: &self.sv_hook_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.csr_indptr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.csr_indices_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: parents_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sv_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sv_hook_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.sv_hook_pipeline);
                cpass.set_bind_group(0, &hook_bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
                cpass.set_pipeline(&self.sv_jump_pipeline);
                cpass.set_bind_group(0, &jump_bg, &[]);
                for _ in 0..jump_rounds {
                    cpass.dispatch_workgroups(wx, wy, 1);
                }
            }
            enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
            queue.submit(Some(enc.finish()));

            let changed = read_back_u32(device, &flag_stage)?;
            if !tg_backend::wcc::changed(&changed)? {
                break;
            }
        }

        let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sv_out_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sv_copy_out"),
        });
        enc.copy_buffer_to_buffer(&parents_buf, 0, &out_stage, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let mut parents = read_back_u32(device, &out_stage)?;
        tg_backend::wcc::compact(&mut parents, &Default::default())?;
        Ok(parents)
    }
}

pub(crate) fn normalize_host_l2(v: &mut [f32]) {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 1e-24 && norm_sq.is_finite() {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    } else {
        v.fill(0.0);
    }
}

pub(crate) fn read_back_f32(device: &wgpu::Device, stage_buf: &wgpu::Buffer) -> Result<Vec<f32>> {
    let slice = stage_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU f32 buffer map failed: {}", e)))?;
    let out = {
        let mapped = slice.get_mapped_range();
        bytemuck::cast_slice::<u8, f32>(&mapped).to_vec()
    };
    stage_buf.unmap();
    Ok(out)
}

pub(crate) fn read_back_u32(device: &wgpu::Device, stage_buf: &wgpu::Buffer) -> Result<Vec<u32>> {
    let slice = stage_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU u32 buffer map failed: {}", e)))?;
    let out = {
        let mapped = slice.get_mapped_range();
        bytemuck::cast_slice::<u8, u32>(&mapped).to_vec()
    };
    stage_buf.unmap();
    Ok(out)
}
