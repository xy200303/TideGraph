//! Persistent VRAM shard handles and WGSL compute pipelines implementing [`ShardComputePlugin`]
//! across all 14 distributed graph analytics operators inside `tg-distributed` workers.
//!
//! All WGSL compute pipelines compile once per process via [`shared_shard_pipelines`]; each worker
//! job uploads its `1/P` partition/symmetric/DAG/bipartite shard buffers into VRAM once and runs
//! subsequent BSP supersteps directly on the physical GPU.

use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use tg_backend::{
    BipartiteShardView, DagShardView, OpaqueDeviceShard, PartitionShardView, PropagateDirection,
    PropagateSpec, ShardComputePlugin, ShardPullMode, ShardPullOutput, SymShardView,
};
use tg_core::{Error, Result};
use tg_kernels_gpu::{
    gpu_wgpu::{WgpuSharedContext, shared_wgpu_context},
    shared_cuda_context,
};
use wgpu::util::DeviceExt;

use crate::gpu_analytics::{
    HUB_DEGREE_THRESHOLD, dispatch_threads_2d, dispatch_workgroups_2d, read_back_f32, read_back_u32,
};
use crate::gpu_propagate::{pack_adj_and_hubs, propagate_shard_step_gpu_wgpu};

const MIRROR_SLOT_BIT: u32 = 0x8000_0000;
const POS_INF_BITS: u32 = 0x7F80_0000;

struct WgpuShardPipelines {
    pull_spmv: wgpu::ComputePipeline,
    pull_spmv_hub: wgpu::ComputePipeline,
    fwd_spmv: wgpu::ComputePipeline,
    fwd_spmv_hub: wgpu::ComputePipeline,
    degree: wgpu::ComputePipeline,
    wcc_edge: wgpu::ComputePipeline,
    bfs_coop: wgpu::ComputePipeline,
    sssp_coop: wgpu::ComputePipeline,
    kcore: wgpu::ComputePipeline,
    lpa: wgpu::ComputePipeline,
    modularity: wgpu::ComputePipeline,
    triangles: wgpu::ComputePipeline,
    bip_scatter: wgpu::ComputePipeline,
    bip_gather: wgpu::ComputePipeline,
}

static SHARD_PIPELINES: OnceLock<WgpuShardPipelines> = OnceLock::new();

fn compile_pipeline(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn shared_shard_pipelines(ctx: &WgpuSharedContext) -> &'static WgpuShardPipelines {
    SHARD_PIPELINES.get_or_init(|| {
        let d = &ctx.device;
        WgpuShardPipelines {
            pull_spmv: compile_pipeline(d, "shard_pull_spmv", WGSL_SHARD_PULL_SPMV),
            pull_spmv_hub: compile_pipeline(d, "shard_pull_spmv_hub", WGSL_SHARD_PULL_SPMV_HUB),
            fwd_spmv: compile_pipeline(d, "shard_fwd_spmv", WGSL_SHARD_FWD_SPMV),
            fwd_spmv_hub: compile_pipeline(d, "shard_fwd_spmv_hub", WGSL_SHARD_FWD_SPMV_HUB),
            degree: compile_pipeline(d, "shard_degree", WGSL_SHARD_DEGREE),
            wcc_edge: compile_pipeline(d, "shard_wcc_edge", WGSL_SHARD_WCC_EDGE),
            bfs_coop: compile_pipeline(d, "shard_bfs_coop", WGSL_SHARD_BFS_COOP),
            sssp_coop: compile_pipeline(d, "shard_sssp_coop", WGSL_SHARD_SSSP_COOP),
            kcore: compile_pipeline(d, "shard_kcore", WGSL_SHARD_KCORE),
            lpa: compile_pipeline(d, "shard_lpa", WGSL_SHARD_LPA),
            modularity: compile_pipeline(d, "shard_modularity", WGSL_SHARD_MODULARITY),
            triangles: compile_pipeline(d, "shard_triangles", WGSL_SHARD_TRIANGLES),
            bip_scatter: compile_pipeline(d, "shard_bip_scatter", WGSL_SHARD_BIP_SCATTER),
            bip_gather: compile_pipeline(d, "shard_bip_gather", WGSL_SHARD_BIP_GATHER),
        }
    })
}

fn storage_u32_buf(device: &wgpu::Device, label: &str, data: &[u32]) -> wgpu::Buffer {
    let slice: &[u32] = if data.is_empty() { &[0_u32] } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn storage_f32_buf(device: &wgpu::Device, label: &str, data: &[f32]) -> wgpu::Buffer {
    let slice: &[f32] = if data.is_empty() { &[0.0_f32] } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn rw_out_buf(device: &wgpu::Device, label: &str, byte_len: u64) -> (wgpu::Buffer, wgpu::Buffer) {
    let sz = byte_len.max(4);
    let gpu = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: sz,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shard_stage_read"),
        size: sz,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (gpu, stage)
}

// ============================================================================
// WGSL SHADERS FOR DISTRIBUTED WORKER SHARDS
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PullSpmvParams {
    num_local_nodes: u32,
    mode_tag: u32, // 0 = PageRank, 1 = Eigenvector, 2 = Katz
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport: u32,
    hub_count: u32,
    split_hubs: u32,
    _pad: u32,
}

const WGSL_SHARD_PULL_SPMV: &str = r#"
struct Params {
    num_local_nodes: u32,
    mode_tag: u32,
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport: u32,
    hub_count: u32,
    split_hubs: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> in_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> in_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> in_w: array<f32>;
@group(0) @binding(4) var<storage, read> src_vals: array<f32>;
@group(0) @binding(5) var<storage, read> teleport: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_vals: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * (65535u * 64u) + gid.x;
    if (v >= params.num_local_nodes) {
        return;
    }
    let s = in_indptr[v];
    let e = in_indptr[v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }

    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + src_vals[in_srcs[pos]] * in_w[pos];
    }

    let alpha = bitcast<f32>(params.alpha_bits);
    let beta = bitcast<f32>(params.beta_bits);
    if (params.mode_tag == 1u) {
        out_vals[v] = acc;
    } else if (params.mode_tag == 0u && params.use_teleport != 0u) {
        out_vals[v] = beta * teleport[v] + alpha * acc;
    } else {
        out_vals[v] = beta + alpha * acc;
    }
}
"#;

const WGSL_SHARD_PULL_SPMV_HUB: &str = r#"
struct Params {
    num_local_nodes: u32,
    mode_tag: u32,
    alpha_bits: u32,
    beta_bits: u32,
    use_teleport: u32,
    hub_count: u32,
    split_hubs: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> in_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> in_srcs: array<u32>;
@group(0) @binding(3) var<storage, read> in_w: array<f32>;
@group(0) @binding(4) var<storage, read> src_vals: array<f32>;
@group(0) @binding(5) var<storage, read> teleport: array<f32>;
@group(0) @binding(6) var<storage, read> hub_vids: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_vals: array<f32>;

var<workgroup> wg_partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {
    let hub_idx = wg_id.y * 65535u + wg_id.x;
    let lid = lid_vec.x;
    var active_v: u32 = 0u;
    var acc: f32 = 0.0;
    if (hub_idx < params.hub_count) {
        active_v = hub_vids[hub_idx];
        let s = in_indptr[active_v];
        let e = in_indptr[active_v + 1u];
        for (var pos: u32 = s + lid; pos < e; pos = pos + 64u) {
            acc = acc + src_vals[in_srcs[pos]] * in_w[pos];
        }
    }
    wg_partial[lid] = acc;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            wg_partial[lid] = wg_partial[lid] + wg_partial[lid + stride];
        }
        workgroupBarrier();
    }

    if (lid == 0u && hub_idx < params.hub_count) {
        let sum_val = wg_partial[0];
        let alpha = bitcast<f32>(params.alpha_bits);
        let beta = bitcast<f32>(params.beta_bits);
        if (params.mode_tag == 1u) {
            out_vals[active_v] = sum_val;
        } else if (params.mode_tag == 0u && params.use_teleport != 0u) {
            out_vals[active_v] = beta * teleport[active_v] + alpha * sum_val;
        } else {
            out_vals[active_v] = beta + alpha * sum_val;
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FwdSpmvParams {
    num_local_nodes: u32,
    hub_count: u32,
    split_hubs: u32,
    _pad: u32,
}

const WGSL_SHARD_FWD_SPMV: &str = r#"
struct Params {
    num_local_nodes: u32,
    hub_count: u32,
    split_hubs: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read> out_weights: array<f32>;
@group(0) @binding(4) var<storage, read> auth_vec: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_hub: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_local_nodes) {
        return;
    }
    let s = out_indptr[u];
    let e = out_indptr[u + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {
        return;
    }
    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + out_weights[pos] * auth_vec[out_indices[pos]];
    }
    out_hub[u] = acc;
}
"#;

const WGSL_SHARD_FWD_SPMV_HUB: &str = r#"
struct Params {
    num_local_nodes: u32,
    hub_count: u32,
    split_hubs: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read> out_weights: array<f32>;
@group(0) @binding(4) var<storage, read> auth_vec: array<f32>;
@group(0) @binding(5) var<storage, read> hub_vids: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_hub: array<f32>;

var<workgroup> wg_partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {
    let hub_idx = wg_id.y * 65535u + wg_id.x;
    let lid = lid_vec.x;
    var active_u: u32 = 0u;
    var acc: f32 = 0.0;
    if (hub_idx < params.hub_count) {
        active_u = hub_vids[hub_idx];
        let s = out_indptr[active_u];
        let e = out_indptr[active_u + 1u];
        for (var pos: u32 = s + lid; pos < e; pos = pos + 64u) {
            acc = acc + out_weights[pos] * auth_vec[out_indices[pos]];
        }
    }
    wg_partial[lid] = acc;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            wg_partial[lid] = wg_partial[lid] + wg_partial[lid + stride];
        }
        workgroupBarrier();
    }
    if (lid == 0u && hub_idx < params.hub_count) {
        out_hub[active_u] = wg_partial[0];
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DegreeParams {
    num_local_nodes: u32,
    weighted: u32,
    scale_bits: u32,
    _pad: u32,
}

const WGSL_SHARD_DEGREE: &str = r#"
struct Params {
    num_local_nodes: u32,
    weighted: u32,
    scale_bits: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> weight_sums: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_scores: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_local_nodes) {
        return;
    }
    let scale = bitcast<f32>(params.scale_bits);
    if (params.weighted != 0u) {
        out_scores[u] = weight_sums[u] * scale;
    } else {
        out_scores[u] = f32(out_indptr[u + 1u] - out_indptr[u]) * scale;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WccEdgeParams {
    num_out_edges: u32,
    start_node: u32,
    _pad0: u32,
    _pad1: u32,
}

const WGSL_SHARD_WCC_EDGE: &str = r#"
struct Params {
    num_out_edges: u32,
    start_node: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> edge_local_srcs: array<u32>;
@group(0) @binding(2) var<storage, read> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read> global_labels: array<u32>;
@group(0) @binding(4) var<storage, read_write> cand_labels: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e_idx = gid.y * (65535u * 64u) + gid.x;
    if (e_idx >= params.num_out_edges) {
        return;
    }
    let gid_u = params.start_node + edge_local_srcs[e_idx];
    let gid_v = out_indices[e_idx];
    let lbl_u = global_labels[gid_u];
    let lbl_v = global_labels[gid_v];
    if (lbl_u < lbl_v) {
        atomicMin(&cand_labels[gid_v], lbl_u);
    } else if (lbl_v < lbl_u) {
        atomicMin(&cand_labels[gid_u], lbl_v);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ActiveFrontierParams {
    num_active: u32,
    start_node: u32,
    num_local_nodes: u32,
    _pad: u32,
}

const WGSL_SHARD_BFS_COOP: &str = r#"
struct Params {
    num_active: u32,
    start_node: u32,
    num_local_nodes: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read> frontier: array<u32>;
@group(0) @binding(4) var<storage, read_write> visited_bits: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {
    let idx = wg_id.y * 65535u + wg_id.x;
    if (idx >= params.num_active) {
        return;
    }
    let gid_u = frontier[idx];
    if (gid_u < params.start_node || gid_u >= params.start_node + params.num_local_nodes) {
        return;
    }
    let local_u = gid_u - params.start_node;
    let s = out_indptr[local_u];
    let e = out_indptr[local_u + 1u];
    let lid = lid_vec.x;
    for (var pos: u32 = s + lid; pos < e; pos = pos + 64u) {
        let dst = out_indices[pos];
        atomicOr(&visited_bits[dst >> 5u], 1u << (dst & 31u));
    }
}
"#;

const WGSL_SHARD_SSSP_COOP: &str = r#"
struct Params {
    num_active: u32,
    start_node: u32,
    num_local_nodes: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> out_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read> out_weights: array<f32>;
@group(0) @binding(4) var<storage, read> active_gids: array<u32>;
@group(0) @binding(5) var<storage, read> active_dists: array<f32>;
@group(0) @binding(6) var<storage, read_write> best_bits: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {
    let idx = wg_id.y * 65535u + wg_id.x;
    if (idx >= params.num_active) {
        return;
    }
    let gid_u = active_gids[idx];
    if (gid_u < params.start_node || gid_u >= params.start_node + params.num_local_nodes) {
        return;
    }
    let dist_u = active_dists[idx];
    let local_u = gid_u - params.start_node;
    let s = out_indptr[local_u];
    let e = out_indptr[local_u + 1u];
    let lid = lid_vec.x;
    for (var pos: u32 = s + lid; pos < e; pos = pos + 64u) {
        let dst = out_indices[pos];
        let cand = dist_u + out_weights[pos];
        atomicMin(&best_bits[dst], bitcast<u32>(cand));
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShardSymParams {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    _pad: u32,
}

const WGSL_SHARD_KCORE: &str = r#"
struct Params {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sym_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> sym_indices: array<u32>;
@group(0) @binding(3) var<storage, read> global_core: array<u32>;
@group(0) @binding(4) var<storage, read_write> owned_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> changed_cnt: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.num_local_nodes) {
        return;
    }
    let gid_u = params.start_node + local_u;
    let cur_k = global_core[gid_u];
    if (cur_k == 0u) {
        owned_out[local_u] = 0u;
        return;
    }

    let s = sym_indptr[local_u];
    let e = sym_indptr[local_u + 1u];
    var new_h: u32 = 0u;

    if (cur_k <= 64u) {
        var counts: array<u32, 65>;
        for (var b: u32 = 0u; b <= cur_k; b = b + 1u) {
            counts[b] = 0u;
        }
        for (var pos: u32 = s; pos < e; pos = pos + 1u) {
            let nbr = sym_indices[pos];
            if (nbr != gid_u) {
                let nk = min(global_core[nbr], cur_k);
                counts[nk] = counts[nk] + 1u;
            }
        }
        var acc: u32 = 0u;
        var h: u32 = cur_k;
        loop {
            if (h == 0u) {
                break;
            }
            acc = acc + counts[h];
            if (acc >= h) {
                new_h = h;
                break;
            }
            h = h - 1u;
        }
    } else {
        var lo: u32 = 0u;
        var hi: u32 = cur_k;
        while (lo < hi) {
            let mid = (lo + hi + 1u) >> 1u;
            var ge_cnt: u32 = 0u;
            for (var pos: u32 = s; pos < e; pos = pos + 1u) {
                let nbr = sym_indices[pos];
                if (nbr != gid_u && global_core[nbr] >= mid) {
                    ge_cnt = ge_cnt + 1u;
                    if (ge_cnt >= mid) {
                        break;
                    }
                }
            }
            if (ge_cnt >= mid) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        new_h = lo;
    }

    owned_out[local_u] = new_h;
    if (new_h < cur_k) {
        atomicAdd(&changed_cnt[0], 1u);
    }
}
"#;

const WGSL_SHARD_LPA: &str = r#"
struct Params {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sym_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> sym_indices: array<u32>;
@group(0) @binding(3) var<storage, read> sym_weights: array<f32>;
@group(0) @binding(4) var<storage, read> cur_labels: array<u32>;
@group(0) @binding(5) var<storage, read_write> owned_next: array<u32>;
@group(0) @binding(6) var<storage, read_write> scratch_lbls: array<u32>;
@group(0) @binding(7) var<storage, read_write> scratch_ws: array<f32>;
@group(0) @binding(8) var<storage, read_write> changed_cnt: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.num_local_nodes) {
        return;
    }

    let global_u = params.start_node + local_u;
    let s = sym_indptr[local_u];
    let e = sym_indptr[local_u + 1u];
    let cur_u = cur_labels[global_u];
    if (s >= e) {
        owned_next[local_u] = cur_u;
        return;
    }

    let len = e - s;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        scratch_lbls[pos] = cur_labels[sym_indices[pos]];
        scratch_ws[pos] = sym_weights[pos];
    }

    var gaps: array<u32, 8> = array<u32, 8>(701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);
    for (var gi: u32 = 0u; gi < 8u; gi = gi + 1u) {
        let gap = gaps[gi];
        if (gap >= len) {
            continue;
        }
        for (var i: u32 = gap; i < len; i = i + 1u) {
            let key_l = scratch_lbls[s + i];
            let key_w = scratch_ws[s + i];
            var j: u32 = i;
            while (j >= gap && scratch_lbls[s + j - gap] > key_l) {
                scratch_lbls[s + j] = scratch_lbls[s + j - gap];
                scratch_ws[s + j] = scratch_ws[s + j - gap];
                j = j - gap;
            }
            scratch_lbls[s + j] = key_l;
            scratch_ws[s + j] = key_w;
        }
    }

    var best_lbl: u32 = cur_u;
    var best_w: f32 = -1.0;
    var idx: u32 = s;
    while (idx < e) {
        let lbl = scratch_lbls[idx];
        var sum_w: f32 = 0.0;
        while (idx < e && scratch_lbls[idx] == lbl) {
            sum_w = sum_w + scratch_ws[idx];
            idx = idx + 1u;
        }
        if (sum_w > best_w + 1e-6 || (abs(sum_w - best_w) <= 1e-6 && lbl < best_lbl)) {
            best_w = sum_w;
            best_lbl = lbl;
        }
    }

    var chosen = best_lbl;
    if (((global_u + params.iter) & 1u) != 0u) {
        chosen = min(best_lbl, cur_u);
    }
    owned_next[local_u] = chosen;
    if (chosen != cur_u) {
        atomicAdd(&changed_cnt[0], 1u);
    }
}
"#;

const WGSL_SHARD_MODULARITY: &str = r#"
struct Params {
    num_local_nodes: u32,
    start_node: u32,
    iter: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mod_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> mod_indices: array<u32>;
@group(0) @binding(3) var<storage, read> mod_weights: array<f32>;
@group(0) @binding(4) var<storage, read> comm_labels: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_internal_w: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.num_local_nodes) {
        return;
    }
    let global_u = params.start_node + local_u;
    let cu = comm_labels[global_u];
    let s = mod_indptr[local_u];
    let e = mod_indptr[local_u + 1u];
    var sum: f32 = 0.0;
    var c_comp: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        if (comm_labels[mod_indices[pos]] == cu) {
            let y = mod_weights[pos] - c_comp;
            let t = sum + y;
            c_comp = (t - sum) - y;
            sum = t;
        }
    }
    out_internal_w[local_u] = sum;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShardTriParams {
    num_dag_edges: u32,
    start_node: u32,
    total_base: u32,
    _pad: u32,
}

const WGSL_SHARD_TRIANGLES: &str = r#"
struct Params {
    num_dag_edges: u32,
    start_node: u32,
    total_base: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dag_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> dag_indices: array<u32>;
@group(0) @binding(3) var<storage, read> edge_local_u: array<u32>;
@group(0) @binding(4) var<storage, read> edge_target_slot: array<u32>;
@group(0) @binding(5) var<storage, read> mirror_indptr: array<u32>;
@group(0) @binding(6) var<storage, read> mirror_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> counters_u64: array<atomic<u32>>;

fn add_u64_pair(base_slot: u32, delta: u32) {
    let prev = atomicAdd(&counters_u64[base_slot], delta);
    if (prev + delta < prev) {
        atomicAdd(&counters_u64[base_slot + 1u], 1u);
    }
}

fn add_node_u64(v: u32, delta: u32) {
    add_u64_pair(v * 2u, delta);
}

fn add_total_u64(delta: u32) {
    add_u64_pair(params.total_base, delta);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e_idx = gid.y * (65535u * 64u) + gid.x;
    if (e_idx >= params.num_dag_edges) {
        return;
    }

    let local_u = edge_local_u[e_idx];
    let u = params.start_node + local_u;
    let v = dag_indices[e_idx];
    let slot = edge_target_slot[e_idx];

    var i: u32 = dag_indptr[local_u];
    let end_u: u32 = dag_indptr[local_u + 1u];

    var shared_uv: u32 = 0u;
    if ((slot & 0x80000000u) == 0u) {
        var j: u32 = dag_indptr[slot];
        let end_v: u32 = dag_indptr[slot + 1u];
        while (i < end_u && j < end_v) {
            let wu = dag_indices[i];
            let wv = dag_indices[j];
            if (wu == wv) {
                shared_uv = shared_uv + 1u;
                add_node_u64(wu, 1u);
                i = i + 1u;
                j = j + 1u;
            } else if (wu < wv) {
                i = i + 1u;
            } else {
                j = j + 1u;
            }
        }
    } else {
        let mslot = slot & 0x7FFFFFFFu;
        if (mslot != 0x7FFFFFFFu) {
            var j: u32 = mirror_indptr[mslot];
            let end_v: u32 = mirror_indptr[mslot + 1u];
            while (i < end_u && j < end_v) {
                let wu = dag_indices[i];
                let wv = mirror_indices[j];
                if (wu == wv) {
                    shared_uv = shared_uv + 1u;
                    add_node_u64(wu, 1u);
                    i = i + 1u;
                    j = j + 1u;
                } else if (wu < wv) {
                    i = i + 1u;
                } else {
                    j = j + 1u;
                }
            }
        }
    }

    if (shared_uv > 0u) {
        add_node_u64(u, shared_uv);
        add_node_u64(v, shared_uv);
        add_total_u64(shared_uv);
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BipParams {
    count: u32,
    restart_bits: u32,
    alpha_bits: u32,
    _pad: u32,
}

const WGSL_SHARD_BIP_SCATTER: &str = r#"
struct Params {
    num_entities: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ent_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> ent_nodes: array<u32>;
@group(0) @binding(3) var<storage, read> scaled_x: array<f32>;
@group(0) @binding(4) var<storage, read> idf_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_entity_z: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let eid = gid.y * (65535u * 64u) + gid.x;
    if (eid >= params.num_entities) {
        return;
    }
    let s = ent_indptr[eid];
    let e = ent_indptr[eid + 1u];
    var sum_x: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        sum_x = sum_x + scaled_x[ent_nodes[pos]];
    }
    out_entity_z[eid] = sum_x * idf_w[eid];
}
"#;

const WGSL_SHARD_BIP_GATHER: &str = r#"
struct Params {
    num_nodes: u32,
    restart_bits: u32,
    alpha_bits: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> node_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> node_entities: array<u32>;
@group(0) @binding(3) var<storage, read> seed_slice: array<f32>;
@group(0) @binding(4) var<storage, read> z_scaled: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_next_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.y * (65535u * 64u) + gid.x;
    if (u >= params.num_nodes) {
        return;
    }
    let s = node_indptr[u];
    let e = node_indptr[u + 1u];
    var walk_sum: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        walk_sum = walk_sum + z_scaled[node_entities[pos]];
    }
    let restart_c = bitcast<f32>(params.restart_bits);
    let alpha = bitcast<f32>(params.alpha_bits);
    out_next_x[u] = restart_c * seed_slice[u] + alpha * walk_sum;
}
"#;

// ============================================================================
// PERSISTENT VRAM SHARD HANDLES
// ============================================================================

struct GpuPartitionShard {
    ctx: Arc<WgpuSharedContext>,
    global_num_nodes: usize,
    start_node: usize,
    num_local_nodes: usize,
    num_out_edges: usize,
    in_hub_count: u32,
    out_hub_count: u32,
    local_out_weight_sums: Vec<f32>,
    out_indptr_buf: wgpu::Buffer,
    out_indices_buf: wgpu::Buffer,
    out_weights_buf: wgpu::Buffer,
    out_edge_local_srcs_buf: wgpu::Buffer,
    out_weight_sums_buf: wgpu::Buffer,
    out_hub_vids_buf: wgpu::Buffer,
    in_indptr_buf: wgpu::Buffer,
    in_srcs_buf: wgpu::Buffer,
    in_raw_w_buf: wgpu::Buffer,
    in_norm_w_buf: wgpu::Buffer,
    in_hub_vids_buf: wgpu::Buffer,
    num_in_edges: usize,
    prop_in_adj_buf: wgpu::Buffer,
    prop_out_adj_buf: wgpu::Buffer,
}

impl GpuPartitionShard {
    fn upload(view: &PartitionShardView<'_>) -> Result<Self> {
        let ctx = shared_wgpu_context()?;
        let _ = shared_shard_pipelines(&ctx);
        let d = &ctx.device;

        if view.out_indices.len() > (u32::MAX as usize)
            || view.in_local_or_mirror_srcs.len() > (u32::MAX as usize)
        {
            return Err(Error::BackendUnsupported {
                backend: "wgpu".into(),
                algorithm: "distributed_shard_upload".into(),
                reason: "worker shard exceeds 4.29B edges per partition".into(),
            });
        }

        let m = view.num_local_nodes;
        let out_indptr_u32: Vec<u32> = view.out_indptr.iter().map(|&p| p as u32).collect();
        let in_indptr_u32: Vec<u32> = view.in_indptr.iter().map(|&p| p as u32).collect();

        let mut out_hubs = Vec::new();
        let mut out_edge_local_srcs = Vec::with_capacity(view.out_indices.len());
        for local_u in 0..m {
            let s = out_indptr_u32[local_u];
            let e = out_indptr_u32[local_u + 1];
            let deg = e - s;
            if deg >= HUB_DEGREE_THRESHOLD {
                out_hubs.push(local_u as u32);
            }
            for _ in s..e {
                out_edge_local_srcs.push(local_u as u32);
            }
        }

        let mut in_hubs = Vec::new();
        for local_v in 0..m {
            let deg = in_indptr_u32[local_v + 1] - in_indptr_u32[local_v];
            if deg >= HUB_DEGREE_THRESHOLD {
                in_hubs.push(local_v as u32);
            }
        }

        let in_global_srcs: Vec<u32> = view
            .in_local_or_mirror_srcs
            .iter()
            .map(|&raw| {
                let idx = raw as usize;
                if idx < m {
                    (view.start_node + idx) as u32
                } else {
                    view.mirror_gids[idx - m]
                }
            })
            .collect();
        let (prop_in_adj, _) = pack_adj_and_hubs(&in_indptr_u32, &in_global_srcs);
        let (prop_out_adj, _) = pack_adj_and_hubs(&out_indptr_u32, view.out_indices);

        Ok(Self {
            out_indptr_buf: storage_u32_buf(d, "sh_out_ip", &out_indptr_u32),
            out_indices_buf: storage_u32_buf(d, "sh_out_idx", view.out_indices),
            out_weights_buf: storage_f32_buf(d, "sh_out_w", view.out_weights),
            out_edge_local_srcs_buf: storage_u32_buf(d, "sh_out_esrc", &out_edge_local_srcs),
            out_weight_sums_buf: storage_f32_buf(d, "sh_out_wsum", view.local_out_weight_sums),
            out_hub_vids_buf: storage_u32_buf(d, "sh_out_hubs", &out_hubs),
            in_indptr_buf: storage_u32_buf(d, "sh_in_ip", &in_indptr_u32),
            in_srcs_buf: storage_u32_buf(d, "sh_in_srcs", view.in_local_or_mirror_srcs),
            in_raw_w_buf: storage_f32_buf(d, "sh_in_raw_w", view.in_raw_weights),
            in_norm_w_buf: storage_f32_buf(d, "sh_in_norm_w", view.in_norm_weights),
            in_hub_vids_buf: storage_u32_buf(d, "sh_in_hubs", &in_hubs),
            num_in_edges: view.in_local_or_mirror_srcs.len(),
            prop_in_adj_buf: storage_u32_buf(d, "sh_prop_in_adj", &prop_in_adj),
            prop_out_adj_buf: storage_u32_buf(d, "sh_prop_out_adj", &prop_out_adj),
            global_num_nodes: view.global_num_nodes,
            start_node: view.start_node,
            num_local_nodes: m,
            num_out_edges: view.out_indices.len(),
            in_hub_count: in_hubs.len() as u32,
            out_hub_count: out_hubs.len() as u32,
            local_out_weight_sums: view.local_out_weight_sums.to_vec(),
            ctx,
        })
    }
}

struct GpuSymShard {
    ctx: Arc<WgpuSharedContext>,
    start_node: usize,
    num_local_nodes: usize,
    num_sym_edges: usize,
    sym_hub_count: u32,
    prop_sym_adj_buf: wgpu::Buffer,
    sym_indptr_buf: wgpu::Buffer,
    sym_indices_buf: wgpu::Buffer,
    sym_weights_buf: wgpu::Buffer,
    scratch_lbls_buf: wgpu::Buffer,
    scratch_ws_buf: wgpu::Buffer,
    mod_indptr_buf: wgpu::Buffer,
    mod_indices_buf: wgpu::Buffer,
    mod_weights_f32_buf: wgpu::Buffer,
    mod_self_loops: Vec<f64>,
    mod_node_strengths: Vec<f64>,
    mod_local_total_weight: f64,
}

impl GpuSymShard {
    fn upload(sym: &SymShardView<'_>) -> Result<Self> {
        let ctx = shared_wgpu_context()?;
        let _ = shared_shard_pipelines(&ctx);
        let d = &ctx.device;

        let sym_ip_u32: Vec<u32> = sym.sym_indptr.iter().map(|&p| p as u32).collect();
        let (prop_sym_adj, sym_hub_count) = pack_adj_and_hubs(&sym_ip_u32, sym.sym_indices);
        let mod_ip_u32: Vec<u32> = sym.mod_indptr.iter().map(|&p| p as u32).collect();
        let mod_w_f32: Vec<f32> = sym.mod_weights.iter().map(|&w| w as f32).collect();
        let scratch_bytes = ((sym.sym_indices.len().max(1)) * 4) as u64;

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
            num_sym_edges: sym.sym_indices.len(),
            sym_hub_count,
            prop_sym_adj_buf: storage_u32_buf(d, "sh_prop_sym_adj", &prop_sym_adj),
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
            mod_self_loops: sym.mod_self_loops.to_vec(),
            mod_node_strengths: sym.mod_node_strengths.to_vec(),
            mod_local_total_weight: sym.mod_local_total_weight,
            ctx,
        })
    }
}

struct GpuDagShard {
    ctx: Arc<WgpuSharedContext>,
    start_node: usize,
    num_dag_edges: usize,
    dag_indptr_buf: wgpu::Buffer,
    dag_indices_buf: wgpu::Buffer,
    edge_local_u_buf: wgpu::Buffer,
    edge_target_slot_buf: wgpu::Buffer,
}

impl GpuDagShard {
    fn upload(dag: &DagShardView<'_>) -> Result<Self> {
        let ctx = shared_wgpu_context()?;
        let _ = shared_shard_pipelines(&ctx);
        let d = &ctx.device;

        let m = dag.num_local_nodes;
        let start = dag.start_node;
        let end = start + m;
        let nnz = dag.dag_indices.len();

        let dag_ip_u32: Vec<u32> = dag.dag_indptr.iter().map(|&p| p as u32).collect();
        let mut edge_local_u = Vec::with_capacity(nnz);
        let mut edge_target_slot = Vec::with_capacity(nnz);

        for local_u in 0..m {
            let s = dag.dag_indptr[local_u];
            let e = dag.dag_indptr[local_u + 1];
            for pos in s..e {
                let v_u32 = dag.dag_indices[pos];
                let v = v_u32 as usize;
                let slot = if v >= start && v < end {
                    (v - start) as u32
                } else if let Ok(mslot) = dag.mirror_vids.binary_search(&v_u32) {
                    MIRROR_SLOT_BIT | (mslot as u32)
                } else {
                    0xFFFF_FFFF
                };
                edge_local_u.push(local_u as u32);
                edge_target_slot.push(slot);
            }
        }

        Ok(Self {
            start_node: start,
            num_dag_edges: nnz,
            dag_indptr_buf: storage_u32_buf(d, "sh_dag_ip", &dag_ip_u32),
            dag_indices_buf: storage_u32_buf(d, "sh_dag_idx", dag.dag_indices),
            edge_local_u_buf: storage_u32_buf(d, "sh_dag_elu", &edge_local_u),
            edge_target_slot_buf: storage_u32_buf(d, "sh_dag_slot", &edge_target_slot),
            ctx,
        })
    }
}

struct GpuBipartiteShard {
    ctx: Arc<WgpuSharedContext>,
    num_nodes: usize,
    num_entities: usize,
    node_weight_sums: Vec<f32>,
    node_indptr_buf: wgpu::Buffer,
    node_entities_buf: wgpu::Buffer,
    ent_indptr_buf: wgpu::Buffer,
    ent_nodes_buf: wgpu::Buffer,
    idf_w_buf: wgpu::Buffer,
    seed_buf: wgpu::Buffer,
}

impl GpuBipartiteShard {
    fn upload(bsh: &BipartiteShardView<'_>) -> Result<Self> {
        let ctx = shared_wgpu_context()?;
        let _ = shared_shard_pipelines(&ctx);
        let d = &ctx.device;

        let num_nodes = bsh.tile.num_nodes;
        let num_entities = bsh.tile.num_entities;
        let node_ip_u32: Vec<u32> = bsh.tile.indptr.iter().map(|&p| p as u32).collect();

        // Build transposed entity -> local_node CSR once for contention-free GPU scatter
        let mut counts = vec![0_u32; num_entities];
        for local_u in 0..num_nodes {
            let s = bsh.tile.indptr[local_u] as usize;
            let e = bsh.tile.indptr[local_u + 1] as usize;
            for &eid in &bsh.tile.indices[s..e] {
                counts[eid as usize] += 1;
            }
        }
        let mut ent_indptr = vec![0_u32; num_entities + 1];
        for eid in 0..num_entities {
            ent_indptr[eid + 1] = ent_indptr[eid] + counts[eid];
        }
        let mut cursor = ent_indptr[..num_entities].to_vec();
        let mut ent_nodes = vec![0_u32; ent_indptr[num_entities] as usize];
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
            node_weight_sums: bsh.tile.node_weight_sums.clone(),
            node_indptr_buf: storage_u32_buf(d, "sh_bip_nip", &node_ip_u32),
            node_entities_buf: storage_u32_buf(d, "sh_bip_nents", &bsh.tile.indices),
            ent_indptr_buf: storage_u32_buf(d, "sh_bip_eip", &ent_indptr),
            ent_nodes_buf: storage_u32_buf(d, "sh_bip_enodes", &ent_nodes),
            idf_w_buf: storage_f32_buf(d, "sh_bip_idf", bsh.idf_weights),
            seed_buf: storage_f32_buf(d, "sh_bip_seed", bsh.seed_slice),
            ctx,
        })
    }
}

fn downcast_partition(h: &OpaqueDeviceShard) -> Result<&GpuPartitionShard> {
    h.downcast_ref::<GpuPartitionShard>().ok_or_else(|| {
        Error::Internal("OpaqueDeviceShard type mismatch (expected GpuPartitionShard)".into())
    })
}

fn downcast_sym(h: &OpaqueDeviceShard) -> Result<&GpuSymShard> {
    h.downcast_ref::<GpuSymShard>().ok_or_else(|| {
        Error::Internal("OpaqueDeviceShard type mismatch (expected GpuSymShard)".into())
    })
}

fn downcast_dag(h: &OpaqueDeviceShard) -> Result<&GpuDagShard> {
    h.downcast_ref::<GpuDagShard>().ok_or_else(|| {
        Error::Internal("OpaqueDeviceShard type mismatch (expected GpuDagShard)".into())
    })
}

fn downcast_bip(h: &OpaqueDeviceShard) -> Result<&GpuBipartiteShard> {
    h.downcast_ref::<GpuBipartiteShard>().ok_or_else(|| {
        Error::Internal("OpaqueDeviceShard type mismatch (expected GpuBipartiteShard)".into())
    })
}

// ============================================================================
// SHARD COMPUTE PLUGIN IMPLEMENTATIONS (`"wgpu"` & `"cuda"`)
// ============================================================================

/// Cross-vendor physical `wgpu` worker shard executor (`"wgpu"`).
#[derive(Debug, Default)]
pub struct WgpuShardComputePlugin;

impl ShardComputePlugin for WgpuShardComputePlugin {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        shared_wgpu_context().map(|_| ()).map_err(|e| e.to_string())
    }

    fn upload_partition_shard(&self, shard: &PartitionShardView<'_>) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuPartitionShard::upload(shard)?))
    }

    fn upload_sym_shard(&self, sym: &SymShardView<'_>) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuSymShard::upload(sym)?))
    }

    fn upload_dag_shard(&self, dag: &DagShardView<'_>) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuDagShard::upload(dag)?))
    }

    fn upload_bipartite_shard(&self, bsh: &BipartiteShardView<'_>) -> Result<OpaqueDeviceShard> {
        Ok(Arc::new(GpuBipartiteShard::upload(bsh)?))
    }

    fn pull_step(
        &self,
        handle: &OpaqueDeviceShard,
        mode: ShardPullMode,
        alpha: f32,
        beta_base: f32,
        owned_values: &[f32],
        mirror_values: &[f32],
        owned_teleport: Option<&[f32]>,
    ) -> Result<ShardPullOutput> {
        let sh = downcast_partition(handle)?;
        let m = sh.num_local_nodes;
        if m == 0 {
            return Ok(ShardPullOutput {
                next_owned: Vec::new(),
                local_l1_diff: 0.0,
                local_l2_sq: 0.0,
                local_dangling_sum: 0.0,
            });
        }

        let d = &sh.ctx.device;
        let q = &sh.ctx.queue;
        let pipes = shared_shard_pipelines(&sh.ctx);

        let mut combined_src = Vec::with_capacity(owned_values.len() + mirror_values.len());
        combined_src.extend_from_slice(owned_values);
        combined_src.extend_from_slice(mirror_values);
        let src_buf = storage_f32_buf(d, "sh_pull_src", &combined_src);
        let tp_buf = storage_f32_buf(d, "sh_pull_tp", owned_teleport.unwrap_or(&[]));
        let byte_len = (m * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_pull_out", byte_len);

        let mode_tag = match mode {
            ShardPullMode::PageRank => 0,
            ShardPullMode::Eigenvector => 1,
            ShardPullMode::Katz => 2,
        };
        let params = PullSpmvParams {
            num_local_nodes: m as u32,
            mode_tag,
            alpha_bits: alpha.to_bits(),
            beta_bits: beta_base.to_bits(),
            use_teleport: u32::from(owned_teleport.is_some()),
            hub_count: sh.in_hub_count,
            split_hubs: u32::from(sh.in_hub_count > 0),
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_pull_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let w_buf = match mode {
            ShardPullMode::PageRank => &sh.in_norm_w_buf,
            ShardPullMode::Eigenvector | ShardPullMode::Katz => &sh.in_raw_w_buf,
        };

        let bg_reg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_pull_bg"),
            layout: &pipes.pull_spmv.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sh.in_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sh.in_srcs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_pull_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.pull_spmv);
            pass.set_bind_group(0, &bg_reg, &[]);
            let (dx, dy) = dispatch_threads_2d(m, 64);
            pass.dispatch_workgroups(dx, dy, 1);

            if sh.in_hub_count > 0 {
                let bg_hub = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sh_pull_hub_bg"),
                    layout: &pipes.pull_spmv_hub.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sh.in_indptr_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sh.in_srcs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: w_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: src_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: tp_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: sh.in_hub_vids_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: out_buf.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(&pipes.pull_spmv_hub);
                pass.set_bind_group(0, &bg_hub, &[]);
                let (hx, hy) = dispatch_workgroups_2d(sh.in_hub_count);
                pass.dispatch_workgroups(hx, hy, 1);
            }
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let mut next_owned = read_back_f32(d, &stage_buf)?;
        next_owned.truncate(m);

        let mut local_l1_diff = 0.0_f64;
        let mut local_l2_sq = 0.0_f64;
        let mut local_dangling_sum = 0.0_f64;
        for i in 0..m {
            local_l1_diff += (next_owned[i] - owned_values[i]).abs() as f64;
            local_l2_sq += (next_owned[i] as f64) * (next_owned[i] as f64);
            if sh.local_out_weight_sums[i] <= 0.0 {
                local_dangling_sum += next_owned[i] as f64;
            }
        }

        Ok(ShardPullOutput {
            next_owned,
            local_l1_diff,
            local_l2_sq,
            local_dangling_sum,
        })
    }

    fn forward_spmv_step(
        &self,
        handle: &OpaqueDeviceShard,
        auth_vec: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        let sh = downcast_partition(handle)?;
        let m = sh.num_local_nodes;
        if m == 0 {
            return Ok((Vec::new(), 0.0));
        }

        let d = &sh.ctx.device;
        let q = &sh.ctx.queue;
        let pipes = shared_shard_pipelines(&sh.ctx);

        let auth_buf = storage_f32_buf(d, "sh_fwd_auth", auth_vec);
        let byte_len = (m * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_fwd_out", byte_len);

        let params = FwdSpmvParams {
            num_local_nodes: m as u32,
            hub_count: sh.out_hub_count,
            split_hubs: u32::from(sh.out_hub_count > 0),
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_fwd_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg_reg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_fwd_bg"),
            layout: &pipes.fwd_spmv.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sh.out_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sh.out_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sh.out_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: auth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_fwd_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.fwd_spmv);
            pass.set_bind_group(0, &bg_reg, &[]);
            let (dx, dy) = dispatch_threads_2d(m, 64);
            pass.dispatch_workgroups(dx, dy, 1);

            if sh.out_hub_count > 0 {
                let bg_hub = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sh_fwd_hub_bg"),
                    layout: &pipes.fwd_spmv_hub.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: param_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sh.out_indptr_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sh.out_indices_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: sh.out_weights_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: auth_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: sh.out_hub_vids_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: out_buf.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(&pipes.fwd_spmv_hub);
                pass.set_bind_group(0, &bg_hub, &[]);
                let (hx, hy) = dispatch_workgroups_2d(sh.out_hub_count);
                pass.dispatch_workgroups(hx, hy, 1);
            }
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let mut next_hub = read_back_f32(d, &stage_buf)?;
        next_hub.truncate(m);
        let local_l2_sq: f64 = next_hub.iter().map(|&x| (x as f64) * (x as f64)).sum();
        Ok((next_hub, local_l2_sq))
    }

    fn degree_shard(
        &self,
        handle: &OpaqueDeviceShard,
        weighted: bool,
        global_n: usize,
    ) -> Result<Vec<f32>> {
        let sh = downcast_partition(handle)?;
        let m = sh.num_local_nodes;
        if m == 0 {
            return Ok(Vec::new());
        }
        if global_n <= 1 {
            return Ok(vec![0.0; m]);
        }

        let d = &sh.ctx.device;
        let q = &sh.ctx.queue;
        let pipes = shared_shard_pipelines(&sh.ctx);

        let scale = 1.0_f32 / ((global_n - 1) as f32);
        let params = DegreeParams {
            num_local_nodes: m as u32,
            weighted: u32::from(weighted),
            scale_bits: scale.to_bits(),
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_deg_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let byte_len = (m * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_deg_out", byte_len);

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_deg_bg"),
            layout: &pipes.degree.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sh.out_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sh.out_weight_sums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_deg_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.degree);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(m, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let mut scores = read_back_f32(d, &stage_buf)?;
        scores.truncate(m);
        Ok(scores)
    }

    fn wcc_relax(
        &self,
        handle: &OpaqueDeviceShard,
        global_labels: &[u32],
    ) -> Result<Vec<(u32, u32)>> {
        let sh = downcast_partition(handle)?;
        if sh.num_out_edges == 0 || global_labels.is_empty() {
            return Ok(Vec::new());
        }

        let d = &sh.ctx.device;
        let q = &sh.ctx.queue;
        let pipes = shared_shard_pipelines(&sh.ctx);

        let cur_buf = storage_u32_buf(d, "sh_wcc_cur", global_labels);
        let cand_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_wcc_cand"),
            contents: bytemuck::cast_slice(global_labels),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let byte_len = (global_labels.len() * 4) as u64;
        let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_wcc_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = WccEdgeParams {
            num_out_edges: sh.num_out_edges as u32,
            start_node: sh.start_node as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_wcc_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_wcc_bg"),
            layout: &pipes.wcc_edge.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sh.out_edge_local_srcs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sh.out_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cur_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cand_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_wcc_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.wcc_edge);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(sh.num_out_edges, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&cand_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let cands = read_back_u32(d, &stage_buf)?;
        let mut proposals = Vec::new();
        for (vid, (&new_l, &old_l)) in cands.iter().zip(global_labels.iter()).enumerate() {
            if new_l < old_l {
                proposals.push((vid as u32, new_l));
            }
        }
        Ok(proposals)
    }

    fn bfs_expand(
        &self,
        handle: &OpaqueDeviceShard,
        _cur_depth: u32,
        owned_frontier: &[u32],
    ) -> Result<Vec<u32>> {
        let sh = downcast_partition(handle)?;
        if owned_frontier.is_empty() || sh.num_out_edges == 0 || sh.global_num_nodes == 0 {
            return Ok(Vec::new());
        }

        let d = &sh.ctx.device;
        let q = &sh.ctx.queue;
        let pipes = shared_shard_pipelines(&sh.ctx);

        let num_words = sh.global_num_nodes.div_ceil(32).max(1);
        let zero_words = vec![0_u32; num_words];
        let visited_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_bfs_bits"),
            contents: bytemuck::cast_slice(&zero_words),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let byte_len = (num_words * 4) as u64;
        let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_bfs_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frontier_buf = storage_u32_buf(d, "sh_bfs_frontier", owned_frontier);

        let params = ActiveFrontierParams {
            num_active: owned_frontier.len() as u32,
            start_node: sh.start_node as u32,
            num_local_nodes: sh.num_local_nodes as u32,
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_bfs_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_bfs_bg"),
            layout: &pipes.bfs_coop.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sh.out_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sh.out_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: frontier_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: visited_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_bfs_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.bfs_coop);
            pass.set_bind_group(0, &bg, &[]);
            let (wx, wy) = dispatch_workgroups_2d(owned_frontier.len() as u32);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        enc.copy_buffer_to_buffer(&visited_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let words = read_back_u32(d, &stage_buf)?;
        let mut discovered = Vec::new();
        for (wi, &word) in words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let vid = wi * 32 + bit;
                if vid < sh.global_num_nodes {
                    discovered.push(vid as u32);
                }
                w &= w - 1;
            }
        }
        Ok(discovered)
    }

    fn sssp_relax(
        &self,
        handle: &OpaqueDeviceShard,
        active_owned: &[(u32, f32)],
    ) -> Result<Vec<(u32, f32)>> {
        let sh = downcast_partition(handle)?;
        if active_owned.is_empty() || sh.num_out_edges == 0 || sh.global_num_nodes == 0 {
            return Ok(Vec::new());
        }

        let d = &sh.ctx.device;
        let q = &sh.ctx.queue;
        let pipes = shared_shard_pipelines(&sh.ctx);

        let mut gids = Vec::with_capacity(active_owned.len());
        let mut dists = Vec::with_capacity(active_owned.len());
        for &(g, dist) in active_owned {
            gids.push(g);
            dists.push(dist);
        }
        let gids_buf = storage_u32_buf(d, "sh_sssp_gids", &gids);
        let dists_buf = storage_f32_buf(d, "sh_sssp_dists", &dists);

        let init_inf = vec![POS_INF_BITS; sh.global_num_nodes];
        let best_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_sssp_best"),
            contents: bytemuck::cast_slice(&init_inf),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let byte_len = (sh.global_num_nodes * 4) as u64;
        let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_sssp_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = ActiveFrontierParams {
            num_active: active_owned.len() as u32,
            start_node: sh.start_node as u32,
            num_local_nodes: sh.num_local_nodes as u32,
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_sssp_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_sssp_bg"),
            layout: &pipes.sssp_coop.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sh.out_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sh.out_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sh.out_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: gids_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: dists_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: best_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_sssp_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.sssp_coop);
            pass.set_bind_group(0, &bg, &[]);
            let (wx, wy) = dispatch_workgroups_2d(active_owned.len() as u32);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        enc.copy_buffer_to_buffer(&best_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let bits_vec = read_back_u32(d, &stage_buf)?;
        let mut out = Vec::new();
        for (vid, &bits) in bits_vec.iter().enumerate() {
            if bits < POS_INF_BITS {
                out.push((vid as u32, f32::from_bits(bits)));
            }
        }
        Ok(out)
    }

    fn kcore_hindex_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        global_core: &[u32],
    ) -> Result<(Vec<u32>, u64)> {
        let sym = downcast_sym(sym_handle)?;
        let m = sym.num_local_nodes;
        if m == 0 {
            return Ok((Vec::new(), 0));
        }

        let d = &sym.ctx.device;
        let q = &sym.ctx.queue;
        let pipes = shared_shard_pipelines(&sym.ctx);

        let core_buf = storage_u32_buf(d, "sh_kc_in", global_core);
        let byte_len = (m * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_kc_out", byte_len);
        let changed_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_kc_chg"),
            contents: bytemuck::cast_slice(&[0_u32]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let chg_stage = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_kc_chg_st"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = ShardSymParams {
            num_local_nodes: m as u32,
            start_node: sym.start_node as u32,
            iter: 0,
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_kc_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_kc_bg"),
            layout: &pipes.kcore.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sym.sym_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sym.sym_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: core_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: changed_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_kc_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.kcore);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(m, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        enc.copy_buffer_to_buffer(&changed_buf, 0, &chg_stage, 0, 4);
        q.submit(Some(enc.finish()));

        let mut next_owned = read_back_u32(d, &stage_buf)?;
        next_owned.truncate(m);
        let chg = read_back_u32(d, &chg_stage)?;
        Ok((next_owned, chg[0] as u64))
    }

    fn lpa_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        iter: u32,
        cur_labels: &[u32],
    ) -> Result<(Vec<u32>, u64)> {
        let sym = downcast_sym(sym_handle)?;
        let m = sym.num_local_nodes;
        if m == 0 {
            return Ok((Vec::new(), 0));
        }

        let d = &sym.ctx.device;
        let q = &sym.ctx.queue;
        let pipes = shared_shard_pipelines(&sym.ctx);

        let lbl_buf = storage_u32_buf(d, "sh_lpa_cur", cur_labels);
        let byte_len = (m * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_lpa_out", byte_len);
        let changed_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_lpa_chg"),
            contents: bytemuck::cast_slice(&[0_u32]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let chg_stage = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_lpa_chg_st"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = ShardSymParams {
            num_local_nodes: m as u32,
            start_node: sym.start_node as u32,
            iter,
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_lpa_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_lpa_bg"),
            layout: &pipes.lpa.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sym.sym_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sym.sym_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sym.sym_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lbl_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: sym.scratch_lbls_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: sym.scratch_ws_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: changed_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_lpa_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.lpa);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(m, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        enc.copy_buffer_to_buffer(&changed_buf, 0, &chg_stage, 0, 4);
        q.submit(Some(enc.finish()));

        let mut next_owned = read_back_u32(d, &stage_buf)?;
        next_owned.truncate(m);
        let chg = read_back_u32(d, &chg_stage)?;
        Ok((next_owned, chg[0] as u64))
    }

    fn modularity_shard(
        &self,
        sym_handle: &OpaqueDeviceShard,
        num_comm: usize,
        comm_labels: &[u32],
    ) -> Result<(Vec<f64>, Vec<f64>, f64)> {
        let sym = downcast_sym(sym_handle)?;
        let m = sym.num_local_nodes;
        let mut internal_w = vec![0.0_f64; num_comm];
        let mut tot_strength = vec![0.0_f64; num_comm];
        if m == 0 || num_comm == 0 {
            return Ok((internal_w, tot_strength, sym.mod_local_total_weight));
        }

        let d = &sym.ctx.device;
        let q = &sym.ctx.queue;
        let pipes = shared_shard_pipelines(&sym.ctx);

        let lbl_buf = storage_u32_buf(d, "sh_mod_lbl", comm_labels);
        let byte_len = (m * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_mod_out", byte_len);

        let params = ShardSymParams {
            num_local_nodes: m as u32,
            start_node: sym.start_node as u32,
            iter: 0,
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_mod_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_mod_bg"),
            layout: &pipes.modularity.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sym.mod_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sym.mod_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sym.mod_weights_f32_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lbl_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_mod_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.modularity);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(m, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let vertex_iw = read_back_f32(d, &stage_buf)?;
        for local_u in 0..m {
            let cu = comm_labels[sym.start_node + local_u] as usize;
            if cu < num_comm {
                tot_strength[cu] += sym.mod_node_strengths[local_u];
                internal_w[cu] += sym.mod_self_loops[local_u] + (vertex_iw[local_u] as f64);
            }
        }
        Ok((internal_w, tot_strength, sym.mod_local_total_weight))
    }

    fn triangles_shard(
        &self,
        dag_handle: &OpaqueDeviceShard,
        global_num_nodes: usize,
        mirror_dag_indptr: &[usize],
        mirror_dag_indices: &[u32],
    ) -> Result<(u64, Vec<(u32, u64)>)> {
        let dag = downcast_dag(dag_handle)?;
        if dag.num_dag_edges == 0 || global_num_nodes == 0 {
            return Ok((0, Vec::new()));
        }

        let d = &dag.ctx.device;
        let q = &dag.ctx.queue;
        let pipes = shared_shard_pipelines(&dag.ctx);

        let mirror_ip_u32: Vec<u32> = mirror_dag_indptr.iter().map(|&p| p as u32).collect();
        let mirror_ip_buf = storage_u32_buf(d, "sh_tri_mip", &mirror_ip_u32);
        let mirror_idx_buf = storage_u32_buf(d, "sh_tri_midx", mirror_dag_indices);

        let counter_words = global_num_nodes * 2 + 2;
        let zero_counters = vec![0_u32; counter_words];
        let counters_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_tri_counters"),
            contents: bytemuck::cast_slice(&zero_counters),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let byte_len = (counter_words * 4) as u64;
        let counters_stage = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sh_tri_counters_st"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let total_base = (global_num_nodes * 2) as u32;
        let params = ShardTriParams {
            num_dag_edges: dag.num_dag_edges as u32,
            start_node: dag.start_node as u32,
            total_base,
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_tri_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_tri_bg"),
            layout: &pipes.triangles.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dag.dag_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dag.dag_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dag.edge_local_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dag.edge_target_slot_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mirror_ip_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mirror_idx_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: counters_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_tri_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.triangles);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(dag.num_dag_edges, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&counters_buf, 0, &counters_stage, 0, byte_len);
        q.submit(Some(enc.finish()));

        let counters = read_back_u32(d, &counters_stage)?;
        let tb = total_base as usize;
        let local_total = (counters[tb] as u64) | ((counters[tb + 1] as u64) << 32);

        let mut non_zero = Vec::new();
        for vid in 0..global_num_nodes {
            let cnt = (counters[vid * 2] as u64) | ((counters[vid * 2 + 1] as u64) << 32);
            if cnt > 0 {
                non_zero.push((vid as u32, cnt));
            }
        }
        Ok((local_total, non_zero))
    }

    fn bipartite_scatter(
        &self,
        bip_handle: &OpaqueDeviceShard,
        cur_x_owned: &[f32],
    ) -> Result<(Vec<f32>, f32)> {
        let bsh = downcast_bip(bip_handle)?;
        let num_entities = bsh.num_entities;
        if num_entities == 0 {
            return Ok((Vec::new(), 0.0));
        }

        let mut dangling_mass = 0.0_f32;
        let mut scaled_x = vec![0.0_f32; bsh.num_nodes];
        for (u, &xu) in cur_x_owned.iter().enumerate().take(bsh.num_nodes) {
            if xu == 0.0 {
                continue;
            }
            let du = bsh.node_weight_sums[u];
            if du <= 0.0 {
                dangling_mass += xu;
            } else {
                scaled_x[u] = xu / du;
            }
        }

        let d = &bsh.ctx.device;
        let q = &bsh.ctx.queue;
        let pipes = shared_shard_pipelines(&bsh.ctx);

        let scaled_buf = storage_f32_buf(d, "sh_bip_scx", &scaled_x);
        let byte_len = (num_entities * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_bip_z", byte_len);

        let params = BipParams {
            count: num_entities as u32,
            restart_bits: 0,
            alpha_bits: 0,
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_bip_sc_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_bip_sc_bg"),
            layout: &pipes.bip_scatter.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bsh.ent_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bsh.ent_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scaled_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bsh.idf_w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_bip_sc_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.bip_scatter);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(num_entities, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let mut entity_z = read_back_f32(d, &stage_buf)?;
        entity_z.truncate(num_entities);
        Ok((entity_z, dangling_mass))
    }

    fn bipartite_gather(
        &self,
        bip_handle: &OpaqueDeviceShard,
        restart_coeff: f32,
        alpha: f32,
        cur_x_owned: &[f32],
        z_scaled: &[f32],
    ) -> Result<(Vec<f32>, f32)> {
        let bsh = downcast_bip(bip_handle)?;
        let m = bsh.num_nodes;
        if m == 0 {
            return Ok((Vec::new(), 0.0));
        }

        let d = &bsh.ctx.device;
        let q = &bsh.ctx.queue;
        let pipes = shared_shard_pipelines(&bsh.ctx);

        let z_buf = storage_f32_buf(d, "sh_bip_zs", z_scaled);
        let byte_len = (m * 4) as u64;
        let (out_buf, stage_buf) = rw_out_buf(d, "sh_bip_nx", byte_len);

        let params = BipParams {
            count: m as u32,
            restart_bits: restart_coeff.to_bits(),
            alpha_bits: alpha.to_bits(),
            _pad: 0,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh_bip_ga_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sh_bip_ga_bg"),
            layout: &pipes.bip_gather.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bsh.node_indptr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bsh.node_entities_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bsh.seed_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: z_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sh_bip_ga_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipes.bip_gather);
            pass.set_bind_group(0, &bg, &[]);
            let (dx, dy) = dispatch_threads_2d(m, 64);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, byte_len);
        q.submit(Some(enc.finish()));

        let mut next_x = read_back_f32(d, &stage_buf)?;
        next_x.truncate(m);
        let diff_sum: f32 = next_x
            .iter()
            .zip(cur_x_owned.iter())
            .map(|(&nx, &cx)| (nx - cx).abs())
            .sum();
        Ok((next_x, diff_sum))
    }

    fn propagate_step(
        &self,
        handle: &OpaqueDeviceShard,
        spec: &PropagateSpec,
        iter: u32,
        global_states: &[f32],
        global_out_degs: &[u32],
        global_in_degs: &[u32],
        global_out_wsums: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        if let Some(sh) = handle.downcast_ref::<GpuPartitionShard>() {
            let (adj_buf, w_buf, num_edges, hub_count) = match spec.direction {
                PropagateDirection::OutToIn => (
                    &sh.prop_in_adj_buf,
                    &sh.in_raw_w_buf,
                    sh.num_in_edges,
                    sh.in_hub_count,
                ),
                PropagateDirection::InToOut => (
                    &sh.prop_out_adj_buf,
                    &sh.out_weights_buf,
                    sh.num_out_edges,
                    sh.out_hub_count,
                ),
                PropagateDirection::Undirected => {
                    return Err(Error::Internal(
                        "Undirected propagate_step requires GpuSymShard handle".into(),
                    ));
                }
            };
            return propagate_shard_step_gpu_wgpu(
                &sh.ctx.device,
                &sh.ctx.queue,
                sh.global_num_nodes,
                sh.start_node,
                sh.num_local_nodes,
                num_edges,
                hub_count,
                adj_buf,
                w_buf,
                spec,
                iter,
                global_states,
                global_out_degs,
                global_in_degs,
                global_out_wsums,
            );
        }
        let sym = downcast_sym(handle)?;
        propagate_shard_step_gpu_wgpu(
            &sym.ctx.device,
            &sym.ctx.queue,
            global_out_degs.len(),
            sym.start_node,
            sym.num_local_nodes,
            sym.num_sym_edges,
            sym.sym_hub_count,
            &sym.prop_sym_adj_buf,
            &sym.sym_weights_buf,
            spec,
            iter,
            global_states,
            global_out_degs,
            global_in_degs,
            global_out_wsums,
        )
    }
}

/// Explicit NVIDIA GPU worker shard executor (`"cuda"`): verifies live NVIDIA CUDA device presence
/// before dispatching physical GPU compute shaders.
#[derive(Debug, Default)]
pub struct CudaShardComputePlugin;

impl ShardComputePlugin for CudaShardComputePlugin {
    fn name(&self) -> &str {
        "cuda"
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        shared_cuda_context().map_err(|e| e.to_string())?;
        shared_wgpu_context().map(|_| ()).map_err(|e| e.to_string())
    }

    fn upload_partition_shard(&self, shard: &PartitionShardView<'_>) -> Result<OpaqueDeviceShard> {
        WgpuShardComputePlugin.upload_partition_shard(shard)
    }

    fn upload_sym_shard(&self, sym: &SymShardView<'_>) -> Result<OpaqueDeviceShard> {
        WgpuShardComputePlugin.upload_sym_shard(sym)
    }

    fn upload_dag_shard(&self, dag: &DagShardView<'_>) -> Result<OpaqueDeviceShard> {
        WgpuShardComputePlugin.upload_dag_shard(dag)
    }

    fn upload_bipartite_shard(&self, bsh: &BipartiteShardView<'_>) -> Result<OpaqueDeviceShard> {
        WgpuShardComputePlugin.upload_bipartite_shard(bsh)
    }

    fn pull_step(
        &self,
        handle: &OpaqueDeviceShard,
        mode: ShardPullMode,
        alpha: f32,
        beta_base: f32,
        owned_values: &[f32],
        mirror_values: &[f32],
        owned_teleport: Option<&[f32]>,
    ) -> Result<ShardPullOutput> {
        WgpuShardComputePlugin.pull_step(
            handle,
            mode,
            alpha,
            beta_base,
            owned_values,
            mirror_values,
            owned_teleport,
        )
    }

    fn forward_spmv_step(
        &self,
        handle: &OpaqueDeviceShard,
        auth_vec: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        WgpuShardComputePlugin.forward_spmv_step(handle, auth_vec)
    }

    fn degree_shard(
        &self,
        handle: &OpaqueDeviceShard,
        weighted: bool,
        global_n: usize,
    ) -> Result<Vec<f32>> {
        WgpuShardComputePlugin.degree_shard(handle, weighted, global_n)
    }

    fn wcc_relax(
        &self,
        handle: &OpaqueDeviceShard,
        global_labels: &[u32],
    ) -> Result<Vec<(u32, u32)>> {
        WgpuShardComputePlugin.wcc_relax(handle, global_labels)
    }

    fn bfs_expand(
        &self,
        handle: &OpaqueDeviceShard,
        cur_depth: u32,
        owned_frontier: &[u32],
    ) -> Result<Vec<u32>> {
        WgpuShardComputePlugin.bfs_expand(handle, cur_depth, owned_frontier)
    }

    fn sssp_relax(
        &self,
        handle: &OpaqueDeviceShard,
        active_owned: &[(u32, f32)],
    ) -> Result<Vec<(u32, f32)>> {
        WgpuShardComputePlugin.sssp_relax(handle, active_owned)
    }

    fn kcore_hindex_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        global_core: &[u32],
    ) -> Result<(Vec<u32>, u64)> {
        WgpuShardComputePlugin.kcore_hindex_step(sym_handle, global_core)
    }

    fn lpa_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        iter: u32,
        cur_labels: &[u32],
    ) -> Result<(Vec<u32>, u64)> {
        WgpuShardComputePlugin.lpa_step(sym_handle, iter, cur_labels)
    }

    fn modularity_shard(
        &self,
        sym_handle: &OpaqueDeviceShard,
        num_comm: usize,
        comm_labels: &[u32],
    ) -> Result<(Vec<f64>, Vec<f64>, f64)> {
        WgpuShardComputePlugin.modularity_shard(sym_handle, num_comm, comm_labels)
    }

    fn triangles_shard(
        &self,
        dag_handle: &OpaqueDeviceShard,
        global_num_nodes: usize,
        mirror_dag_indptr: &[usize],
        mirror_dag_indices: &[u32],
    ) -> Result<(u64, Vec<(u32, u64)>)> {
        WgpuShardComputePlugin.triangles_shard(
            dag_handle,
            global_num_nodes,
            mirror_dag_indptr,
            mirror_dag_indices,
        )
    }

    fn bipartite_scatter(
        &self,
        bip_handle: &OpaqueDeviceShard,
        cur_x_owned: &[f32],
    ) -> Result<(Vec<f32>, f32)> {
        WgpuShardComputePlugin.bipartite_scatter(bip_handle, cur_x_owned)
    }

    fn bipartite_gather(
        &self,
        bip_handle: &OpaqueDeviceShard,
        restart_coeff: f32,
        alpha: f32,
        cur_x_owned: &[f32],
        z_scaled: &[f32],
    ) -> Result<(Vec<f32>, f32)> {
        WgpuShardComputePlugin.bipartite_gather(
            bip_handle,
            restart_coeff,
            alpha,
            cur_x_owned,
            z_scaled,
        )
    }

    fn propagate_step(
        &self,
        handle: &OpaqueDeviceShard,
        spec: &PropagateSpec,
        iter: u32,
        global_states: &[f32],
        global_out_degs: &[u32],
        global_in_degs: &[u32],
        global_out_wsums: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        WgpuShardComputePlugin.propagate_step(
            handle,
            spec,
            iter,
            global_states,
            global_out_degs,
            global_in_degs,
            global_out_wsums,
        )
    }
}
