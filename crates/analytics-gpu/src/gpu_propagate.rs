//! Runtime WGSL transpilation and cached compute pipelines for programmable message passing /
//! generalized semirings ([`PropagateSpec`], `AnalyticsOp::Propagate`) across:
//! - Single-GPU `InMemory` graphs (with 64-thread cooperative workgroups for power-law super-hubs)
//! - Single-GPU `DiskScanned` Out-of-Core Ping-Pong chunk streaming
//! - Distributed GPU workers (`ShardComputePlugin::propagate_step`)
//!
//! Every generated WGSL compute shader binds **at most 7 StorageBuffers**, strictly respecting
//! WebGPU's `max_storage_buffers_per_shader_stage = 8` hardware ceiling across Vulkan, DX12, and Metal.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use tg_backend::{
    CompiledExpr, EdgeFeatureTable, NodeFeatureTable, PackedGpuNodeColumns, PropagateDirection,
    PropagateReduceOp, PropagateResult, PropagateSpec, WGSL_KERNEL_PREAMBLE, WgslTargetKind,
    emit_wgsl_expr_block,
};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};
use tg_kernels_gpu::gpu_wgpu::shared_wgpu_context;
use wgpu::util::DeviceExt;

use crate::gpu_analytics::{
    HUB_DEGREE_THRESHOLD, dispatch_threads_2d, dispatch_workgroups_2d, read_back_f32,
};

struct PropagatePipelines {
    regular: wgpu::ComputePipeline,
    hub: wgpu::ComputePipeline,
}

struct OocOutToInPipelines {
    edge_eval: wgpu::ComputePipeline,
    vertex_upd: wgpu::ComputePipeline,
}

static PROPAGATE_CACHE: OnceLock<Mutex<HashMap<u64, Arc<PropagatePipelines>>>> = OnceLock::new();
static OOC_OUT_CACHE: OnceLock<Mutex<HashMap<u64, Arc<OocOutToInPipelines>>>> = OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PropagateGpuParams {
    pub num_nodes: u32,
    pub start_node: u32,
    pub num_local_nodes: u32,
    pub num_edges: u32,
    pub channels: u32,
    pub iter: u32,
    pub deg_offset: u32,
    pub vec_offset: u32,
    pub vec_dim: u32,
    pub edge_ts_offset: u32,
    pub hub_count: u32,
    pub split_hubs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OocChunkEdgeParams {
    num_nodes: u32,
    num_edges: u32,
    channels: u32,
    iter: u32,
    deg_offset: u32,
    vec_offset: u32,
    vec_dim: u32,
    edge_ts_offset: u32,
}

#[inline]
fn state_l1_diff(a: f32, b: f32) -> f64 {
    if a.to_bits() == b.to_bits() {
        return 0.0;
    }
    let d = (a as f64) - (b as f64);
    if d.is_nan() { 0.0 } else { d.abs() }
}

fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn wgsl_reduce_fns(op: PropagateReduceOp) -> (&'static str, &'static str, &'static str) {
    let norm_fn = match op {
        PropagateReduceOp::NoisyOr => {
            "fn tg_norm_msg(m: f32) -> f32 { return clamp(m, 0.0, 1.0); }"
        }
        _ => "fn tg_norm_msg(m: f32) -> f32 { return m; }",
    };
    let combine_fn = match op {
        PropagateReduceOp::Sum | PropagateReduceOp::Mean => {
            "fn tg_reduce_combine(a: f32, b: f32) -> f32 { return a + b; }"
        }
        PropagateReduceOp::Max => {
            "fn tg_reduce_combine(a: f32, b: f32) -> f32 { return max(a, b); }"
        }
        PropagateReduceOp::Min => {
            "fn tg_reduce_combine(a: f32, b: f32) -> f32 { return min(a, b); }"
        }
        PropagateReduceOp::Prod => "fn tg_reduce_combine(a: f32, b: f32) -> f32 { return a * b; }",
        PropagateReduceOp::NoisyOr => {
            "fn tg_reduce_combine(a: f32, b: f32) -> f32 { return a + b - a * b; }"
        }
    };
    let finalize_fn = match op {
        PropagateReduceOp::Mean => {
            "fn tg_finalize_agg(acc: f32, cnt: u32) -> f32 { return select(0.0, acc / f32(cnt), cnt > 0u); }"
        }
        _ => "fn tg_finalize_agg(acc: f32, cnt: u32) -> f32 { return select(0.0, acc, cnt > 0u); }",
    };
    (norm_fn, combine_fn, finalize_fn)
}

fn build_propagate_wgsl_pair(
    spec: &PropagateSpec,
    nodes: Option<&NodeFeatureTable>,
    edges: &EdgeFeatureTable,
) -> Result<(String, String)> {
    // Validate expressions once via bytecode compiler for consistent error messages:
    if let Some(ref a) = spec.active_expr {
        let _ = CompiledExpr::compile(a, nodes, Some(edges))?;
    }
    let _ = CompiledExpr::compile(&spec.message_expr, nodes, Some(edges))?;
    let _ = CompiledExpr::compile(&spec.update_expr, nodes, Some(edges))?;

    let active_check = if let Some(ref a) = spec.active_expr {
        let mut s = emit_wgsl_expr_block(
            a,
            WgslTargetKind::PropagateMessage,
            nodes,
            Some(edges),
            "act_v",
        )?;
        s.push_str("            if (act_v == 0.0) { continue; }\n");
        s
    } else {
        String::new()
    };
    let msg_block = emit_wgsl_expr_block(
        &spec.message_expr,
        WgslTargetKind::PropagateMessage,
        nodes,
        Some(edges),
        "raw_msg",
    )?;
    let upd_block = emit_wgsl_expr_block(
        &spec.update_expr,
        WgslTargetKind::PropagateUpdate,
        nodes,
        Some(edges),
        "upd_val",
    )?;
    let (norm_fn, combine_fn, finalize_fn) = wgsl_reduce_fns(spec.reduce_op);

    let header = format!(
        r#"
struct Params {{
    num_nodes: u32,
    start_node: u32,
    num_local_nodes: u32,
    num_edges: u32,
    channels: u32,
    iter: u32,
    deg_offset: u32,
    vec_offset: u32,
    vec_dim: u32,
    edge_ts_offset: u32,
    hub_count: u32,
    split_hubs: u32,
}};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> adj_u32: array<u32>;
@group(0) @binding(2) var<storage, read> edge_f32_cols: array<f32>;
@group(0) @binding(3) var<storage, read> node_f32_cols: array<f32>;
@group(0) @binding(4) var<storage, read> node_i64_cols: array<u32>;
@group(0) @binding(5) var<storage, read> cur_states: array<f32>;
@group(0) @binding(6) var<storage, read> init_states: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_states: array<f32>;

{WGSL_KERNEL_PREAMBLE}
{norm_fn}
{combine_fn}
{finalize_fn}
"#
    );

    let regular = format!(
        r#"{header}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let local_v = gid.y * (65535u * 64u) + gid.x;
    if (local_v >= params.num_local_nodes) {{
        return;
    }}
    let s = adj_u32[local_v];
    let e = adj_u32[local_v + 1u];
    if (params.split_hubs != 0u && (e - s) >= 64u) {{
        return;
    }}
    let v_gid = params.start_node + local_v;
    let v_state_idx = v_gid;
    let v_init_idx = v_gid;
    let nbr_base = params.num_local_nodes + 1u;

    for (var cur_ch: u32 = 0u; cur_ch < params.channels; cur_ch = cur_ch + 1u) {{
        var acc: f32 = 0.0;
        var active_cnt: u32 = 0u;
        for (var edge_pos: u32 = s; edge_pos < e; edge_pos = edge_pos + 1u) {{
            let u_gid = adj_u32[nbr_base + edge_pos];
            let u_state_idx = u_gid;
            let edge_w = edge_f32_cols[edge_pos];
            var tg_loc: array<f32, 16>;
{active_check}{msg_block}            let nm = tg_norm_msg(raw_msg);
            if (active_cnt == 0u) {{
                acc = nm;
            }} else {{
                acc = tg_reduce_combine(acc, nm);
            }}
            active_cnt = active_cnt + 1u;
        }}
        let has_msg_f32 = select(0.0, 1.0, active_cnt > 0u);
        let agg_val = tg_finalize_agg(acc, active_cnt);
        {{
            let u_gid = v_gid;
            let u_state_idx = v_gid;
            let edge_pos: u32 = 0u;
            let edge_w: f32 = 0.0;
            var tg_loc: array<f32, 16>;
{upd_block}            out_states[local_v * params.channels + cur_ch] = upd_val;
        }}
    }}
}}
"#
    );

    let hub = format!(
        r#"{header}
var<workgroup> wg_acc: array<f32, 64>;
var<workgroup> wg_cnt: array<u32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>
) {{
    let hub_idx = wg_id.y * 65535u + wg_id.x;
    let lid = lid_vec.x;
    let nbr_base = params.num_local_nodes + 1u;
    let hub_base = nbr_base + params.num_edges;
    var local_v: u32 = 0u;
    var s: u32 = 0u;
    var e: u32 = 0u;
    if (hub_idx < params.hub_count) {{
        local_v = adj_u32[hub_base + hub_idx];
        s = adj_u32[local_v];
        e = adj_u32[local_v + 1u];
    }}
    let v_gid = params.start_node + local_v;
    let v_state_idx = v_gid;
    let v_init_idx = v_gid;

    for (var cur_ch: u32 = 0u; cur_ch < params.channels; cur_ch = cur_ch + 1u) {{
        var lane_acc: f32 = 0.0;
        var lane_cnt: u32 = 0u;
        if (hub_idx < params.hub_count) {{
            for (var edge_pos: u32 = s + lid; edge_pos < e; edge_pos = edge_pos + 64u) {{
                let u_gid = adj_u32[nbr_base + edge_pos];
                let u_state_idx = u_gid;
                let edge_w = edge_f32_cols[edge_pos];
                var tg_loc: array<f32, 16>;
{active_check}{msg_block}                let nm = tg_norm_msg(raw_msg);
                if (lane_cnt == 0u) {{
                    lane_acc = nm;
                }} else {{
                    lane_acc = tg_reduce_combine(lane_acc, nm);
                }}
                lane_cnt = lane_cnt + 1u;
            }}
        }}
        wg_acc[lid] = lane_acc;
        wg_cnt[lid] = lane_cnt;
        workgroupBarrier();

        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {{
            if (lid < stride) {{
                let r_cnt = wg_cnt[lid + stride];
                if (r_cnt > 0u) {{
                    if (wg_cnt[lid] == 0u) {{
                        wg_acc[lid] = wg_acc[lid + stride];
                    }} else {{
                        wg_acc[lid] = tg_reduce_combine(wg_acc[lid], wg_acc[lid + stride]);
                    }}
                    wg_cnt[lid] = wg_cnt[lid] + r_cnt;
                }}
            }}
            workgroupBarrier();
        }}

        if (hub_idx < params.hub_count && lid == 0u) {{
            let total_cnt = wg_cnt[0];
            let has_msg_f32 = select(0.0, 1.0, total_cnt > 0u);
            let agg_val = tg_finalize_agg(wg_acc[0], total_cnt);
            let u_gid = v_gid;
            let u_state_idx = v_gid;
            let edge_pos: u32 = 0u;
            let edge_w: f32 = 0.0;
            var tg_loc: array<f32, 16>;
{upd_block}            out_states[local_v * params.channels + cur_ch] = upd_val;
        }}
        workgroupBarrier();
    }}
}}
"#
    );

    Ok((regular, hub))
}

fn create_fixed_compute_layout(
    device: &wgpu::Device,
    label: &str,
    num_read_storage: u32,
) -> wgpu::PipelineLayout {
    let mut entries = Vec::with_capacity((num_read_storage + 2) as usize);
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    for b in 1..=num_read_storage {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: num_read_storage + 1,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    })
}

fn compile_checked_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    num_read_storage: u32,
) -> Result<wgpu::ComputePipeline> {
    let pl = create_fixed_compute_layout(device, label, num_read_storage);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(Error::Internal(format!(
            "WGSL propagate shader validation failed ({label}): {err}"
        )));
    }
    Ok(pipeline)
}

fn get_or_compile_propagate_pipelines(
    device: &wgpu::Device,
    spec: &PropagateSpec,
    nodes: Option<&NodeFeatureTable>,
    edges: &EdgeFeatureTable,
) -> Result<Arc<PropagatePipelines>> {
    let (reg_src, hub_src) = build_propagate_wgsl_pair(spec, nodes, edges)?;
    let key = fnv1a_64(&reg_src) ^ fnv1a_64(&hub_src).rotate_left(17);
    let cache = PROPAGATE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(p) = guard.get(&key)
    {
        return Ok(Arc::clone(p));
    }

    let regular = compile_checked_pipeline(device, "tg_propagate_regular", &reg_src, 6)?;
    let hub = compile_checked_pipeline(device, "tg_propagate_hub", &hub_src, 6)?;
    let pair = Arc::new(PropagatePipelines { regular, hub });
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&pair));
    }
    Ok(pair)
}

#[allow(clippy::too_many_arguments)]
fn run_propagate_step_on_buffers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipelines: &PropagatePipelines,
    params: &PropagateGpuParams,
    adj_buf: &wgpu::Buffer,
    edge_f32_buf: &wgpu::Buffer,
    node_f32_buf: &wgpu::Buffer,
    node_i64_buf: &wgpu::Buffer,
    cur_state_buf: &wgpu::Buffer,
    init_state_buf: &wgpu::Buffer,
    out_state_buf: &wgpu::Buffer,
    stage_buf: &wgpu::Buffer,
    out_bytes: u64,
) -> Result<Vec<f32>> {
    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_params"),
        contents: bytemuck::bytes_of(params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_entries = || {
        [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: adj_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: edge_f32_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: node_f32_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: node_i64_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: cur_state_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: init_state_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: out_state_buf.as_entire_binding(),
            },
        ]
    };

    let bg_reg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("prop_bg_reg"),
        layout: &pipelines.regular.get_bind_group_layout(0),
        entries: &mk_entries(),
    });
    let bg_hub = (params.split_hubs != 0 && params.hub_count > 0).then(|| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop_bg_hub"),
            layout: &pipelines.hub.get_bind_group_layout(0),
            entries: &mk_entries(),
        })
    });

    let (dx, dy) = dispatch_threads_2d(params.num_local_nodes as usize, 64);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("prop_step_enc"),
    });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("prop_step_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipelines.regular);
        cpass.set_bind_group(0, &bg_reg, &[]);
        cpass.dispatch_workgroups(dx, dy, 1);

        if let Some(ref bgh) = bg_hub {
            let (hx, hy) = dispatch_workgroups_2d(params.hub_count);
            cpass.set_pipeline(&pipelines.hub);
            cpass.set_bind_group(0, bgh, &[]);
            cpass.dispatch_workgroups(hx, hy, 1);
        }
    }
    enc.copy_buffer_to_buffer(out_state_buf, 0, stage_buf, 0, out_bytes);
    queue.submit(Some(enc.finish()));

    read_back_f32(device, stage_buf)
}

/// Build packed `[indptr (rows + 1), nbr_gids (edges), hub_local_vids (hubs)]` buffer words.
pub(crate) fn pack_adj_and_hubs(indptr_u32: &[u32], nbr_gids: &[u32]) -> (Vec<u32>, u32) {
    let rows = indptr_u32.len().saturating_sub(1);
    let mut hubs = Vec::new();
    for v in 0..rows {
        if indptr_u32[v + 1] - indptr_u32[v] >= HUB_DEGREE_THRESHOLD {
            hubs.push(v as u32);
        }
    }
    let hub_count = hubs.len() as u32;
    let mut adj = Vec::with_capacity(indptr_u32.len() + nbr_gids.len() + hubs.len());
    adj.extend_from_slice(indptr_u32);
    adj.extend_from_slice(nbr_gids);
    adj.extend_from_slice(&hubs);
    if adj.is_empty() {
        adj.push(0);
    }
    (adj, hub_count)
}

/// Single-GPU `InMemory` execution of [`PropagateSpec`] (`*_gpu_wgpu`).
pub fn propagate_in_memory_gpu_wgpu(
    csr: &CsrGraph,
    spec: &PropagateSpec,
) -> Result<PropagateResult> {
    let n = csr.num_nodes;
    let channels = spec.channels.max(1);
    if n == 0 {
        return Ok(PropagateResult {
            states: Vec::new(),
            channels,
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    if spec.init_state.len() != n * channels {
        return Err(Error::InvalidArgument(format!(
            "PropagateSpec init_state length {} != num_nodes ({}) * channels ({})",
            spec.init_state.len(),
            n,
            channels
        )));
    }

    let mut owned_nodes = spec.node_features.clone();
    if let Some(ref mut nt) = owned_nodes {
        if nt.num_nodes != n {
            return Err(Error::InvalidArgument(format!(
                "PropagateSpec node_features num_nodes {} != graph num_nodes {}",
                nt.num_nodes, n
            )));
        }
        nt.ensure_derived_caches()?;
    }
    let nodes_ref = owned_nodes.as_ref();

    let undir_holder = if spec.direction == PropagateDirection::Undirected && csr.directed {
        Some(csr.to_undirected()?)
    } else {
        None
    };
    let work_csr = undir_holder.as_ref().unwrap_or(csr);
    let m = work_csr.num_edges();

    let raw_edge_table = EdgeFeatureTable::from_arrow_and_timestamps(
        m,
        work_csr.timestamps_ms.as_deref(),
        work_csr.edge_properties.as_ref(),
    )?;

    let csc = work_csr.incoming_csc();
    let out_degs = &work_csr.degrees;
    let in_degs = &csc.in_degrees;
    let mut out_wsums = vec![0.0_f32; n];
    for u in 0..n {
        let s = work_csr.indptr[u] as usize;
        let e = work_csr.indptr[u + 1] as usize;
        out_wsums[u] = work_csr.weights[s..e].iter().copied().sum();
    }

    // Build pull-oriented topology + aligned edge weights/columns/timestamps:
    let (adj_words, hub_count, edge_f32_flat, reordered_ts): (
        Vec<u32>,
        u32,
        Vec<f32>,
        Option<Vec<i64>>,
    ) = match spec.direction {
        PropagateDirection::OutToIn => {
            let ip_u32: Vec<u32> = csc.indptr.iter().map(|&p| p as u32).collect();
            let (adj, hc) = pack_adj_and_hubs(&ip_u32, &csc.srcs);
            let num_extra = raw_edge_table.f32_cols.len();
            let mut e_f32 = Vec::with_capacity(((1 + num_extra) * m).max(1));
            for &eid in &csc.edge_ids {
                e_f32.push(work_csr.weights[eid]);
            }
            for (_, col) in &raw_edge_table.f32_cols {
                for &eid in &csc.edge_ids {
                    e_f32.push(col[eid]);
                }
            }
            if e_f32.is_empty() {
                e_f32.push(0.0);
            }
            let ts_opt = raw_edge_table.timestamps_ms.as_ref().map(|ts| {
                csc.edge_ids
                    .iter()
                    .map(|&eid| ts[eid])
                    .collect::<Vec<i64>>()
            });
            (adj, hc, e_f32, ts_opt)
        }
        PropagateDirection::InToOut | PropagateDirection::Undirected => {
            let ip_u32: Vec<u32> = work_csr.indptr.iter().map(|&p| p as u32).collect();
            let (adj, hc) = pack_adj_and_hubs(&ip_u32, &work_csr.indices);
            let num_extra = raw_edge_table.f32_cols.len();
            let mut e_f32 = Vec::with_capacity(((1 + num_extra) * m).max(1));
            e_f32.extend_from_slice(&work_csr.weights);
            for (_, col) in &raw_edge_table.f32_cols {
                e_f32.extend_from_slice(col);
            }
            if e_f32.is_empty() {
                e_f32.push(0.0);
            }
            (adj, hc, e_f32, raw_edge_table.timestamps_ms.clone())
        }
    };

    let packed_nodes = PackedGpuNodeColumns::pack(
        nodes_ref,
        n,
        Some((out_degs, in_degs, &out_wsums)),
        reordered_ts.as_deref(),
    );

    let ctx = shared_wgpu_context()?;
    let pipelines =
        get_or_compile_propagate_pipelines(&ctx.device, spec, nodes_ref, &raw_edge_table)?;
    let d = &ctx.device;
    let q = &ctx.queue;

    let adj_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_adj"),
        contents: bytemuck::cast_slice(&adj_words),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let edge_f32_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_edge_f32"),
        contents: bytemuck::cast_slice(&edge_f32_flat),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let node_f32_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_node_f32"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let node_i64_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_node_i64"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_i64_u32x2),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let init_state_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_init_state"),
        contents: bytemuck::cast_slice(&spec.init_state),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let state_bytes = ((n * channels * std::mem::size_of::<f32>()) as u64).max(4);
    let cur_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_cur_state"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_out_state"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_stage"),
        size: state_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut cur_states = spec.init_state.clone();
    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..spec.max_iters.max(1) {
        q.write_buffer(&cur_state_buf, 0, bytemuck::cast_slice(&cur_states));
        let params = PropagateGpuParams {
            num_nodes: n as u32,
            start_node: 0,
            num_local_nodes: n as u32,
            num_edges: m as u32,
            channels: channels as u32,
            iter,
            deg_offset: packed_nodes.deg_offset,
            vec_offset: packed_nodes.vec_offset,
            vec_dim: packed_nodes.vec_dim,
            edge_ts_offset: packed_nodes.edge_ts_offset,
            hub_count,
            split_hubs: u32::from(hub_count > 0),
        };
        let next_states = run_propagate_step_on_buffers(
            d,
            q,
            &pipelines,
            &params,
            &adj_buf,
            &edge_f32_buf,
            &node_f32_buf,
            &node_i64_buf,
            &cur_state_buf,
            &init_state_buf,
            &out_state_buf,
            &stage_buf,
            state_bytes,
        )?;

        let diff_sum: f64 = next_states
            .iter()
            .zip(cur_states.iter())
            .map(|(&a, &b)| state_l1_diff(a, b))
            .sum();
        residual = diff_sum as f32;
        cur_states = next_states;
        executed_iters = iter + 1;
        if residual <= spec.tol_l1 {
            break;
        }
    }

    Ok(PropagateResult {
        states: cur_states,
        channels,
        iterations: executed_iters,
        residual_l1: residual,
    })
}

fn get_or_compile_ooc_out_pipelines(
    device: &wgpu::Device,
    spec: &PropagateSpec,
    nodes: Option<&NodeFeatureTable>,
) -> Result<Arc<OocOutToInPipelines>> {
    let empty_edges = EdgeFeatureTable::default();
    if let Some(ref a) = spec.active_expr {
        let _ = CompiledExpr::compile(a, nodes, Some(&empty_edges))?;
    }
    let _ = CompiledExpr::compile(&spec.message_expr, nodes, Some(&empty_edges))?;
    let _ = CompiledExpr::compile(&spec.update_expr, nodes, Some(&empty_edges))?;

    let active_check = if let Some(ref a) = spec.active_expr {
        let mut s = emit_wgsl_expr_block(
            a,
            WgslTargetKind::PropagateMessage,
            nodes,
            Some(&empty_edges),
            "act_v",
        )?;
        s.push_str("        if (act_v == 0.0) { out_edge_res[out_idx] = 0.0; out_edge_res[out_idx + 1u] = 0.0; continue; }\n");
        s
    } else {
        String::new()
    };
    let msg_block = emit_wgsl_expr_block(
        &spec.message_expr,
        WgslTargetKind::PropagateMessage,
        nodes,
        Some(&empty_edges),
        "raw_msg",
    )?;
    let upd_block = emit_wgsl_expr_block(
        &spec.update_expr,
        WgslTargetKind::PropagateUpdate,
        nodes,
        Some(&empty_edges),
        "upd_val",
    )?;

    // 6 StorageBuffers (`edge_pairs_u32`, `edge_f32_cols`, `node_f32_cols`, `node_i64_cols`, `cur_states`, `out_edge_res`):
    let edge_wgsl = format!(
        r#"
struct Params {{
    num_nodes: u32,
    num_edges: u32,
    channels: u32,
    iter: u32,
    deg_offset: u32,
    vec_offset: u32,
    vec_dim: u32,
    edge_ts_offset: u32,
}};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> edge_pairs_u32: array<u32>;
@group(0) @binding(2) var<storage, read> edge_f32_cols: array<f32>;
@group(0) @binding(3) var<storage, read> node_f32_cols: array<f32>;
@group(0) @binding(4) var<storage, read> node_i64_cols: array<u32>;
@group(0) @binding(5) var<storage, read> cur_states: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_edge_res: array<f32>;

{WGSL_KERNEL_PREAMBLE}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let edge_pos = gid.y * (65535u * 64u) + gid.x;
    if (edge_pos >= params.num_edges) {{
        return;
    }}
    let u_gid = edge_pairs_u32[edge_pos * 2u];
    let v_gid = edge_pairs_u32[edge_pos * 2u + 1u];
    let u_state_idx = u_gid;
    let v_state_idx = v_gid;
    let edge_w = edge_f32_cols[edge_pos];

    for (var cur_ch: u32 = 0u; cur_ch < params.channels; cur_ch = cur_ch + 1u) {{
        let out_idx = (edge_pos * params.channels + cur_ch) * 2u;
        var tg_loc: array<f32, 16>;
{active_check}{msg_block}        out_edge_res[out_idx] = 1.0;
        out_edge_res[out_idx + 1u] = raw_msg;
    }}
}}
"#
    );

    // 6 StorageBuffers (`agg_and_has`, `node_f32_cols`, `node_i64_cols`, `cur_states`, `init_states`, `out_states`):
    let upd_wgsl = format!(
        r#"
struct Params {{
    num_nodes: u32,
    num_edges: u32,
    channels: u32,
    iter: u32,
    deg_offset: u32,
    vec_offset: u32,
    vec_dim: u32,
    edge_ts_offset: u32,
}};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> agg_and_has: array<f32>;
@group(0) @binding(2) var<storage, read> node_f32_cols: array<f32>;
@group(0) @binding(3) var<storage, read> node_i64_cols: array<u32>;
@group(0) @binding(4) var<storage, read> cur_states: array<f32>;
@group(0) @binding(5) var<storage, read> init_states: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_states: array<f32>;

{WGSL_KERNEL_PREAMBLE}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let v_gid = gid.y * (65535u * 64u) + gid.x;
    if (v_gid >= params.num_nodes) {{
        return;
    }}
    let u_gid = v_gid;
    let u_state_idx = v_gid;
    let v_state_idx = v_gid;
    let v_init_idx = v_gid;
    let edge_pos: u32 = 0u;
    let edge_w: f32 = 0.0;

    for (var cur_ch: u32 = 0u; cur_ch < params.channels; cur_ch = cur_ch + 1u) {{
        let slot = (v_gid * params.channels + cur_ch) * 2u;
        let has_msg_f32 = agg_and_has[slot];
        let agg_val = agg_and_has[slot + 1u];
        var tg_loc: array<f32, 16>;
{upd_block}        out_states[v_gid * params.channels + cur_ch] = upd_val;
    }}
}}
"#
    );

    let key = fnv1a_64(&edge_wgsl) ^ fnv1a_64(&upd_wgsl).rotate_left(19);
    let cache = OOC_OUT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(p) = guard.get(&key)
    {
        return Ok(Arc::clone(p));
    }

    let edge_eval = compile_checked_pipeline(device, "tg_prop_ooc_edge", &edge_wgsl, 5)?;
    let vertex_upd = compile_checked_pipeline(device, "tg_prop_ooc_upd", &upd_wgsl, 5)?;
    let pair = Arc::new(OocOutToInPipelines {
        edge_eval,
        vertex_upd,
    });
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&pair));
    }
    Ok(pair)
}

/// Out-of-Core Ping-Pong chunked GPU execution of [`PropagateSpec`] on `DiskScanned` graphs.
pub fn propagate_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    spec: &PropagateSpec,
) -> Result<PropagateResult> {
    let n = catalog.num_nodes;
    let channels = spec.channels.max(1);
    if n == 0 {
        return Ok(PropagateResult {
            states: Vec::new(),
            channels,
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    if spec.init_state.len() != n * channels {
        return Err(Error::InvalidArgument(format!(
            "PropagateSpec init_state length {} != num_nodes ({}) * channels ({})",
            spec.init_state.len(),
            n,
            channels
        )));
    }
    if spec.direction == PropagateDirection::Undirected && catalog.directed {
        let mem = catalog.materialize_in_memory()?;
        return propagate_in_memory_gpu_wgpu(&mem, spec);
    }

    let mut owned_nodes = spec.node_features.clone();
    if let Some(ref mut nt) = owned_nodes {
        if nt.num_nodes != n {
            return Err(Error::InvalidArgument(format!(
                "PropagateSpec node_features num_nodes {} != graph num_nodes {}",
                nt.num_nodes, n
            )));
        }
        nt.ensure_derived_caches()?;
    }
    let nodes_ref = owned_nodes.as_ref();

    let mut out_degs = vec![0_u32; n];
    let mut in_degs = vec![0_u32; n];
    let mut out_wsums = vec![0.0_f32; n];
    catalog.stream_chunks_ping_pong(|chunk| {
        for local_u in 0..chunk.num_nodes {
            let u = chunk.start_node + local_u;
            let s = chunk.indptr[local_u] as usize;
            let e = chunk.indptr[local_u + 1] as usize;
            out_degs[u] = (e - s) as u32;
            let mut ws = 0.0_f32;
            for pos in s..e {
                in_degs[chunk.indices[pos] as usize] += 1;
                ws += chunk.weights[pos];
            }
            out_wsums[u] = ws;
        }
        Ok(())
    })?;

    let packed_nodes =
        PackedGpuNodeColumns::pack(nodes_ref, n, Some((&out_degs, &in_degs, &out_wsums)), None);
    let ctx = shared_wgpu_context()?;
    let d = &ctx.device;
    let q = &ctx.queue;

    let node_f32_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_ooc_node_f32"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let node_i64_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_ooc_node_i64"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_i64_u32x2),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let init_state_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("prop_ooc_init"),
        contents: bytemuck::cast_slice(&spec.init_state),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let state_bytes = ((n * channels * std::mem::size_of::<f32>()) as u64).max(4);
    let cur_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_ooc_cur"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Case A: `InToOut` or undirected `catalog.directed == false` -> each chunk owns its full pull neighborhood!
    if matches!(
        spec.direction,
        PropagateDirection::InToOut | PropagateDirection::Undirected
    ) {
        let empty_edges = EdgeFeatureTable::default();
        let pipelines = get_or_compile_propagate_pipelines(d, spec, nodes_ref, &empty_edges)?;
        let mut cur_states = spec.init_state.clone();
        let mut next_states = vec![0.0_f32; n * channels];
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 0..spec.max_iters.max(1) {
            q.write_buffer(&cur_state_buf, 0, bytemuck::cast_slice(&cur_states));
            catalog.stream_chunks_ping_pong(|chunk| {
                if chunk.num_nodes == 0 {
                    return Ok(());
                }
                let ip_u32: Vec<u32> = chunk.indptr.iter().map(|&p| p as u32).collect();
                let (adj_words, hub_count) = pack_adj_and_hubs(&ip_u32, &chunk.indices);
                let adj_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("prop_ooc_chunk_adj"),
                    contents: bytemuck::cast_slice(&adj_words),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let w_slice: &[f32] = if chunk.weights.is_empty() {
                    &[0.0]
                } else {
                    &chunk.weights
                };
                let edge_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("prop_ooc_chunk_w"),
                    contents: bytemuck::cast_slice(w_slice),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let chunk_bytes =
                    ((chunk.num_nodes * channels * std::mem::size_of::<f32>()) as u64).max(4);
                let out_buf = d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prop_ooc_chunk_out"),
                    size: chunk_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prop_ooc_chunk_stage"),
                    size: chunk_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let params = PropagateGpuParams {
                    num_nodes: n as u32,
                    start_node: chunk.start_node as u32,
                    num_local_nodes: chunk.num_nodes as u32,
                    num_edges: chunk.indices.len() as u32,
                    channels: channels as u32,
                    iter,
                    deg_offset: packed_nodes.deg_offset,
                    vec_offset: packed_nodes.vec_offset,
                    vec_dim: packed_nodes.vec_dim,
                    edge_ts_offset: packed_nodes.edge_ts_offset,
                    hub_count,
                    split_hubs: u32::from(hub_count > 0),
                };
                let part = run_propagate_step_on_buffers(
                    d,
                    q,
                    &pipelines,
                    &params,
                    &adj_buf,
                    &edge_buf,
                    &node_f32_buf,
                    &node_i64_buf,
                    &cur_state_buf,
                    &init_state_buf,
                    &out_buf,
                    &stage_buf,
                    chunk_bytes,
                )?;
                let dst_s = chunk.start_node * channels;
                next_states[dst_s..(dst_s + chunk.num_nodes * channels)]
                    .copy_from_slice(&part[..(chunk.num_nodes * channels)]);
                Ok(())
            })?;

            let diff_sum: f64 = next_states
                .iter()
                .zip(cur_states.iter())
                .map(|(&a, &b)| state_l1_diff(a, b))
                .sum();
            residual = diff_sum as f32;
            std::mem::swap(&mut cur_states, &mut next_states);
            executed_iters = iter + 1;
            if residual <= spec.tol_l1 {
                break;
            }
        }

        return Ok(PropagateResult {
            states: cur_states,
            channels,
            iterations: executed_iters,
            residual_l1: residual,
        });
    }

    // Case B: Directed `OutToIn` on source-partitioned `DiskGraphCatalog` chunks:
    let ooc_pipes = get_or_compile_ooc_out_pipelines(d, spec, nodes_ref)?;
    let out_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_ooc_out_states"),
        size: state_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_state_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop_ooc_stage_states"),
        size: state_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut cur_states = spec.init_state.clone();
    let mut acc_buf = vec![spec.reduce_op.identity(); n * channels];
    let mut cnt_buf = vec![0_u32; n * channels];
    let mut agg_and_has = vec![0.0_f32; n * channels * 2];
    let mut executed_iters = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..spec.max_iters.max(1) {
        q.write_buffer(&cur_state_buf, 0, bytemuck::cast_slice(&cur_states));
        acc_buf.fill(spec.reduce_op.identity());
        cnt_buf.fill(0);

        catalog.stream_chunks_ping_pong(|chunk| {
            let m_chunk = chunk.indices.len();
            if m_chunk == 0 {
                return Ok(());
            }
            let mut edge_pairs = Vec::with_capacity(m_chunk * 2);
            for local_u in 0..chunk.num_nodes {
                let u_gid = (chunk.start_node + local_u) as u32;
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for &v_gid in &chunk.indices[s..e] {
                    edge_pairs.push(u_gid);
                    edge_pairs.push(v_gid);
                }
            }

            let params = OocChunkEdgeParams {
                num_nodes: n as u32,
                num_edges: m_chunk as u32,
                channels: channels as u32,
                iter,
                deg_offset: packed_nodes.deg_offset,
                vec_offset: packed_nodes.vec_offset,
                vec_dim: packed_nodes.vec_dim,
                edge_ts_offset: packed_nodes.edge_ts_offset,
            };
            let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prop_ooc_ep_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let pairs_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prop_ooc_ep_pairs"),
                contents: bytemuck::cast_slice(&edge_pairs),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let w_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prop_ooc_ep_w"),
                contents: bytemuck::cast_slice(&chunk.weights),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let res_bytes = ((m_chunk * channels * 2 * std::mem::size_of::<f32>()) as u64).max(4);
            let res_buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("prop_ooc_ep_res"),
                size: res_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let stage_res = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("prop_ooc_ep_stage"),
                size: res_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prop_ooc_ep_bg"),
                layout: &ooc_pipes.edge_eval.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pairs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: node_f32_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: node_i64_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cur_state_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: res_buf.as_entire_binding(),
                    },
                ],
            });
            let (dx, dy) = dispatch_threads_2d(m_chunk, 64);
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("prop_ooc_ep_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("prop_ooc_ep_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&ooc_pipes.edge_eval);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(dx, dy, 1);
            }
            enc.copy_buffer_to_buffer(&res_buf, 0, &stage_res, 0, res_bytes);
            q.submit(Some(enc.finish()));

            let edge_out = read_back_f32(d, &stage_res)?;
            for e_idx in 0..m_chunk {
                let v_gid = edge_pairs[e_idx * 2 + 1] as usize;
                for c in 0..channels {
                    let base = (e_idx * channels + c) * 2;
                    if edge_out[base] != 0.0 {
                        let m = edge_out[base + 1];
                        let slot = v_gid * channels + c;
                        acc_buf[slot] = spec.reduce_op.combine(acc_buf[slot], m);
                        cnt_buf[slot] += 1;
                    }
                }
            }
            Ok(())
        })?;

        for slot in 0..(n * channels) {
            let cnt = cnt_buf[slot];
            if cnt == 0 {
                agg_and_has[slot * 2] = 0.0;
                agg_and_has[slot * 2 + 1] = 0.0;
            } else {
                agg_and_has[slot * 2] = 1.0;
                agg_and_has[slot * 2 + 1] = if spec.reduce_op == PropagateReduceOp::Mean {
                    acc_buf[slot] / (cnt as f32)
                } else {
                    acc_buf[slot]
                };
            }
        }

        let upd_params = OocChunkEdgeParams {
            num_nodes: n as u32,
            num_edges: 0,
            channels: channels as u32,
            iter,
            deg_offset: packed_nodes.deg_offset,
            vec_offset: packed_nodes.vec_offset,
            vec_dim: packed_nodes.vec_dim,
            edge_ts_offset: packed_nodes.edge_ts_offset,
        };
        let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prop_ooc_upd_params"),
            contents: bytemuck::bytes_of(&upd_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let agg_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prop_ooc_agg"),
            contents: bytemuck::cast_slice(&agg_and_has),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg_upd = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop_ooc_upd_bg"),
            layout: &ooc_pipes.vertex_upd.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: agg_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: node_f32_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: node_i64_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cur_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: init_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_state_buf.as_entire_binding(),
                },
            ],
        });
        let (ux, uy) = dispatch_threads_2d(n, 64);
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("prop_ooc_upd_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("prop_ooc_upd_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&ooc_pipes.vertex_upd);
            cpass.set_bind_group(0, &bg_upd, &[]);
            cpass.dispatch_workgroups(ux, uy, 1);
        }
        enc.copy_buffer_to_buffer(&out_state_buf, 0, &stage_state_buf, 0, state_bytes);
        q.submit(Some(enc.finish()));

        let next_states = read_back_f32(d, &stage_state_buf)?;
        let diff_sum: f64 = next_states
            .iter()
            .zip(cur_states.iter())
            .map(|(&a, &b)| state_l1_diff(a, b))
            .sum();
        residual = diff_sum as f32;
        cur_states = next_states;
        executed_iters = iter + 1;
        if residual <= spec.tol_l1 {
            break;
        }
    }

    Ok(PropagateResult {
        states: cur_states,
        channels,
        iterations: executed_iters,
        residual_l1: residual,
    })
}

/// Execute one distributed worker `propagate` superstep on a VRAM-resident shard buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn propagate_shard_step_gpu_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    global_num_nodes: usize,
    start_node: usize,
    num_local_nodes: usize,
    num_edges: usize,
    hub_count: u32,
    adj_buf: &wgpu::Buffer,
    edge_w_buf: &wgpu::Buffer,
    spec: &PropagateSpec,
    iter: u32,
    global_states: &[f32],
    global_out_degs: &[u32],
    global_in_degs: &[u32],
    global_out_wsums: &[f32],
) -> Result<(Vec<f32>, f64)> {
    let channels = spec.channels.max(1);
    if num_local_nodes == 0 {
        return Ok((Vec::new(), 0.0));
    }

    let mut owned_nodes = spec.node_features.clone();
    if let Some(ref mut nt) = owned_nodes {
        nt.ensure_derived_caches()?;
    }
    let nodes_ref = owned_nodes.as_ref();
    let empty_edges = EdgeFeatureTable::default();
    let pipelines = get_or_compile_propagate_pipelines(device, spec, nodes_ref, &empty_edges)?;

    let packed_nodes = PackedGpuNodeColumns::pack(
        nodes_ref,
        global_num_nodes,
        Some((global_out_degs, global_in_degs, global_out_wsums)),
        None,
    );

    let node_f32_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_prop_node_f32"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let node_i64_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_prop_node_i64"),
        contents: bytemuck::cast_slice(&packed_nodes.flat_i64_u32x2),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let cur_state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_prop_cur_state"),
        contents: bytemuck::cast_slice(global_states),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let init_slice: &[f32] = if spec.init_state.is_empty() {
        &[0.0]
    } else {
        &spec.init_state
    };
    let init_state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_prop_init_state"),
        contents: bytemuck::cast_slice(init_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let out_bytes = ((num_local_nodes * channels * std::mem::size_of::<f32>()) as u64).max(4);
    let out_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_prop_out_state"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_prop_stage"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let params = PropagateGpuParams {
        num_nodes: global_num_nodes as u32,
        start_node: start_node as u32,
        num_local_nodes: num_local_nodes as u32,
        num_edges: num_edges as u32,
        channels: channels as u32,
        iter,
        deg_offset: packed_nodes.deg_offset,
        vec_offset: packed_nodes.vec_offset,
        vec_dim: packed_nodes.vec_dim,
        edge_ts_offset: packed_nodes.edge_ts_offset,
        hub_count,
        split_hubs: u32::from(hub_count > 0),
    };

    let mut next_owned = run_propagate_step_on_buffers(
        device,
        queue,
        &pipelines,
        &params,
        adj_buf,
        edge_w_buf,
        &node_f32_buf,
        &node_i64_buf,
        &cur_state_buf,
        &init_state_buf,
        &out_state_buf,
        &stage_buf,
        out_bytes,
    )?;
    next_owned.truncate(num_local_nodes * channels);

    let prev_owned =
        &global_states[(start_node * channels)..((start_node + num_local_nodes) * channels)];
    let local_diff: f64 = next_owned
        .iter()
        .zip(prev_owned.iter())
        .map(|(&a, &b)| state_l1_diff(a, b))
        .sum();

    Ok((next_owned, local_diff))
}
