//! Dynamic WGSL generation and checked pipeline compilation for programmable propagation.

use super::layout::{
    OOC_OUT_CACHE, OocOutToInPipelines, PROPAGATE_CACHE, PropagatePipelines, fnv1a_64,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tg_backend::{
    CompiledExpr, EdgeFeatureTable, NodeFeatureTable, PropagateReduceOp, PropagateSpec,
};
use tg_core::{Error, Result};
use tg_kernels_gpu::rules::{WGSL_KERNEL_PREAMBLE, WgslTargetKind, emit_wgsl_expr_block};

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

pub(crate) fn get_or_compile_propagate_pipelines(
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

pub(super) fn get_or_compile_ooc_out_pipelines(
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
