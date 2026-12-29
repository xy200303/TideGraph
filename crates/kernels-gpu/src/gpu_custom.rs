//! Runtime WGSL transpilation and pipeline cache for [`EdgeKernelSpec`] (`KernelOp::CustomEdgeKernel`)
//! on physical cross-vendor GPUs (`Vulkan / DirectX 12 / Metal`).
//!
//! Keeps total storage buffer bindings strictly at **6** (`<= 8` WebGPU hardware ceiling) while
//! supporting multi-column `f32`, exact 64-bit `i64` timestamps/categories, dense embeddings
//! (`SimCosine`, `VecDot`, `VecL2`, `VecL1`, `VecRbf`, `VecElem`), sparse IDF feature sets
//! (`SimJaccard`, `SimOverlap`, `SimDice`, `SimTversky`, `SharedFeatures`), and `DistHaversine`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::rules::{
    PackedGpuNodeColumns, WGSL_KERNEL_PREAMBLE, WgslTargetKind, emit_wgsl_expr_block,
};
use bytemuck::{Pod, Zeroable};
use tg_backend::{
    CompiledExpr, EdgeDirectionMode, EdgeKernelSpec, NodeFeatureTable, TopKHeapWorkspace,
    update_row_topk_heap_inplace,
};
use tg_core::{Error, Result};
use wgpu::util::DeviceExt;

use crate::gpu_wgpu::{MAX_GPU_TOPK, shared_wgpu_context};

static CUSTOM_EDGE_PIPELINES: OnceLock<Mutex<HashMap<u64, Arc<wgpu::ComputePipeline>>>> =
    OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCustomEdgeParams {
    num_nodes: u32,
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    vec_offset: u32,
    vec_dim: u32,
    norm_dim: u32,
    dir_mode: u32,
    _pad0: u32,
}

fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn build_custom_edge_wgsl(nodes: &NodeFeatureTable, spec: &EdgeKernelSpec) -> Result<String> {
    // Validate expressions with bytecode compiler first for identical schema diagnostics:
    if let Some(ref w) = spec.where_expr {
        let _ = CompiledExpr::compile(w, Some(nodes), None)?;
    }
    let _ = CompiledExpr::compile(&spec.weight_expr, Some(nodes), None)?;

    let where_block = if let Some(ref w) = spec.where_expr {
        let mut s = emit_wgsl_expr_block(w, WgslTargetKind::EdgePair, Some(nodes), None, "cond_v")?;
        s.push_str("    if (cond_v == 0.0) { return vec2<f32>(0.0, 0.0); }\n");
        s
    } else {
        String::new()
    };
    let weight_block = emit_wgsl_expr_block(
        &spec.weight_expr,
        WgslTargetKind::EdgePair,
        Some(nodes),
        None,
        "w_out",
    )?;

    let shader = format!(
        r#"
struct Params {{
    num_nodes: u32,
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    vec_offset: u32,
    vec_dim: u32,
    norm_dim: u32,
    dir_mode: u32,
    pad0: u32,
}};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> node_f32_cols: array<f32>;
@group(0) @binding(2) var<storage, read> node_i64_cols: array<u32>;
@group(0) @binding(3) var<storage, read> norm_vecs: array<f32>;
@group(0) @binding(4) var<storage, read> sparse_meta: array<u32>;
@group(0) @binding(5) var<storage, read> sparse_postings: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_heaps: array<u32>;

{WGSL_KERNEL_PREAMBLE}

fn tg_pair_cosine(u: u32, v: u32) -> f32 {{
    let d = params.norm_dim;
    if (d == 0u) {{ return 0.0; }}
    let bu = u * d;
    let bv = v * d;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < d; k = k + 1u) {{
        acc = acc + norm_vecs[bu + k] * norm_vecs[bv + k];
    }}
    return acc;
}}

fn tg_pair_dot(u: u32, v: u32) -> f32 {{
    let d = params.vec_dim;
    if (d == 0u) {{ return 0.0; }}
    let bu = params.vec_offset + u * d;
    let bv = params.vec_offset + v * d;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < d; k = k + 1u) {{
        acc = acc + node_f32_cols[bu + k] * node_f32_cols[bv + k];
    }}
    return acc;
}}

fn tg_pair_l2_sq(u: u32, v: u32) -> f32 {{
    let d = params.vec_dim;
    if (d == 0u) {{ return 0.0; }}
    let bu = params.vec_offset + u * d;
    let bv = params.vec_offset + v * d;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < d; k = k + 1u) {{
        let diff = node_f32_cols[bu + k] - node_f32_cols[bv + k];
        acc = acc + diff * diff;
    }}
    return acc;
}}

fn tg_pair_l1(u: u32, v: u32) -> f32 {{
    let d = params.vec_dim;
    if (d == 0u) {{ return 0.0; }}
    let bu = params.vec_offset + u * d;
    let bv = params.vec_offset + v * d;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < d; k = k + 1u) {{
        acc = acc + abs(node_f32_cols[bu + k] - node_f32_cols[bv + k]);
    }}
    return acc;
}}

fn tg_sparse_inter(u: u32, v: u32) -> vec3<f32> {{
    let su = sparse_meta[u * 3u];
    let eu = sparse_meta[u * 3u + 1u];
    let wu = bitcast<f32>(sparse_meta[u * 3u + 2u]);
    let sv = sparse_meta[v * 3u];
    let ev = sparse_meta[v * 3u + 1u];
    let wv = bitcast<f32>(sparse_meta[v * 3u + 2u]);
    var i: u32 = su;
    var j: u32 = sv;
    var inter: f32 = 0.0;
    loop {{
        if (i >= eu || j >= ev) {{ break; }}
        let a = sparse_postings[i * 2u];
        let b = sparse_postings[j * 2u];
        if (a == b) {{
            inter = inter + bitcast<f32>(sparse_postings[i * 2u + 1u]);
            i = i + 1u;
            j = j + 1u;
        }} else if (a < b) {{
            i = i + 1u;
        }} else {{
            j = j + 1u;
        }}
    }}
    return vec3<f32>(inter, wu, wv);
}}

fn tg_pair_jaccard(u: u32, v: u32) -> f32 {{
    let s = tg_sparse_inter(u, v);
    let denom = s.y + s.z - s.x;
    return select(0.0, s.x / denom, denom > 1e-20);
}}

fn tg_pair_overlap(u: u32, v: u32) -> f32 {{
    let s = tg_sparse_inter(u, v);
    let denom = min(s.y, s.z);
    return select(0.0, s.x / denom, denom > 1e-20);
}}

fn tg_pair_dice(u: u32, v: u32) -> f32 {{
    let s = tg_sparse_inter(u, v);
    let denom = s.y + s.z;
    return select(0.0, (2.0 * s.x) / denom, denom > 1e-20);
}}

fn tg_pair_tversky(u: u32, v: u32, alpha: f32, beta: f32) -> f32 {{
    let s = tg_sparse_inter(u, v);
    let denom = s.x + alpha * max(s.y - s.x, 0.0) + beta * max(s.z - s.x, 0.0);
    return select(0.0, s.x / denom, denom > 1e-20);
}}

fn tg_pair_shared_features(u: u32, v: u32) -> f32 {{
    return tg_sparse_inter(u, v).x;
}}

fn tg_eval_pair(u_gid: u32, v_gid: u32) -> vec2<f32> {{
    var tg_loc: array<f32, 16>;
{where_block}{weight_block}    return vec2<f32>(1.0, w_out);
}}

fn is_better(a_dst: u32, a_w: f32, b_dst: u32, b_w: f32) -> bool {{
    if (a_w > b_w) {{ return true; }}
    if (a_w < b_w) {{ return false; }}
    return a_dst < b_dst;
}}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let local_a = gid.y * (65535u * 64u) + gid.x;
    if (local_a >= params.num_anchor) {{
        return;
    }}
    let threshold = bitcast<f32>(params.threshold_bits);
    let top_k = params.top_k;
    let cand_base = params.num_anchor + (local_a * top_k) * 2u;
    let global_src = params.anchor_start_id + local_a;
    var heap_len: u32 = 0u;

    for (var local_b: u32 = 0u; local_b < params.num_incoming; local_b = local_b + 1u) {{
        let global_dst = params.incoming_start_id + local_b;
        if (global_dst == global_src) {{
            continue;
        }}
        var valid: bool = false;
        var score: f32 = 0.0;
        if (params.dir_mode == 0u) {{
            let r = tg_eval_pair(global_src, global_dst);
            valid = (r.x != 0.0);
            score = r.y;
        }} else if (params.dir_mode == 1u) {{
            let r = tg_eval_pair(global_dst, global_src);
            valid = (r.x != 0.0);
            score = r.y;
        }} else {{
            let r1 = tg_eval_pair(global_src, global_dst);
            let r2 = tg_eval_pair(global_dst, global_src);
            if (r1.x != 0.0 && r2.x != 0.0) {{
                valid = true;
                score = max(r1.y, r2.y);
            }} else if (r1.x != 0.0) {{
                valid = true;
                score = r1.y;
            }} else if (r2.x != 0.0) {{
                valid = true;
                score = r2.y;
            }}
        }}

        if (valid && (score == score) && (abs(score) <= 3.402823e38) && (score >= threshold)) {{
            let s_bits = bitcast<u32>(score);
            if (heap_len < top_k) {{
                let pos = cand_base + heap_len * 2u;
                out_heaps[pos] = global_dst;
                out_heaps[pos + 1u] = s_bits;
                var idx = heap_len;
                heap_len = heap_len + 1u;
                while (idx > 0u) {{
                    let parent = (idx - 1u) >> 1u;
                    let p_pos = cand_base + parent * 2u;
                    let c_pos = cand_base + idx * 2u;
                    let p_dst = out_heaps[p_pos];
                    let p_w = bitcast<f32>(out_heaps[p_pos + 1u]);
                    let c_dst = out_heaps[c_pos];
                    let c_w = bitcast<f32>(out_heaps[c_pos + 1u]);
                    if (is_better(p_dst, p_w, c_dst, c_w)) {{
                        out_heaps[p_pos] = c_dst;
                        out_heaps[p_pos + 1u] = bitcast<u32>(c_w);
                        out_heaps[c_pos] = p_dst;
                        out_heaps[c_pos + 1u] = bitcast<u32>(p_w);
                        idx = parent;
                    }} else {{
                        break;
                    }}
                }}
            }} else {{
                let r_dst = out_heaps[cand_base];
                let r_w = bitcast<f32>(out_heaps[cand_base + 1u]);
                if (is_better(global_dst, score, r_dst, r_w)) {{
                    out_heaps[cand_base] = global_dst;
                    out_heaps[cand_base + 1u] = s_bits;
                    var idx: u32 = 0u;
                    loop {{
                        let left = (idx << 1u) + 1u;
                        if (left >= top_k) {{ break; }}
                        let right = left + 1u;
                        var worst = left;
                        if (right < top_k) {{
                            let l_pos = cand_base + left * 2u;
                            let r_pos = cand_base + right * 2u;
                            if (is_better(
                                out_heaps[l_pos],
                                bitcast<f32>(out_heaps[l_pos + 1u]),
                                out_heaps[r_pos],
                                bitcast<f32>(out_heaps[r_pos + 1u])
                            )) {{
                                worst = right;
                            }}
                        }}
                        let cur_pos = cand_base + idx * 2u;
                        let w_pos = cand_base + worst * 2u;
                        let cur_dst = out_heaps[cur_pos];
                        let cur_w = bitcast<f32>(out_heaps[cur_pos + 1u]);
                        let w_dst = out_heaps[w_pos];
                        let w_w = bitcast<f32>(out_heaps[w_pos + 1u]);
                        if (is_better(cur_dst, cur_w, w_dst, w_w)) {{
                            out_heaps[cur_pos] = w_dst;
                            out_heaps[cur_pos + 1u] = bitcast<u32>(w_w);
                            out_heaps[w_pos] = cur_dst;
                            out_heaps[w_pos + 1u] = bitcast<u32>(cur_w);
                            idx = worst;
                        }} else {{
                            break;
                        }}
                    }}
                }}
            }}
        }}
    }}

    out_heaps[local_a] = heap_len;
}}
"#
    );
    Ok(shader)
}

fn create_custom_edge_pipeline_layout(device: &wgpu::Device) -> wgpu::PipelineLayout {
    let mut entries = Vec::with_capacity(7);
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
    for b in 1..=5_u32 {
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
        binding: 6,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tg_custom_edge_bgl"),
        entries: &entries,
    });
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("tg_custom_edge_pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    })
}

fn get_or_compile_custom_edge_pipeline(
    device: &wgpu::Device,
    wgsl: &str,
) -> Result<Arc<wgpu::ComputePipeline>> {
    let key = fnv1a_64(wgsl);
    let cache = CUSTOM_EDGE_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(p) = guard.get(&key)
    {
        return Ok(Arc::clone(p));
    }

    let pl = create_custom_edge_pipeline_layout(device);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tg_custom_edge_wgsl"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("tg_custom_edge_pipeline"),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(Error::Internal(format!(
            "WGSL custom edge shader validation failed: {err}"
        )));
    }

    let arc_p = Arc::new(pipeline);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&arc_p));
    }
    Ok(arc_p)
}

fn pack_sparse_buffers(nodes: &NodeFeatureTable) -> (Vec<u32>, Vec<u32>) {
    let n = nodes.num_nodes;
    let Some(ref fs) = nodes.sparse_features else {
        return (vec![0_u32; (n * 3).max(3)], vec![0_u32, 0_u32]);
    };
    let mut meta = Vec::with_capacity((n * 3).max(3));
    for u in 0..n {
        meta.push(fs.indptr[u] as u32);
        meta.push(fs.indptr[u + 1] as u32);
        meta.push(fs.node_weight_sums[u].to_bits());
    }
    if meta.is_empty() {
        meta.extend_from_slice(&[0, 0, 0]);
    }
    let mut postings = Vec::with_capacity((fs.indices.len() * 2).max(2));
    for &fid in &fs.indices {
        postings.push(fid);
        postings.push(fs.idf_weights[fid as usize].to_bits());
    }
    if postings.is_empty() {
        postings.extend_from_slice(&[0, 0]);
    }
    (meta, postings)
}

/// Bind shader and immutable device input buffers once per worker job.
pub fn prepare_edge_tile_gpu_wgpu<'a>(
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
) -> Result<tg_backend::EdgeTile<'a>> {
    if spec.top_k == 0 || spec.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "build_edges".into(),
            reason: format!("GPU Top-K requires 1..={MAX_GPU_TOPK}"),
        });
    }
    let ctx = shared_wgpu_context()?;
    let wgsl = build_custom_edge_wgsl(nodes, spec)?;
    let pipeline = get_or_compile_custom_edge_pipeline(&ctx.device, &wgsl)?;

    let packed = PackedGpuNodeColumns::pack(Some(nodes), nodes.num_nodes, None, None);
    let (norm_dim, norm_slice): (u32, &[f32]) = match &nodes.norm_vectors {
        Some(nv) if !nv.normalized_data.is_empty() => (nv.dim as u32, &nv.normalized_data),
        _ => (0, &[0.0_f32]),
    };
    let (sparse_meta, sparse_postings) = pack_sparse_buffers(nodes);

    let dir_mode = match spec.direction {
        EdgeDirectionMode::Forward => 0_u32,
        EdgeDirectionMode::Reverse => 1_u32,
        EdgeDirectionMode::Undirected => 2_u32,
    };
    let d = &ctx.device;
    let f32_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("custom_edge_node_f32"),
        contents: bytemuck::cast_slice(&packed.flat_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let i64_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("custom_edge_node_i64"),
        contents: bytemuck::cast_slice(&packed.flat_i64_u32x2),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let norm_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("custom_edge_norm_vecs"),
        contents: bytemuck::cast_slice(norm_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let smeta_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("custom_edge_sparse_meta"),
        contents: bytemuck::cast_slice(&sparse_meta),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let spost_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("custom_edge_sparse_post"),
        contents: bytemuck::cast_slice(&sparse_postings),
        usage: wgpu::BufferUsages::STORAGE,
    });

    Ok(Box::new(
        move |incoming_start, incoming_count, workspace: &mut TopKHeapWorkspace| {
            let anchor_start = workspace.start_node_id as usize;
            let anchor_count = workspace.num_anchor_nodes;
            if workspace.top_k != spec.top_k
                || anchor_start.saturating_add(anchor_count) > nodes.num_nodes
                || incoming_start.saturating_add(incoming_count) > nodes.num_nodes
            {
                return Err(Error::InvalidArgument(
                    "invalid WGPU rule tile bounds or top_k".into(),
                ));
            }
            if anchor_count == 0 || incoming_count == 0 {
                return Ok(());
            }
            let params = GpuCustomEdgeParams {
                num_nodes: nodes.num_nodes as u32,
                num_anchor: anchor_count as u32,
                num_incoming: incoming_count as u32,
                anchor_start_id: anchor_start as u32,
                incoming_start_id: incoming_start as u32,
                top_k: workspace.top_k as u32,
                threshold_bits: spec.threshold_tau.to_bits(),
                vec_offset: packed.vec_offset,
                vec_dim: packed.vec_dim,
                norm_dim,
                dir_mode,
                _pad0: 0,
            };

            let d = &ctx.device;
            let param_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("custom_edge_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let out_words = anchor_count + anchor_count * workspace.top_k * 2;
            let out_bytes = ((out_words * std::mem::size_of::<u32>()) as u64).max(4);
            let out_buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("custom_edge_out_heaps"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let stage_buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("custom_edge_stage"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("custom_edge_bg"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: f32_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: i64_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: norm_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: smeta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: spost_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });

            let total_wgs = anchor_count.div_ceil(64) as u32;
            let (dx, dy) = if total_wgs <= 65_535 {
                (total_wgs.max(1), 1)
            } else {
                (65_535, total_wgs.div_ceil(65_535))
            };

            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("custom_edge_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("custom_edge_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(dx, dy, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &stage_buf, 0, out_bytes);
            ctx.queue.submit(Some(enc.finish()));

            let slice = stage_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            d.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|e| Error::Internal(format!("GPU custom_edge map channel failed: {e}")))?
                .map_err(|e| Error::Internal(format!("GPU custom_edge map failed: {e}")))?;

            {
                let mapped = slice.get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&mapped);
                let top_k = workspace.top_k;
                let (entries, lengths) = workspace.row_slices_mut();

                for local_a in 0..anchor_count {
                    let count = (words[local_a] as usize).min(top_k);
                    let row_heap = &mut entries[(local_a * top_k)..((local_a + 1) * top_k)];
                    let row_len = &mut lengths[local_a];
                    let global_src = (anchor_start + local_a) as u32;
                    let cand_base = anchor_count + (local_a * top_k) * 2;
                    for slot in 0..count {
                        let dst = words[cand_base + slot * 2];
                        let w = f32::from_bits(words[cand_base + slot * 2 + 1]);
                        update_row_topk_heap_inplace(
                            top_k,
                            row_heap,
                            row_len,
                            global_src,
                            dst,
                            w,
                            spec.threshold_tau,
                        );
                    }
                }
            }
            stage_buf.unmap();
            Ok(())
        },
    ))
}
