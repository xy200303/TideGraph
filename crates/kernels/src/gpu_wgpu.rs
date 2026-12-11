//! Cross-vendor GPU compute kernels (`wgpu`: Vulkan / DirectX 12 / Apple Metal)
//! for DOPH 4-bit MinHash Top-K and Cosine KNN Top-K.
//!
//! Lazily initializes a single process-wide physical GPU device/queue (`OnceLock`),
//! strictly rejecting `DeviceType::Cpu` software rasterizers (`WARP` / `llvmpipe`).

use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use tg_core::{Error, Result, VectorTileShard};
use wgpu::util::DeviceExt;

use crate::approx_minhash::{DophSignatureShard, SIG_WORDS};
use crate::topk_heap::{update_row_topk_heap_inplace, TopKHeapWorkspace};

/// Maximum `top_k` supported per GPU thread slot in a single pass.
pub const MAX_GPU_TOPK: usize = 128;

/// Shared thread-safe physical `wgpu` device & command queue reused across kernels and analytics.
pub struct WgpuSharedContext {
    /// Physical GPU device handle.
    pub device: wgpu::Device,
    /// GPU command submission queue.
    pub queue: wgpu::Queue,
    /// Human-readable hardware adapter name.
    pub adapter_name: String,
    doph_pipeline: wgpu::ComputePipeline,
    cosine_pipeline: wgpu::ComputePipeline,
}

static WGPU_CTX: OnceLock<std::result::Result<Arc<WgpuSharedContext>, String>> = OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDophParams {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCosineParams {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    dim: u32,
    top_k: u32,
    threshold_bits: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuCandidateSlot {
    dst_node_id: u32,
    weight_bits: u32,
}

const WGSL_DOPH_TOPK_SHADER: &str = r#"
struct Params {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    top_k: u32,
    threshold_bits: u32,
    pad0: u32,
    pad1: u32,
};

struct Candidate {
    dst_id: u32,
    weight: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> anchor_sigs: array<u32>;
@group(0) @binding(2) var<storage, read> incoming_sigs: array<u32>;
@group(0) @binding(3) var<storage, read> anchor_empty: array<u32>;
@group(0) @binding(4) var<storage, read> incoming_empty: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_candidates: array<Candidate>;
@group(0) @binding(6) var<storage, read_write> out_lengths: array<u32>;

fn is_better(a_dst: u32, a_w: f32, b_dst: u32, b_w: f32) -> bool {
    if (a_w > b_w) { return true; }
    if (a_w < b_w) { return false; }
    return a_dst < b_dst;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_a = gid.x;
    if (local_a >= params.num_anchor) {
        return;
    }
    if (anchor_empty[local_a] != 0u) {
        out_lengths[local_a] = 0u;
        return;
    }

    let threshold = bitcast<f32>(params.threshold_bits);
    let top_k = params.top_k;
    let out_base = local_a * top_k;
    let sig_a_base = local_a * 16u;
    let global_src = params.anchor_start_id + local_a;

    var a_words: array<u32, 16>;
    for (var w: u32 = 0u; w < 16u; w = w + 1u) {
        a_words[w] = anchor_sigs[sig_a_base + w];
    }

    var heap_len: u32 = 0u;

    for (var local_b: u32 = 0u; local_b < params.num_incoming; local_b = local_b + 1u) {
        if (incoming_empty[local_b] != 0u) {
            continue;
        }
        let global_dst = params.incoming_start_id + local_b;
        if (global_dst == global_src) {
            continue;
        }

        let sig_b_base = local_b * 16u;
        var neq_bins: u32 = 0u;
        for (var w: u32 = 0u; w < 16u; w = w + 1u) {
            let diff = a_words[w] ^ incoming_sigs[sig_b_base + w];
            let collapsed = (diff | (diff >> 1u)) | ((diff >> 2u) | (diff >> 3u));
            neq_bins = neq_bins + countOneBits(collapsed & 0x11111111u);
        }

        let eq_bins = f32(128u - neq_bins);
        let raw_ratio = eq_bins / 128.0;
        let sim = clamp((raw_ratio - 0.0625) * (16.0 / 15.0), 0.0, 1.0);

        if (sim >= threshold) {
            if (heap_len < top_k) {
                out_candidates[out_base + heap_len] = Candidate(global_dst, sim);
                var idx = heap_len;
                heap_len = heap_len + 1u;
                while (idx > 0u) {
                    let parent = (idx - 1u) >> 1u;
                    let p_item = out_candidates[out_base + parent];
                    let c_item = out_candidates[out_base + idx];
                    if (is_better(p_item.dst_id, p_item.weight, c_item.dst_id, c_item.weight)) {
                        out_candidates[out_base + parent] = c_item;
                        out_candidates[out_base + idx] = p_item;
                        idx = parent;
                    } else {
                        break;
                    }
                }
            } else {
                let root = out_candidates[out_base];
                if (is_better(global_dst, sim, root.dst_id, root.weight)) {
                    out_candidates[out_base] = Candidate(global_dst, sim);
                    var idx: u32 = 0u;
                    loop {
                        let left = (idx << 1u) + 1u;
                        if (left >= top_k) { break; }
                        let right = left + 1u;
                        var worst = left;
                        if (right < top_k) {
                            let l_item = out_candidates[out_base + left];
                            let r_item = out_candidates[out_base + right];
                            if (is_better(l_item.dst_id, l_item.weight, r_item.dst_id, r_item.weight)) {
                                worst = right;
                            }
                        }
                        let cur_item = out_candidates[out_base + idx];
                        let w_item = out_candidates[out_base + worst];
                        if (is_better(cur_item.dst_id, cur_item.weight, w_item.dst_id, w_item.weight)) {
                            out_candidates[out_base + idx] = w_item;
                            out_candidates[out_base + worst] = cur_item;
                            idx = worst;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    out_lengths[local_a] = heap_len;
}
"#;

const WGSL_COSINE_TOPK_SHADER: &str = r#"
struct Params {
    num_anchor: u32,
    num_incoming: u32,
    anchor_start_id: u32,
    incoming_start_id: u32,
    dim: u32,
    top_k: u32,
    threshold_bits: u32,
    pad0: u32,
};

struct Candidate {
    dst_id: u32,
    weight: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> anchor_vecs: array<f32>;
@group(0) @binding(2) var<storage, read> incoming_vecs: array<f32>;
@group(0) @binding(3) var<storage, read> anchor_zero: array<u32>;
@group(0) @binding(4) var<storage, read> incoming_zero: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_candidates: array<Candidate>;
@group(0) @binding(6) var<storage, read_write> out_lengths: array<u32>;

fn is_better(a_dst: u32, a_w: f32, b_dst: u32, b_w: f32) -> bool {
    if (a_w > b_w) { return true; }
    if (a_w < b_w) { return false; }
    return a_dst < b_dst;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_a = gid.x;
    if (local_a >= params.num_anchor) {
        return;
    }
    if (anchor_zero[local_a] != 0u) {
        out_lengths[local_a] = 0u;
        return;
    }

    let threshold = bitcast<f32>(params.threshold_bits);
    let dim = params.dim;
    let top_k = params.top_k;
    let out_base = local_a * top_k;
    let vec_a_base = local_a * dim;
    let global_src = params.anchor_start_id + local_a;

    var heap_len: u32 = 0u;

    for (var local_b: u32 = 0u; local_b < params.num_incoming; local_b = local_b + 1u) {
        if (incoming_zero[local_b] != 0u) {
            continue;
        }
        let global_dst = params.incoming_start_id + local_b;
        if (global_dst == global_src) {
            continue;
        }

        let vec_b_base = local_b * dim;
        var dot_val: f32 = 0.0;
        for (var d: u32 = 0u; d < dim; d = d + 1u) {
            dot_val = dot_val + anchor_vecs[vec_a_base + d] * incoming_vecs[vec_b_base + d];
        }
        let sim = clamp(dot_val, -1.0, 1.0);

        if (sim >= threshold) {
            if (heap_len < top_k) {
                out_candidates[out_base + heap_len] = Candidate(global_dst, sim);
                var idx = heap_len;
                heap_len = heap_len + 1u;
                while (idx > 0u) {
                    let parent = (idx - 1u) >> 1u;
                    let p_item = out_candidates[out_base + parent];
                    let c_item = out_candidates[out_base + idx];
                    if (is_better(p_item.dst_id, p_item.weight, c_item.dst_id, c_item.weight)) {
                        out_candidates[out_base + parent] = c_item;
                        out_candidates[out_base + idx] = p_item;
                        idx = parent;
                    } else {
                        break;
                    }
                }
            } else {
                let root = out_candidates[out_base];
                if (is_better(global_dst, sim, root.dst_id, root.weight)) {
                    out_candidates[out_base] = Candidate(global_dst, sim);
                    var idx: u32 = 0u;
                    loop {
                        let left = (idx << 1u) + 1u;
                        if (left >= top_k) { break; }
                        let right = left + 1u;
                        var worst = left;
                        if (right < top_k) {
                            let l_item = out_candidates[out_base + left];
                            let r_item = out_candidates[out_base + right];
                            if (is_better(l_item.dst_id, l_item.weight, r_item.dst_id, r_item.weight)) {
                                worst = right;
                            }
                        }
                        let cur_item = out_candidates[out_base + idx];
                        let w_item = out_candidates[out_base + worst];
                        if (is_better(cur_item.dst_id, cur_item.weight, w_item.dst_id, w_item.weight)) {
                            out_candidates[out_base + idx] = w_item;
                            out_candidates[out_base + worst] = cur_item;
                            idx = worst;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    out_lengths[local_a] = heap_len;
}
"#;

fn init_wgpu_singleton() -> std::result::Result<Arc<WgpuSharedContext>, String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "no compatible Vulkan/DX12/Metal GPU adapter detected".to_string())?;

    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!(
            "only CPU software adapter '{}' detected; refusing silent CPU emulation when physical GPU is requested",
            info.name
        ));
    }

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("tidegraph-shared-wgpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| format!("failed to open physical GPU device '{}': {}", info.name, e))?;

    let doph_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("doph_topk_shader"),
        source: wgpu::ShaderSource::Wgsl(WGSL_DOPH_TOPK_SHADER.into()),
    });
    let doph_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("doph_topk_pipeline"),
        layout: None,
        module: &doph_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let cosine_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cosine_topk_shader"),
        source: wgpu::ShaderSource::Wgsl(WGSL_COSINE_TOPK_SHADER.into()),
    });
    let cosine_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cosine_topk_pipeline"),
        layout: None,
        module: &cosine_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    Ok(Arc::new(WgpuSharedContext {
        device,
        queue,
        adapter_name: info.name,
        doph_pipeline,
        cosine_pipeline,
    }))
}

/// Acquire the process-wide cached physical [`WgpuSharedContext`].
pub fn shared_wgpu_context() -> Result<Arc<WgpuSharedContext>> {
    match WGPU_CTX.get_or_init(init_wgpu_singleton) {
        Ok(ctx) => Ok(Arc::clone(ctx)),
        Err(reason) => Err(Error::BackendNotAvailable {
            backend: "wgpu".into(),
            reason: reason.clone(),
        }),
    }
}

/// Check whether a physical hardware `wgpu` adapter (excluding `WARP` / `llvmpipe`) is available.
pub fn has_gpu_wgpu_adapter() -> bool {
    shared_wgpu_context().is_ok()
}

/// Execute fused DOPH 4-bit MinHash Jaccard + Top-K selection on `wgpu` (`*_gpu_wgpu`).
pub fn minhash_topk_gpu_wgpu_inplace(
    anchor_sigs: &DophSignatureShard,
    incoming_sigs: &DophSignatureShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "build_minhash".into(),
            reason: format!(
                "GPU Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if anchor_sigs.num_nodes == 0 || incoming_sigs.num_nodes == 0 {
        return Ok(());
    }

    let ctx = shared_wgpu_context()?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let anchor_u32 = pack_sigs_to_u32(&anchor_sigs.signatures);
    let incoming_u32 = pack_sigs_to_u32(&incoming_sigs.signatures);
    let anchor_empty_u32: Vec<u32> = anchor_sigs
        .is_empty_node
        .iter()
        .map(|&b| u32::from(b))
        .collect();
    let incoming_empty_u32: Vec<u32> = incoming_sigs
        .is_empty_node
        .iter()
        .map(|&b| u32::from(b))
        .collect();

    let params = GpuDophParams {
        num_anchor: anchor_sigs.num_nodes as u32,
        num_incoming: incoming_sigs.num_nodes as u32,
        anchor_start_id: anchor_sigs.start_node_id,
        incoming_start_id: incoming_sigs.start_node_id,
        top_k: workspace.top_k as u32,
        threshold_bits: threshold_tau.to_bits(),
        _pad0: 0,
        _pad1: 0,
    };

    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("doph_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_sigs"),
        contents: bytemuck::cast_slice(&anchor_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_sigs"),
        contents: bytemuck::cast_slice(&incoming_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let anchor_empty_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_empty"),
        contents: bytemuck::cast_slice(&anchor_empty_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_empty_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_empty"),
        contents: bytemuck::cast_slice(&incoming_empty_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    dispatch_and_merge_topk(
        device,
        queue,
        &ctx.doph_pipeline,
        &param_buf,
        &anchor_buf,
        &incoming_buf,
        &anchor_empty_buf,
        &incoming_empty_buf,
        anchor_sigs.num_nodes,
        anchor_sigs.start_node_id,
        threshold_tau,
        workspace,
    )
}

/// Execute fused Cosine KNN + Top-K selection on `wgpu` (`*_gpu_wgpu`).
pub fn cosine_knn_topk_gpu_wgpu_inplace(
    anchor: &VectorTileShard,
    incoming: &VectorTileShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: "build_cosine_knn".into(),
            reason: format!(
                "GPU Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if anchor.dim == 0 || anchor.dim != incoming.dim {
        return Err(Error::InvalidArgument(format!(
            "vector dimension mismatch: {} vs {}",
            anchor.dim, incoming.dim
        )));
    }
    if anchor.num_nodes == 0 || incoming.num_nodes == 0 {
        return Ok(());
    }

    let ctx = shared_wgpu_context()?;
    let device = &ctx.device;
    let queue = &ctx.queue;

    let anchor_zero_u32: Vec<u32> = anchor.is_zero_vec.iter().map(|&b| u32::from(b)).collect();
    let incoming_zero_u32: Vec<u32> = incoming.is_zero_vec.iter().map(|&b| u32::from(b)).collect();

    let params = GpuCosineParams {
        num_anchor: anchor.num_nodes as u32,
        num_incoming: incoming.num_nodes as u32,
        anchor_start_id: anchor.start_node_id,
        incoming_start_id: incoming.start_node_id,
        dim: anchor.dim as u32,
        top_k: workspace.top_k as u32,
        threshold_bits: threshold_tau.to_bits(),
        _pad0: 0,
    };

    let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cosine_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_vecs"),
        contents: bytemuck::cast_slice(&anchor.normalized_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_vecs"),
        contents: bytemuck::cast_slice(&incoming.normalized_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let anchor_zero_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor_zero"),
        contents: bytemuck::cast_slice(&anchor_zero_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let incoming_zero_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("incoming_zero"),
        contents: bytemuck::cast_slice(&incoming_zero_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    dispatch_and_merge_topk(
        device,
        queue,
        &ctx.cosine_pipeline,
        &param_buf,
        &anchor_buf,
        &incoming_buf,
        &anchor_zero_buf,
        &incoming_zero_buf,
        anchor.num_nodes,
        anchor.start_node_id,
        threshold_tau,
        workspace,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_and_merge_topk(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    param_buf: &wgpu::Buffer,
    anchor_buf: &wgpu::Buffer,
    incoming_buf: &wgpu::Buffer,
    anchor_flag_buf: &wgpu::Buffer,
    incoming_flag_buf: &wgpu::Buffer,
    num_anchor: usize,
    anchor_start_id: u32,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    let total_slots = num_anchor * workspace.top_k;
    let out_cand_bytes = (total_slots * std::mem::size_of::<GpuCandidateSlot>()) as u64;
    let out_len_bytes = (num_anchor * std::mem::size_of::<u32>()) as u64;

    let out_cand_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out_candidates"),
        size: out_cand_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let out_len_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out_lengths"),
        size: out_len_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage_cand_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage_candidates"),
        size: out_cand_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let stage_len_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage_lengths"),
        size: out_len_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("topk_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: anchor_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: incoming_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: anchor_flag_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: incoming_flag_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_cand_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: out_len_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("topk_encoder"),
    });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("topk_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups((num_anchor as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out_cand_buf, 0, &stage_cand_buf, 0, out_cand_bytes);
    encoder.copy_buffer_to_buffer(&out_len_buf, 0, &stage_len_buf, 0, out_len_bytes);
    queue.submit(Some(encoder.finish()));

    let cand_slice = stage_cand_buf.slice(..);
    let len_slice = stage_len_buf.slice(..);
    let (tx1, rx1) = std::sync::mpsc::channel();
    let (tx2, rx2) = std::sync::mpsc::channel();
    cand_slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx1.send(res);
    });
    len_slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx2.send(res);
    });
    device.poll(wgpu::Maintain::Wait);

    rx1.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU candidate buffer map failed: {}", e)))?;
    rx2.recv()
        .map_err(|e| Error::Internal(format!("GPU map channel failed: {}", e)))?
        .map_err(|e| Error::Internal(format!("GPU length buffer map failed: {}", e)))?;

    {
        let cand_data = cand_slice.get_mapped_range();
        let len_data = len_slice.get_mapped_range();
        let gpu_cands: &[GpuCandidateSlot] = bytemuck::cast_slice(&cand_data);
        let gpu_lens: &[u32] = bytemuck::cast_slice(&len_data);

        let top_k = workspace.top_k;
        let (entries, lengths) = workspace.row_slices_mut();

        for local_a in 0..num_anchor {
            let count = (gpu_lens[local_a] as usize).min(top_k);
            let row_heap = &mut entries[(local_a * top_k)..((local_a + 1) * top_k)];
            let row_len = &mut lengths[local_a];
            let global_src = anchor_start_id + (local_a as u32);
            let base = local_a * top_k;
            for item in &gpu_cands[base..(base + count)] {
                let w = f32::from_bits(item.weight_bits);
                update_row_topk_heap_inplace(
                    top_k,
                    row_heap,
                    row_len,
                    global_src,
                    item.dst_node_id,
                    w,
                    threshold_tau,
                );
            }
        }
    }

    stage_cand_buf.unmap();
    stage_len_buf.unmap();
    Ok(())
}

fn pack_sigs_to_u32(sigs_u64: &[u64]) -> Vec<u32> {
    debug_assert_eq!(sigs_u64.len() % SIG_WORDS, 0);
    let mut out = Vec::with_capacity(sigs_u64.len() * 2);
    for &word in sigs_u64 {
        out.push(word as u32);
        out.push((word >> 32) as u32);
    }
    out
}
