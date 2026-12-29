//! True out-of-core streaming GPU graph analytics (`*_ooc_gpu_wgpu`) for [`DiskGraphCatalog`].
//!
//! Keeps only $O(N)$ vertex state vectors in VRAM and streams CSR chunks from disk through a
//! 2-slot Ping-Pong sliding window (`catalog.stream_chunks_ping_pong`), never calling
//! `catalog.materialize_in_memory()`.

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use tg_backend::{HitsResult, PageRankResult, UNREACHABLE_HOP};
use tg_core::{CsrChunk, DiskGraphCatalog, Error, Result};
use tg_kernels_gpu::gpu_wgpu::{WgpuSharedContext, shared_wgpu_context};
use wgpu::util::DeviceExt;

use crate::gpu_analytics::{
    WGSL_SV_JUMP_SHADER, dispatch_threads_2d, normalize_host_l2, read_back_f32, read_back_u32,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OocChunkParams {
    start_node: u32,
    chunk_nodes: u32,
    param_a: u32,
    param_b: u32,
}

const WGSL_OOC_PUSH_SPMV_SHADER: &str = r#"
struct Params {
    start_node: u32,
    chunk_nodes: u32,
    alpha_bits: u32,
    use_norm_w: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read> chunk_weights: array<f32>;
@group(0) @binding(4) var<storage, read> cur_vec: array<f32>;
@group(0) @binding(5) var<storage, read> inv_out_w: array<f32>;
@group(0) @binding(6) var<storage, read_write> accum_bits: array<atomic<u32>>;

fn atomic_add_f32(dst: u32, delta: f32) {
    if (delta == 0.0) {
        return;
    }
    var old_bits = atomicLoad(&accum_bits[dst]);
    loop {
        let sum = bitcast<f32>(old_bits) + delta;
        let new_bits = bitcast<u32>(sum);
        let res = atomicCompareExchangeWeak(&accum_bits[dst], old_bits, new_bits);
        if (res.exchanged) {
            break;
        }
        old_bits = res.old_value;
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let u = params.start_node + local_u;
    let alpha = bitcast<f32>(params.alpha_bits);
    var scale = alpha * cur_vec[u];
    if (params.use_norm_w != 0u) {
        scale = scale * inv_out_w[u];
    }
    if (scale == 0.0) {
        return;
    }
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        atomic_add_f32(chunk_indices[pos], scale * chunk_weights[pos]);
    }
}
"#;

const WGSL_OOC_PULL_CHUNK_SHADER: &str = r#"
struct Params {
    start_node: u32,
    chunk_nodes: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read> chunk_weights: array<f32>;
@group(0) @binding(4) var<storage, read> auth_vec: array<f32>;
@group(0) @binding(5) var<storage, read_write> hub_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    var acc: f32 = 0.0;
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        acc = acc + chunk_weights[pos] * auth_vec[chunk_indices[pos]];
    }
    hub_out[params.start_node + local_u] = acc;
}
"#;

const WGSL_OOC_PUSH_BFS_SHADER: &str = r#"
struct Params {
    start_node: u32,
    chunk_nodes: u32,
    cur_depth: u32,
    pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> dist: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let u = params.start_node + local_u;
    if (atomicLoad(&dist[u]) != params.cur_depth) {
        return;
    }
    let next_d = params.cur_depth + 1u;
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let v = chunk_indices[pos];
        let old = atomicMin(&dist[v], next_d);
        if (old > next_d) {
            atomicStore(&changed_flag[0], 1u);
        }
    }
}
"#;

const WGSL_OOC_PUSH_SSSP_SHADER: &str = r#"
struct Params {
    start_node: u32,
    chunk_nodes: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read> chunk_weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> dist_bits: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let u = params.start_node + local_u;
    let du = bitcast<f32>(atomicLoad(&dist_bits[u]));
    if (bitcast<u32>(du) == 0x7f800000u) {
        return;
    }
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let v = chunk_indices[pos];
        let cand = du + chunk_weights[pos];
        var old_bits = atomicLoad(&dist_bits[v]);
        loop {
            let old_val = bitcast<f32>(old_bits);
            if (!(cand < old_val)) {
                break;
            }
            let res = atomicCompareExchangeWeak(&dist_bits[v], old_bits, bitcast<u32>(cand));
            if (res.exchanged) {
                atomicStore(&changed_flag[0], 1u);
                break;
            }
            old_bits = res.old_value;
        }
    }
}
"#;

const WGSL_OOC_SV_HOOK_SHADER: &str = r#"
struct Params {
    start_node: u32,
    chunk_nodes: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> chunk_indptr: array<u32>;
@group(0) @binding(2) var<storage, read> chunk_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> parents: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> changed_flag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_u = gid.y * (65535u * 64u) + gid.x;
    if (local_u >= params.chunk_nodes) {
        return;
    }
    let u = params.start_node + local_u;
    let s = chunk_indptr[local_u];
    let e = chunk_indptr[local_u + 1u];
    for (var pos: u32 = s; pos < e; pos = pos + 1u) {
        let v = chunk_indices[pos];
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

struct OocGpuPipelines {
    push_spmv: wgpu::ComputePipeline,
    pull_chunk: wgpu::ComputePipeline,
    push_bfs: wgpu::ComputePipeline,
    push_sssp: wgpu::ComputePipeline,
    sv_hook: wgpu::ComputePipeline,
    sv_jump: wgpu::ComputePipeline,
}

static OOC_PIPELINES: OnceLock<OocGpuPipelines> = OnceLock::new();

fn ooc_pipelines(ctx: &WgpuSharedContext) -> &'static OocGpuPipelines {
    OOC_PIPELINES.get_or_init(|| {
        let device = &ctx.device;
        let make = |label: &str, wgsl: &str| {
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
        OocGpuPipelines {
            push_spmv: make("ooc_push_spmv", WGSL_OOC_PUSH_SPMV_SHADER),
            pull_chunk: make("ooc_pull_chunk", WGSL_OOC_PULL_CHUNK_SHADER),
            push_bfs: make("ooc_push_bfs", WGSL_OOC_PUSH_BFS_SHADER),
            push_sssp: make("ooc_push_sssp", WGSL_OOC_PUSH_SSSP_SHADER),
            sv_hook: make("ooc_sv_hook", WGSL_OOC_SV_HOOK_SHADER),
            sv_jump: make("ooc_sv_jump", WGSL_SV_JUMP_SHADER),
        }
    })
}

fn upload_chunk_buffers(
    device: &wgpu::Device,
    chunk: &CsrChunk,
    with_weights: bool,
) -> Result<(wgpu::Buffer, wgpu::Buffer, Option<wgpu::Buffer>)> {
    if chunk.indices.len() > (u32::MAX as usize) {
        return Err(Error::BackendUnsupported {
            backend: "gpu".into(),
            algorithm: "ooc_stream_chunk".into(),
            reason: "single disk chunk exceeds 4B edges; reduce chunk_nodes".into(),
        });
    }
    let indptr_u32: Vec<u32> = chunk.indptr.iter().map(|&x| x as u32).collect();
    let ip_buf = crate::upload_topology(device, "ooc_chunk_indptr", &indptr_u32);
    let idx_buf = crate::upload_topology(device, "ooc_chunk_indices", &chunk.indices);
    let w_buf =
        with_weights.then(|| crate::upload_topology(device, "ooc_chunk_weights", &chunk.weights));
    Ok((ip_buf, idx_buf, w_buf))
}

fn scan_out_weight_sums(catalog: &DiskGraphCatalog) -> Result<(Vec<f32>, Vec<f32>)> {
    let n = catalog.num_nodes;
    let mut out_sums = vec![0.0_f32; n];
    catalog.stream_chunks_ping_pong(|c| {
        for local_u in 0..c.num_nodes {
            let s = c.indptr[local_u] as usize;
            let e = c.indptr[local_u + 1] as usize;
            out_sums[c.start_node + local_u] = c.weights[s..e].iter().copied().sum();
        }
        Ok(())
    })?;
    let inv_out: Vec<f32> = out_sums
        .iter()
        .map(|&ow| if ow > 0.0 { 1.0 / ow } else { 0.0 })
        .collect();
    Ok((out_sums, inv_out))
}

#[allow(clippy::too_many_arguments)]
fn run_ooc_push_spmv_step(
    ctx: &WgpuSharedContext,
    pipes: &OocGpuPipelines,
    catalog: &DiskGraphCatalog,
    cur_vec: &[f32],
    base_init: &[f32],
    inv_out_buf: &wgpu::Buffer,
    alpha: f32,
    use_norm_w: bool,
) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    let device = &ctx.device;
    let queue = &ctx.queue;
    let byte_len = (n * std::mem::size_of::<f32>()) as u64;

    let cur_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_cur_vec"),
        contents: bytemuck::cast_slice(cur_vec),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let accum_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_accum_bits"),
        contents: bytemuck::cast_slice(base_init),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    catalog.stream_chunks_ping_pong(|chunk| {
        if chunk.num_nodes == 0 || chunk.indices.is_empty() {
            return Ok(());
        }
        let (ip_buf, idx_buf, w_buf_opt) = upload_chunk_buffers(device, &chunk, true)?;
        let Some(w_buf) = w_buf_opt else {
            return Ok(());
        };
        let params = OocChunkParams {
            start_node: chunk.start_node as u32,
            chunk_nodes: chunk.num_nodes as u32,
            param_a: alpha.to_bits(),
            param_b: u32::from(use_norm_w),
        };
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_spmv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ooc_spmv_bg"),
            layout: &pipes.push_spmv.get_bind_group_layout(0),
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
                    resource: inv_out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: accum_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_spmv_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ooc_spmv_pass"),
                timestamp_writes: None,
            });
            let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
            cpass.set_pipeline(&pipes.push_spmv);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(wx, wy, 1);
        }
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        Ok(())
    })?;

    let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_spmv_stage"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_spmv_copy"),
    });
    enc.copy_buffer_to_buffer(&accum_buf, 0, &stage_buf, 0, byte_len);
    queue.submit(Some(enc.finish()));
    read_back_f32(device, &stage_buf)
}

/// Out-of-core streaming GPU PageRank & Personalized PageRank (`*_ooc_gpu_wgpu`).
pub fn pagerank_or_ppr_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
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
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let output = catalog.resource_budget().reserve_output::<f32>(n)?;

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

    let ctx = shared_wgpu_context()?;
    let pipes = ooc_pipelines(&ctx);
    let (out_sums, inv_out) = scan_out_weight_sums(catalog)?;
    let inv_out_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_inv_out"),
            contents: bytemuck::cast_slice(&inv_out),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let inv_n = 1.0 / (n as f32);
    let mut cur = match &tp_vec {
        Some(tv) => tv.clone(),
        None => vec![inv_n; n],
    };
    let mut base_init = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        let dangling_sum: f32 = cur
            .iter()
            .zip(out_sums.iter())
            .map(|(&p, &ow)| if ow <= 0.0 { p } else { 0.0 })
            .sum();
        let restart_mass = (1.0 - alpha) + alpha * dangling_sum;
        match &tp_vec {
            Some(tv) => {
                for i in 0..n {
                    base_init[i] = restart_mass * tv[i];
                }
            }
            None => base_init.fill(restart_mass * inv_n),
        }

        let next = run_ooc_push_spmv_step(
            &ctx,
            pipes,
            catalog,
            &cur,
            &base_init,
            &inv_out_buf,
            alpha,
            true,
        )?;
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

/// Out-of-core streaming GPU Eigenvector Centrality (`*_ooc_gpu_wgpu`).
pub fn eigenvector_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let output = catalog.resource_budget().reserve_output::<f32>(n)?;
    let ctx = shared_wgpu_context()?;
    let pipes = ooc_pipelines(&ctx);
    let dummy_inv_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_dummy_inv"),
            contents: bytemuck::bytes_of(&0.0_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let init = 1.0 / (n as f32).sqrt();
    let mut cur = vec![init; n];
    let zero_base = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        let mut next = run_ooc_push_spmv_step(
            &ctx,
            pipes,
            catalog,
            &cur,
            &zero_base,
            &dummy_inv_buf,
            1.0,
            false,
        )?;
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

/// Out-of-core streaming GPU Katz Centrality (`*_ooc_gpu_wgpu`).
pub fn katz_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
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
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(PageRankResult {
            scores: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let output = catalog.resource_budget().reserve_output::<f32>(n)?;
    let ctx = shared_wgpu_context()?;
    let pipes = ooc_pipelines(&ctx);
    let dummy_inv_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_dummy_inv"),
            contents: bytemuck::bytes_of(&0.0_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let mut cur = vec![0.0_f32; n];
    let beta_base = vec![beta; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        let next = run_ooc_push_spmv_step(
            &ctx,
            pipes,
            catalog,
            &cur,
            &beta_base,
            &dummy_inv_buf,
            alpha,
            false,
        )?;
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

    normalize_host_l2(&mut cur);
    Ok(PageRankResult {
        scores: output.into_buffer(cur)?,
        iterations,
        residual_l1: residual,
    })
}

/// Out-of-core streaming GPU HITS (`*_ooc_gpu_wgpu`).
pub fn hits_ooc_gpu_wgpu(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
    tol: f32,
) -> Result<HitsResult> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(HitsResult {
            hubs: Default::default(),
            authorities: Default::default(),
            iterations: 0,
            residual_l1: 0.0,
        });
    }
    let mut quota = catalog.resource_budget().reserve_output::<[f32; 2]>(n)?;
    let ctx = shared_wgpu_context()?;
    let pipes = ooc_pipelines(&ctx);
    let device = &ctx.device;
    let queue = &ctx.queue;
    let byte_len = (n * std::mem::size_of::<f32>()) as u64;
    let dummy_inv_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_dummy_inv"),
        contents: bytemuck::bytes_of(&0.0_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let init = 1.0 / (n as f32).sqrt();
    let mut hubs = vec![init; n];
    let mut auth = vec![init; n];
    let zero_base = vec![0.0_f32; n];
    let mut iterations = 0_u32;
    let mut residual = f32::MAX;

    for iter in 0..max_iters.max(1) {
        // 1. Authority step: next_auth = A^T * hubs via chunked Push SpMV
        let mut next_auth = run_ooc_push_spmv_step(
            &ctx,
            pipes,
            catalog,
            &hubs,
            &zero_base,
            &dummy_inv_buf,
            1.0,
            false,
        )?;
        normalize_host_l2(&mut next_auth);

        // 2. Hub step: next_hubs = A * next_auth via lock-free chunked Pull CSR
        let auth_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_auth_vec"),
            contents: bytemuck::cast_slice(&next_auth),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hub_out_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_hub_out"),
            contents: bytemuck::cast_slice(&zero_base),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if chunk.num_nodes == 0 {
                return Ok(());
            }
            let (ip_buf, idx_buf, w_buf_opt) = upload_chunk_buffers(device, &chunk, true)?;
            let Some(w_buf) = w_buf_opt else {
                return Ok(());
            };
            let params = OocChunkParams {
                start_node: chunk.start_node as u32,
                chunk_nodes: chunk.num_nodes as u32,
                param_a: 0,
                param_b: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ooc_hub_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_hub_bg"),
                layout: &pipes.pull_chunk.get_bind_group_layout(0),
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
                        resource: auth_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: hub_out_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_hub_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_hub_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(&pipes.pull_chunk);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ooc_hub_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_hub_copy"),
        });
        enc.copy_buffer_to_buffer(&hub_out_buf, 0, &stage_buf, 0, byte_len);
        queue.submit(Some(enc.finish()));
        let mut next_hubs = read_back_f32(device, &stage_buf)?;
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

/// Out-of-core streaming GPU BFS (`*_ooc_gpu_wgpu`).
pub fn bfs_ooc_gpu_wgpu(catalog: &DiskGraphCatalog, source: u32) -> Result<Vec<u32>> {
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "BFS source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut init_dist = vec![UNREACHABLE_HOP; n];
    init_dist[source as usize] = 0;
    if catalog.num_edges == 0 {
        return Ok(init_dist);
    }

    let ctx = shared_wgpu_context()?;
    let pipes = ooc_pipelines(&ctx);
    let device = &ctx.device;
    let queue = &ctx.queue;
    let dist_bytes = (n * std::mem::size_of::<u32>()) as u64;

    let dist_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_bfs_dist"),
        contents: bytemuck::cast_slice(&init_dist),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_bfs_flag_stage"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    for depth in 0..(n as u32) {
        let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_bfs_flag"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if chunk.num_nodes == 0 || chunk.indices.is_empty() {
                return Ok(());
            }
            let (ip_buf, idx_buf, _) = upload_chunk_buffers(device, &chunk, false)?;
            let params = OocChunkParams {
                start_node: chunk.start_node as u32,
                chunk_nodes: chunk.num_nodes as u32,
                param_a: depth,
                param_b: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ooc_bfs_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_bfs_bg"),
                layout: &pipes.push_bfs.get_bind_group_layout(0),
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
                        resource: dist_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_bfs_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_bfs_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(&pipes.push_bfs);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_bfs_flag_copy"),
        });
        enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
        queue.submit(Some(enc.finish()));
        let changed = read_back_u32(device, &flag_stage)?;
        if changed.first().copied().unwrap_or(0) == 0 {
            break;
        }
    }

    let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_bfs_out_stage"),
        size: dist_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_bfs_copy_out"),
    });
    enc.copy_buffer_to_buffer(&dist_buf, 0, &out_stage, 0, dist_bytes);
    queue.submit(Some(enc.finish()));
    read_back_u32(device, &out_stage)
}

/// Out-of-core streaming GPU SSSP (`*_ooc_gpu_wgpu`).
pub fn sssp_ooc_gpu_wgpu(catalog: &DiskGraphCatalog, source: u32) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "SSSP source {} >= num_nodes {}",
            source, n
        )));
    }
    let _output = catalog.resource_budget().reserve_output::<f32>(n)?;
    let mut init_dist = crate::gpu_analytics::memory::staging(n)?;
    init_dist.resize(n, f32::INFINITY);
    init_dist[source as usize] = 0.0;
    if catalog.num_edges == 0 {
        return Ok(init_dist);
    }

    let ctx = shared_wgpu_context()?;
    let workspace = crate::gpu_analytics::memory::DiskFrontier::begin(&ctx, catalog, "sssp", 0)?;
    let pipes = ooc_pipelines(&ctx);
    let device = &ctx.device;
    let queue = &ctx.queue;
    let dist_bytes = (n * std::mem::size_of::<f32>()) as u64;

    let dist_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_sssp_dist"),
        contents: bytemuck::cast_slice(&init_dist),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    drop(init_dist);
    let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_sssp_flag_stage"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    for step in 0..n {
        let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_sssp_flag"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if step == 0 {
                for &w in &chunk.weights {
                    if w < 0.0 || !w.is_finite() {
                        return Err(Error::InvalidArgument(
                            "SSSP requires finite non-negative edge weights".into(),
                        ));
                    }
                }
            }
            if chunk.num_nodes == 0 || chunk.indices.is_empty() {
                return Ok(());
            }
            let _upload =
                workspace.admit(&chunk, size_of::<OocChunkParams>(), chunk.weights.len())?;
            let (ip_buf, idx_buf, w_buf_opt) = upload_chunk_buffers(device, &chunk, true)?;
            let Some(w_buf) = w_buf_opt else {
                return Ok(());
            };
            let params = OocChunkParams {
                start_node: chunk.start_node as u32,
                chunk_nodes: chunk.num_nodes as u32,
                param_a: 0,
                param_b: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ooc_sssp_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_sssp_bg"),
                layout: &pipes.push_sssp.get_bind_group_layout(0),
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
                        resource: dist_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_sssp_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_sssp_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(&pipes.push_sssp);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_sssp_flag_copy"),
        });
        enc.copy_buffer_to_buffer(&flag_buf, 0, &flag_stage, 0, 4);
        queue.submit(Some(enc.finish()));
        let changed = read_back_u32(device, &flag_stage)?;
        if changed.first().copied().unwrap_or(0) == 0 {
            break;
        }
    }

    let out_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_sssp_out_stage"),
        size: dist_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_sssp_copy_out"),
    });
    enc.copy_buffer_to_buffer(&dist_buf, 0, &out_stage, 0, dist_bytes);
    queue.submit(Some(enc.finish()));
    read_back_f32(device, &out_stage)
}

/// Out-of-core streaming GPU Shiloach-Vishkin WCC (`*_ooc_gpu_wgpu`).
pub fn wcc_ooc_gpu_wgpu(catalog: &DiskGraphCatalog) -> Result<Vec<u32>> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    let ctx = shared_wgpu_context()?;
    let uniform_bytes = size_of::<OocChunkParams>();
    let workspace = (catalog.num_edges > 0)
        .then(|| {
            crate::gpu_analytics::memory::DiskFrontier::begin(&ctx, catalog, "wcc", uniform_bytes)
        })
        .transpose()?;
    let mut init_parents = crate::gpu_analytics::memory::staging(n)?;
    init_parents.extend(0..n as u32);
    let Some(workspace) = workspace else {
        return Ok(init_parents);
    };
    let pipes = ooc_pipelines(&ctx);
    let device = &ctx.device;
    let queue = &ctx.queue;
    let byte_len = (n * std::mem::size_of::<u32>()) as u64;

    let parents_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_sv_parents"),
        contents: bytemuck::cast_slice(&init_parents),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    drop(init_parents);
    let jump_params = OocChunkParams {
        start_node: n as u32,
        chunk_nodes: 0,
        param_a: 0,
        param_b: 0,
    };
    let jump_param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ooc_sv_jump_params"),
        contents: bytemuck::bytes_of(&jump_params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let jump_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ooc_sv_jump_bg"),
        layout: &pipes.sv_jump.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: jump_param_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: parents_buf.as_entire_binding(),
            },
        ],
    });
    let flag_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ooc_sv_flag_stage"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let (jwx, jwy) = dispatch_threads_2d(n, 64);
    let jump_rounds = ((n as f32).log2().ceil() as usize).max(2);

    // A successful hook lowers an ID. Require a complete, unchanged round.
    loop {
        let flag_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ooc_sv_flag"),
            contents: bytemuck::bytes_of(&0_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        catalog.stream_chunks_ping_pong(|chunk| {
            if chunk.num_nodes == 0 || chunk.indices.is_empty() {
                return Ok(());
            }
            let _upload = workspace.admit(&chunk, uniform_bytes, 0)?;
            let (ip_buf, idx_buf, _) = upload_chunk_buffers(device, &chunk, false)?;
            let params = OocChunkParams {
                start_node: chunk.start_node as u32,
                chunk_nodes: chunk.num_nodes as u32,
                param_a: 0,
                param_b: 0,
            };
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ooc_sv_hook_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ooc_sv_hook_bg"),
                layout: &pipes.sv_hook.get_bind_group_layout(0),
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
                        resource: parents_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: flag_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ooc_sv_hook_enc"),
            });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ooc_sv_hook_pass"),
                    timestamp_writes: None,
                });
                let (wx, wy) = dispatch_threads_2d(chunk.num_nodes, 64);
                cpass.set_pipeline(&pipes.sv_hook);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wx, wy, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Ok(())
        })?;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ooc_sv_jump_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ooc_sv_jump_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.sv_jump);
            cpass.set_bind_group(0, &jump_bg, &[]);
            for _ in 0..jump_rounds {
                cpass.dispatch_workgroups(jwx, jwy, 1);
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
        label: Some("ooc_sv_out_stage"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ooc_sv_copy_out"),
    });
    enc.copy_buffer_to_buffer(&parents_buf, 0, &out_stage, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let mut parents = read_back_u32(device, &out_stage)?;
    tg_backend::wcc::compact(&mut parents, &Default::default())?;
    Ok(parents)
}
