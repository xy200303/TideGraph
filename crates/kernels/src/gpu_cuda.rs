//! Native NVIDIA CUDA compute track (`cudarc`: dynamic driver loading + NVRTC PTX compilation)
//! for DOPH 4-bit MinHash Top-K and Cosine KNN Top-K (`*_gpu_cuda_ptx`).
//!
//! Dynamically loads `nvcuda.dll` / `libcuda.so` and `nvrtc` at runtime with zero compile-time
//! `nvcc` requirement. All dynamic library probes are guarded so hosts without NVIDIA drivers
//! never panic.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use tg_core::{Error, Result, VectorTileShard};

use crate::approx_minhash::{DophSignatureShard, SIG_WORDS};
use crate::gpu_wgpu::MAX_GPU_TOPK;
use crate::topk_heap::{TopKHeapWorkspace, update_row_topk_heap_inplace};

/// Shared thread-safe NVIDIA CUDA context and compiled PTX kernel functions.
pub struct CudaSharedContext {
    /// Device ordinal 0 context handle.
    pub ctx: Arc<CudaContext>,
    doph_fn: CudaFunction,
    cosine_fn: CudaFunction,
}

static CUDA_CTX: OnceLock<std::result::Result<Arc<CudaSharedContext>, String>> = OnceLock::new();

const CUDA_TOPK_KERNELS_CU: &str = r#"
extern "C" __device__ __forceinline__ bool is_better(
    unsigned int a_dst, float a_w,
    unsigned int b_dst, float b_w
) {
    if (a_w > b_w) return true;
    if (a_w < b_w) return false;
    return a_dst < b_dst;
}

extern "C" __device__ __forceinline__ void heap_push_or_replace(
    unsigned int* out_dsts,
    float* out_weights,
    unsigned int out_base,
    unsigned int top_k,
    unsigned int* heap_len,
    unsigned int cand_dst,
    float cand_w
) {
    unsigned int cur = *heap_len;
    if (cur < top_k) {
        out_dsts[out_base + cur] = cand_dst;
        out_weights[out_base + cur] = cand_w;
        unsigned int idx = cur;
        *heap_len = cur + 1u;
        while (idx > 0u) {
            unsigned int parent = (idx - 1u) >> 1u;
            unsigned int p_dst = out_dsts[out_base + parent];
            float p_w = out_weights[out_base + parent];
            unsigned int c_dst = out_dsts[out_base + idx];
            float c_w = out_weights[out_base + idx];
            if (is_better(p_dst, p_w, c_dst, c_w)) {
                out_dsts[out_base + parent] = c_dst;
                out_weights[out_base + parent] = c_w;
                out_dsts[out_base + idx] = p_dst;
                out_weights[out_base + idx] = p_w;
                idx = parent;
            } else {
                break;
            }
        }
    } else {
        unsigned int r_dst = out_dsts[out_base];
        float r_w = out_weights[out_base];
        if (is_better(cand_dst, cand_w, r_dst, r_w)) {
            out_dsts[out_base] = cand_dst;
            out_weights[out_base] = cand_w;
            unsigned int idx = 0u;
            while (true) {
                unsigned int left = (idx << 1u) + 1u;
                if (left >= top_k) break;
                unsigned int right = left + 1u;
                unsigned int worst = left;
                if (right < top_k) {
                    if (is_better(
                        out_dsts[out_base + left], out_weights[out_base + left],
                        out_dsts[out_base + right], out_weights[out_base + right]
                    )) {
                        worst = right;
                    }
                }
                unsigned int cur_dst = out_dsts[out_base + idx];
                float cur_w = out_weights[out_base + idx];
                unsigned int w_dst = out_dsts[out_base + worst];
                float w_w = out_weights[out_base + worst];
                if (is_better(cur_dst, cur_w, w_dst, w_w)) {
                    out_dsts[out_base + idx] = w_dst;
                    out_weights[out_base + idx] = w_w;
                    out_dsts[out_base + worst] = cur_dst;
                    out_weights[out_base + worst] = cur_w;
                    idx = worst;
                } else {
                    break;
                }
            }
        }
    }
}

extern "C" __global__ void doph_topk_cuda_ptx(
    const unsigned long long* __restrict__ anchor_sigs,
    const unsigned long long* __restrict__ incoming_sigs,
    const unsigned int* __restrict__ anchor_empty,
    const unsigned int* __restrict__ incoming_empty,
    unsigned int* __restrict__ out_dsts,
    float* __restrict__ out_weights,
    unsigned int* __restrict__ out_lengths,
    unsigned int num_anchor,
    unsigned int num_incoming,
    unsigned int anchor_start_id,
    unsigned int incoming_start_id,
    unsigned int top_k,
    float threshold_tau
) {
    unsigned int local_a = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_a >= num_anchor) return;
    if (anchor_empty[local_a] != 0u) {
        out_lengths[local_a] = 0u;
        return;
    }

    unsigned long long a_words[8];
    unsigned int base_a = local_a * 8u;
    for (int k = 0; k < 8; ++k) {
        a_words[k] = anchor_sigs[base_a + k];
    }

    unsigned int global_src = anchor_start_id + local_a;
    unsigned int out_base = local_a * top_k;
    unsigned int heap_len = 0u;

    for (unsigned int local_b = 0u; local_b < num_incoming; ++local_b) {
        if (incoming_empty[local_b] != 0u) continue;
        unsigned int global_dst = incoming_start_id + local_b;
        if (global_dst == global_src) continue;

        unsigned int base_b = local_b * 8u;
        unsigned int neq_bins = 0u;
        for (int k = 0; k < 8; ++k) {
            unsigned long long diff = a_words[k] ^ incoming_sigs[base_b + k];
            unsigned long long collapsed = (diff | (diff >> 1u)) | ((diff >> 2u) | (diff >> 3u));
            neq_bins += (unsigned int)__popcll(collapsed & 0x1111111111111111ULL);
        }

        float raw_ratio = (float)(128u - neq_bins) * (1.0f / 128.0f);
        float sim = (raw_ratio - 0.0625f) * (16.0f / 15.0f);
        if (sim < 0.0f) sim = 0.0f;
        if (sim > 1.0f) sim = 1.0f;

        if (sim >= threshold_tau) {
            heap_push_or_replace(out_dsts, out_weights, out_base, top_k, &heap_len, global_dst, sim);
        }
    }

    out_lengths[local_a] = heap_len;
}

extern "C" __global__ void cosine_topk_cuda_ptx(
    const float* __restrict__ anchor_vecs,
    const float* __restrict__ incoming_vecs,
    const unsigned int* __restrict__ anchor_zero,
    const unsigned int* __restrict__ incoming_zero,
    unsigned int* __restrict__ out_dsts,
    float* __restrict__ out_weights,
    unsigned int* __restrict__ out_lengths,
    unsigned int num_anchor,
    unsigned int num_incoming,
    unsigned int anchor_start_id,
    unsigned int incoming_start_id,
    unsigned int dim,
    unsigned int top_k,
    float threshold_tau
) {
    unsigned int local_a = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_a >= num_anchor) return;
    if (anchor_zero[local_a] != 0u) {
        out_lengths[local_a] = 0u;
        return;
    }

    unsigned int global_src = anchor_start_id + local_a;
    unsigned int out_base = local_a * top_k;
    unsigned int vec_a_base = local_a * dim;
    unsigned int heap_len = 0u;

    for (unsigned int local_b = 0u; local_b < num_incoming; ++local_b) {
        if (incoming_zero[local_b] != 0u) continue;
        unsigned int global_dst = incoming_start_id + local_b;
        if (global_dst == global_src) continue;

        unsigned int vec_b_base = local_b * dim;
        float dot_val = 0.0f;
        for (unsigned int d = 0u; d < dim; ++d) {
            dot_val += anchor_vecs[vec_a_base + d] * incoming_vecs[vec_b_base + d];
        }
        if (dot_val < -1.0f) dot_val = -1.0f;
        if (dot_val > 1.0f) dot_val = 1.0f;

        if (dot_val >= threshold_tau) {
            heap_push_or_replace(out_dsts, out_weights, out_base, top_k, &heap_len, global_dst, dot_val);
        }
    }

    out_lengths[local_a] = heap_len;
}
"#;

fn init_cuda_singleton() -> std::result::Result<Arc<CudaSharedContext>, String> {
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = CudaContext::new(0)
            .map_err(|e| format!("failed to open NVIDIA CUDA device 0: {:?}", e))?;
        let ptx = compile_ptx(CUDA_TOPK_KERNELS_CU)
            .map_err(|e| format!("CUDA NVRTC PTX compilation failed: {:?}", e))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("failed to load CUDA PTX module: {:?}", e))?;
        let doph_fn = module
            .load_function("doph_topk_cuda_ptx")
            .map_err(|e| format!("missing symbol doph_topk_cuda_ptx: {:?}", e))?;
        let cosine_fn = module
            .load_function("cosine_topk_cuda_ptx")
            .map_err(|e| format!("missing symbol cosine_topk_cuda_ptx: {:?}", e))?;

        Ok(Arc::new(CudaSharedContext {
            ctx,
            doph_fn,
            cosine_fn,
        }))
    }))
    .unwrap_or_else(|_| {
        Err("NVIDIA CUDA driver (nvcuda/libcuda) or NVRTC dynamic library is not present on this host".into())
    })
}

/// Acquire the process-wide cached NVIDIA [`CudaSharedContext`].
pub fn shared_cuda_context() -> Result<Arc<CudaSharedContext>> {
    match CUDA_CTX.get_or_init(init_cuda_singleton) {
        Ok(c) => Ok(Arc::clone(c)),
        Err(reason) => Err(Error::BackendNotAvailable {
            backend: "cuda".into(),
            reason: reason.clone(),
        }),
    }
}

/// Probe whether an NVIDIA CUDA device + dynamic driver/NVRTC runtime is physically usable.
pub fn has_cuda_device() -> bool {
    shared_cuda_context().is_ok()
}

/// Execute fused DOPH 4-bit MinHash Top-K directly via native NVIDIA CUDA PTX (`*_gpu_cuda_ptx`).
pub fn minhash_topk_gpu_cuda_ptx_inplace(
    anchor_sigs: &DophSignatureShard,
    incoming_sigs: &DophSignatureShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "cuda".into(),
            algorithm: "build_minhash".into(),
            reason: format!(
                "CUDA Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if anchor_sigs.num_nodes == 0 || incoming_sigs.num_nodes == 0 {
        return Ok(());
    }
    debug_assert_eq!(
        anchor_sigs.signatures.len(),
        anchor_sigs.num_nodes * SIG_WORDS
    );

    let cuda = shared_cuda_context()?;
    let stream = cuda.ctx.default_stream();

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

    let map_drv = |e: cudarc::driver::DriverError| Error::BackendNotAvailable {
        backend: "cuda".into(),
        reason: format!("CUDA driver memory/launch error: {:?}", e),
    };

    let d_anchor = stream
        .clone_htod(&anchor_sigs.signatures)
        .map_err(map_drv)?;
    let d_incoming = stream
        .clone_htod(&incoming_sigs.signatures)
        .map_err(map_drv)?;
    let d_a_empty = stream.clone_htod(&anchor_empty_u32).map_err(map_drv)?;
    let d_b_empty = stream.clone_htod(&incoming_empty_u32).map_err(map_drv)?;

    let total_slots = anchor_sigs.num_nodes * workspace.top_k;
    let mut d_out_dsts = stream.alloc_zeros::<u32>(total_slots).map_err(map_drv)?;
    let mut d_out_weights = stream.alloc_zeros::<f32>(total_slots).map_err(map_drv)?;
    let mut d_out_lens = stream
        .alloc_zeros::<u32>(anchor_sigs.num_nodes)
        .map_err(map_drv)?;

    let n_a = anchor_sigs.num_nodes as u32;
    let n_b = incoming_sigs.num_nodes as u32;
    let a_start = anchor_sigs.start_node_id;
    let b_start = incoming_sigs.start_node_id;
    let top_k_u32 = workspace.top_k as u32;
    let cfg = LaunchConfig::for_num_elems(n_a);

    // SAFETY: All device pointers match the compiled PTX parameter signature and stay alive until `clone_dtoh` synchronizes.
    unsafe {
        stream
            .launch_builder(&cuda.doph_fn)
            .arg(&d_anchor)
            .arg(&d_incoming)
            .arg(&d_a_empty)
            .arg(&d_b_empty)
            .arg(&mut d_out_dsts)
            .arg(&mut d_out_weights)
            .arg(&mut d_out_lens)
            .arg(&n_a)
            .arg(&n_b)
            .arg(&a_start)
            .arg(&b_start)
            .arg(&top_k_u32)
            .arg(&threshold_tau)
            .launch(cfg)
    }
    .map_err(map_drv)?;

    let h_dsts = stream.clone_dtoh(&d_out_dsts).map_err(map_drv)?;
    let h_weights = stream.clone_dtoh(&d_out_weights).map_err(map_drv)?;
    let h_lens = stream.clone_dtoh(&d_out_lens).map_err(map_drv)?;

    merge_host_gpu_topk(
        &h_dsts,
        &h_weights,
        &h_lens,
        anchor_sigs.num_nodes,
        anchor_sigs.start_node_id,
        threshold_tau,
        workspace,
    );
    Ok(())
}

/// Execute fused Cosine KNN Top-K directly via native NVIDIA CUDA PTX (`*_gpu_cuda_ptx`).
pub fn cosine_knn_topk_gpu_cuda_ptx_inplace(
    anchor: &VectorTileShard,
    incoming: &VectorTileShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "cuda".into(),
            algorithm: "build_cosine_knn".into(),
            reason: format!(
                "CUDA Top-K kernel supports top_k <= {}, got {}",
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

    let cuda = shared_cuda_context()?;
    let stream = cuda.ctx.default_stream();

    let anchor_zero_u32: Vec<u32> = anchor.is_zero_vec.iter().map(|&b| u32::from(b)).collect();
    let incoming_zero_u32: Vec<u32> = incoming.is_zero_vec.iter().map(|&b| u32::from(b)).collect();

    let map_drv = |e: cudarc::driver::DriverError| Error::BackendNotAvailable {
        backend: "cuda".into(),
        reason: format!("CUDA driver memory/launch error: {:?}", e),
    };

    let d_anchor = stream
        .clone_htod(&anchor.normalized_data)
        .map_err(map_drv)?;
    let d_incoming = stream
        .clone_htod(&incoming.normalized_data)
        .map_err(map_drv)?;
    let d_a_zero = stream.clone_htod(&anchor_zero_u32).map_err(map_drv)?;
    let d_b_zero = stream.clone_htod(&incoming_zero_u32).map_err(map_drv)?;

    let total_slots = anchor.num_nodes * workspace.top_k;
    let mut d_out_dsts = stream.alloc_zeros::<u32>(total_slots).map_err(map_drv)?;
    let mut d_out_weights = stream.alloc_zeros::<f32>(total_slots).map_err(map_drv)?;
    let mut d_out_lens = stream
        .alloc_zeros::<u32>(anchor.num_nodes)
        .map_err(map_drv)?;

    let n_a = anchor.num_nodes as u32;
    let n_b = incoming.num_nodes as u32;
    let a_start = anchor.start_node_id;
    let b_start = incoming.start_node_id;
    let dim_u32 = anchor.dim as u32;
    let top_k_u32 = workspace.top_k as u32;
    let cfg = LaunchConfig::for_num_elems(n_a);

    // SAFETY: All device slices match the compiled PTX kernel parameter types and lengths.
    unsafe {
        stream
            .launch_builder(&cuda.cosine_fn)
            .arg(&d_anchor)
            .arg(&d_incoming)
            .arg(&d_a_zero)
            .arg(&d_b_zero)
            .arg(&mut d_out_dsts)
            .arg(&mut d_out_weights)
            .arg(&mut d_out_lens)
            .arg(&n_a)
            .arg(&n_b)
            .arg(&a_start)
            .arg(&b_start)
            .arg(&dim_u32)
            .arg(&top_k_u32)
            .arg(&threshold_tau)
            .launch(cfg)
    }
    .map_err(map_drv)?;

    let h_dsts = stream.clone_dtoh(&d_out_dsts).map_err(map_drv)?;
    let h_weights = stream.clone_dtoh(&d_out_weights).map_err(map_drv)?;
    let h_lens = stream.clone_dtoh(&d_out_lens).map_err(map_drv)?;

    merge_host_gpu_topk(
        &h_dsts,
        &h_weights,
        &h_lens,
        anchor.num_nodes,
        anchor.start_node_id,
        threshold_tau,
        workspace,
    );
    Ok(())
}

fn merge_host_gpu_topk(
    h_dsts: &[u32],
    h_weights: &[f32],
    h_lens: &[u32],
    num_anchor: usize,
    anchor_start_id: u32,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) {
    let top_k = workspace.top_k;
    let (entries, lengths) = workspace.row_slices_mut();

    for local_a in 0..num_anchor {
        let count = (h_lens[local_a] as usize).min(top_k);
        let row_heap = &mut entries[(local_a * top_k)..((local_a + 1) * top_k)];
        let row_len = &mut lengths[local_a];
        let global_src = anchor_start_id + (local_a as u32);
        let base = local_a * top_k;
        for slot in 0..count {
            update_row_topk_heap_inplace(
                top_k,
                row_heap,
                row_len,
                global_src,
                h_dsts[base + slot],
                h_weights[base + slot],
                threshold_tau,
            );
        }
    }
}
