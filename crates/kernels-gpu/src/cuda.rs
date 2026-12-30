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
use tg_core::{EntityTileShard, Error, Result, VectorTileShard};

use crate::wgpu::{MAX_GPU_TOPK, PreparedJaccardBuffers, prepare_jaccard_gpu_buffers};
use tg_backend::{
    DophSignatureShard, SIG_WORDS, TopKHeapWorkspace, pack_f16x2_rows, update_row_topk_heap_inplace,
};

/// Shared thread-safe NVIDIA CUDA context and compiled PTX kernel functions.
pub struct CudaSharedContext {
    /// Device ordinal 0 context handle.
    pub ctx: Arc<CudaContext>,
    doph_fn: CudaFunction,
    cosine_fn: CudaFunction,
    cosine_f16_fn: CudaFunction,
    jaccard_fn: CudaFunction,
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

extern "C" __device__ __forceinline__ float decode_f16_bits_cuda(unsigned int h) {
    unsigned int sign = (h & 0x8000u) << 16;
    unsigned int exp = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x03FFu;
    unsigned int out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            unsigned int m = mant;
            int e = 127 - 14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e -= 1;
            }
            m &= 0x03FFu;
            out_bits = sign | ((unsigned int)e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    return __uint_as_float(out_bits);
}

extern "C" __global__ void cosine_f16_topk_cuda_ptx(
    const unsigned int* __restrict__ anchor_f16x2,
    const unsigned int* __restrict__ incoming_f16x2,
    const unsigned int* __restrict__ anchor_zero,
    const unsigned int* __restrict__ incoming_zero,
    unsigned int* __restrict__ out_dsts,
    float* __restrict__ out_weights,
    unsigned int* __restrict__ out_lengths,
    unsigned int num_anchor,
    unsigned int num_incoming,
    unsigned int anchor_start_id,
    unsigned int incoming_start_id,
    unsigned int words_per_vec,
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
    unsigned int vec_a_base = local_a * words_per_vec;
    unsigned int heap_len = 0u;

    for (unsigned int local_b = 0u; local_b < num_incoming; ++local_b) {
        if (incoming_zero[local_b] != 0u) continue;
        unsigned int global_dst = incoming_start_id + local_b;
        if (global_dst == global_src) continue;

        unsigned int vec_b_base = local_b * words_per_vec;
        float dot_val = 0.0f;
        for (unsigned int w = 0u; w < words_per_vec; ++w) {
            unsigned int pa = anchor_f16x2[vec_a_base + w];
            unsigned int pb = incoming_f16x2[vec_b_base + w];
            float ax = decode_f16_bits_cuda(pa & 0xFFFFu);
            float ay = decode_f16_bits_cuda(pa >> 16);
            float bx = decode_f16_bits_cuda(pb & 0xFFFFu);
            float by = decode_f16_bits_cuda(pb >> 16);
            dot_val += ax * bx + ay * by;
        }
        if (dot_val < -1.0f) dot_val = -1.0f;
        if (dot_val > 1.0f) dot_val = 1.0f;

        if (dot_val >= threshold_tau) {
            heap_push_or_replace(out_dsts, out_weights, out_base, top_k, &heap_len, global_dst, dot_val);
        }
    }

    out_lengths[local_a] = heap_len;
}

extern "C" __global__ void jaccard_topk_cuda_ptx(
    const unsigned int* __restrict__ anchor_meta,
    const unsigned int* __restrict__ anchor_indices,
    const unsigned int* __restrict__ incoming_meta,
    const unsigned int* __restrict__ incoming_indices,
    const float* __restrict__ idf_weights,
    const unsigned int* __restrict__ inv_flat,
    unsigned int* __restrict__ out_dsts,
    float* __restrict__ out_weights,
    unsigned int* __restrict__ out_lengths,
    unsigned int num_anchor,
    unsigned int anchor_start_id,
    unsigned int incoming_start_id,
    unsigned int postings_offset,
    unsigned int top_k,
    float threshold_tau
) {
    unsigned int local_a = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_a >= num_anchor) return;

    unsigned int ma_base = local_a * 4u;
    unsigned int a_start = anchor_meta[ma_base];
    unsigned int a_end = anchor_meta[ma_base + 1u];
    unsigned int a_prefix_end = anchor_meta[ma_base + 2u];
    float w_a = __uint_as_float(anchor_meta[ma_base + 3u]);

    if (a_start >= a_end || w_a <= 0.0f) {
        out_lengths[local_a] = 0u;
        return;
    }

    unsigned int global_src = anchor_start_id + local_a;
    unsigned int out_base = local_a * top_k;
    float min_w_b = threshold_tau * w_a - 1e-5f;
    float max_w_b = (threshold_tau > 1e-6f) ? ((w_a / threshold_tau) + 1e-5f) : 3.4e38f;
    unsigned int heap_len = 0u;

    for (unsigned int p_pos = a_start; p_pos < a_prefix_end; ++p_pos) {
        unsigned int trigger_eid = anchor_indices[p_pos];
        unsigned int inv_s = postings_offset + inv_flat[trigger_eid];
        unsigned int inv_e = postings_offset + inv_flat[trigger_eid + 1u];

        for (unsigned int inv_pos = inv_s; inv_pos < inv_e; ++inv_pos) {
            unsigned int local_b = inv_flat[inv_pos];
            unsigned int global_dst = incoming_start_id + local_b;
            if (global_dst == global_src) continue;

            unsigned int mb_base = local_b * 4u;
            unsigned int b_start = incoming_meta[mb_base];
            unsigned int b_end = incoming_meta[mb_base + 1u];
            float w_b = __uint_as_float(incoming_meta[mb_base + 3u]);
            if (w_b < min_w_b || w_b > max_w_b) continue;

            float effective_tau = threshold_tau;
            if (heap_len == top_k) {
                float cur_min_w = out_weights[out_base];
                if (cur_min_w > effective_tau) effective_tau = cur_min_w;
            }
            float min_req_overlap = (effective_tau / (1.0f + effective_tau)) * (w_a + w_b) - 1e-6f;

            unsigned int i = a_start;
            unsigned int j = b_start;
            float overlap = 0.0f;
            float rem_a = w_a;
            float rem_b = w_b;
            bool skip_pair = false;

            while (i < a_end && j < b_end) {
                float min_rem = (rem_a < rem_b) ? rem_a : rem_b;
                if (overlap + min_rem + 1e-5f < min_req_overlap) {
                    skip_pair = true;
                    break;
                }
                unsigned int ea = anchor_indices[i];
                unsigned int eb = incoming_indices[j];
                if (ea == eb) {
                    if (ea < trigger_eid) {
                        skip_pair = true;
                        break;
                    }
                    float fw = idf_weights[ea];
                    overlap += fw;
                    rem_a -= fw;
                    rem_b -= fw;
                    ++i;
                    ++j;
                } else if (ea < eb) {
                    rem_a -= idf_weights[ea];
                    ++i;
                } else {
                    rem_b -= idf_weights[eb];
                    ++j;
                }
            }

            if (skip_pair || overlap <= 0.0f) continue;

            float denom = w_a + w_b - overlap;
            if (denom < 1e-12f) denom = 1e-12f;
            float sim = overlap / denom;
            if (sim > 1.0f) sim = 1.0f;
            if (sim >= threshold_tau) {
                heap_push_or_replace(out_dsts, out_weights, out_base, top_k, &heap_len, global_dst, sim);
            }
        }
    }

    out_lengths[local_a] = heap_len;
}
"#;

fn init_cuda_singleton() -> std::result::Result<Arc<CudaSharedContext>, String> {
    // Probe dynamic library presence cleanly before `cudarc` calls `panic_no_lib_found`,
    // avoiding spurious stderr panic-hook output on AMD/Intel/Apple Silicon GPU hosts.
    // SAFETY: `is_culib_present` only tests `libloading::Library::new` on candidate DLL/SO names.
    let libs_present = unsafe {
        cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
    };
    if !libs_present {
        return Err(
            "NVIDIA CUDA driver (nvcuda/libcuda) or NVRTC dynamic library is not present on this host"
                .into(),
        );
    }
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
        let cosine_f16_fn = module
            .load_function("cosine_f16_topk_cuda_ptx")
            .map_err(|e| format!("missing symbol cosine_f16_topk_cuda_ptx: {:?}", e))?;
        let jaccard_fn = module
            .load_function("jaccard_topk_cuda_ptx")
            .map_err(|e| format!("missing symbol jaccard_topk_cuda_ptx: {:?}", e))?;

        Ok(Arc::new(CudaSharedContext {
            ctx,
            doph_fn,
            cosine_fn,
            cosine_f16_fn,
            jaccard_fn,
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

    let anchor_empty_u32 = tg_core::Workspace::local()
        .collect(anchor_sigs.is_empty_node.iter().map(|&b| u32::from(b)))?;
    let incoming_empty_u32 = tg_core::Workspace::local()
        .collect(incoming_sigs.is_empty_node.iter().map(|&b| u32::from(b)))?;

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
    let d_a_empty = stream
        .clone_htod(anchor_empty_u32.as_slice())
        .map_err(map_drv)?;
    let d_b_empty = stream
        .clone_htod(incoming_empty_u32.as_slice())
        .map_err(map_drv)?;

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

    let anchor_zero_u32 =
        tg_core::Workspace::local().collect(anchor.is_zero_vec.iter().map(|&b| u32::from(b)))?;
    let incoming_zero_u32 =
        tg_core::Workspace::local().collect(incoming.is_zero_vec.iter().map(|&b| u32::from(b)))?;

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
    let d_a_zero = stream
        .clone_htod(anchor_zero_u32.as_slice())
        .map_err(map_drv)?;
    let d_b_zero = stream
        .clone_htod(incoming_zero_u32.as_slice())
        .map_err(map_drv)?;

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

/// Execute half-precision (`f16x2` packed storage, `f32` dot accumulation) Cosine KNN via CUDA PTX (`*_gpu_cuda_ptx`).
pub fn cosine_knn_f16_topk_gpu_cuda_ptx_inplace(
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

    let words_per_vec = anchor.dim.div_ceil(2);
    let anchor_packed = pack_f16x2_rows(&anchor.normalized_data, anchor.num_nodes, anchor.dim)?;
    let incoming_packed =
        pack_f16x2_rows(&incoming.normalized_data, incoming.num_nodes, incoming.dim)?;
    let anchor_zero_u32 =
        tg_core::Workspace::local().collect(anchor.is_zero_vec.iter().map(|&b| u32::from(b)))?;
    let incoming_zero_u32 =
        tg_core::Workspace::local().collect(incoming.is_zero_vec.iter().map(|&b| u32::from(b)))?;

    let map_drv = |e: cudarc::driver::DriverError| Error::BackendNotAvailable {
        backend: "cuda".into(),
        reason: format!("CUDA driver memory/launch error: {:?}", e),
    };

    let d_anchor = stream.clone_htod(&anchor_packed).map_err(map_drv)?;
    let d_incoming = stream.clone_htod(&incoming_packed).map_err(map_drv)?;
    let d_a_zero = stream
        .clone_htod(anchor_zero_u32.as_slice())
        .map_err(map_drv)?;
    let d_b_zero = stream
        .clone_htod(incoming_zero_u32.as_slice())
        .map_err(map_drv)?;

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
    let words_u32 = words_per_vec as u32;
    let top_k_u32 = workspace.top_k as u32;
    let cfg = LaunchConfig::for_num_elems(n_a);

    // SAFETY: All device slices match `cosine_f16_topk_cuda_ptx` signature and remain live until `clone_dtoh`.
    unsafe {
        stream
            .launch_builder(&cuda.cosine_f16_fn)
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
            .arg(&words_u32)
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

/// Execute lossless PPJoin rarity-prefix filtered exact Jaccard Top-K via CUDA PTX (`*_gpu_cuda_ptx`).
pub fn jaccard_topk_gpu_cuda_ptx_inplace(
    anchor: &EntityTileShard,
    incoming: &EntityTileShard,
    idf_weights: &[f32],
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if workspace.top_k > MAX_GPU_TOPK {
        return Err(Error::BackendUnsupported {
            backend: "cuda".into(),
            algorithm: "build_jaccard".into(),
            reason: format!(
                "CUDA Top-K kernel supports top_k <= {}, got {}",
                MAX_GPU_TOPK, workspace.top_k
            ),
        });
    }
    if !(0.0..=1.0).contains(&threshold_tau) {
        return Err(Error::InvalidArgument(format!(
            "Jaccard threshold_tau {} must lie in [0.0, 1.0]",
            threshold_tau
        )));
    }
    if anchor.num_nodes == 0 || incoming.num_nodes == 0 {
        return Ok(());
    }

    let PreparedJaccardBuffers {
        anchor_meta,
        incoming_meta,
        inv_flat,
        postings_offset,
    } = prepare_jaccard_gpu_buffers(anchor, incoming, idf_weights, threshold_tau)?;

    let cuda = shared_cuda_context()?;
    let stream = cuda.ctx.default_stream();
    let map_drv = |e: cudarc::driver::DriverError| Error::BackendNotAvailable {
        backend: "cuda".into(),
        reason: format!("CUDA driver memory/launch error: {:?}", e),
    };

    let a_meta_u32: &[u32] = bytemuck::cast_slice(&anchor_meta);
    let b_meta_u32: &[u32] = bytemuck::cast_slice(&incoming_meta);
    let dummy_u32 = [0_u32];
    let dummy_f32 = [0.0_f32];

    let d_a_meta = stream.clone_htod(a_meta_u32).map_err(map_drv)?;
    let d_a_idx = stream
        .clone_htod(if anchor.indices.is_empty() {
            &dummy_u32[..]
        } else {
            &anchor.indices[..]
        })
        .map_err(map_drv)?;
    let d_b_meta = stream.clone_htod(b_meta_u32).map_err(map_drv)?;
    let d_b_idx = stream
        .clone_htod(if incoming.indices.is_empty() {
            &dummy_u32[..]
        } else {
            &incoming.indices[..]
        })
        .map_err(map_drv)?;
    let d_idf = stream
        .clone_htod(if idf_weights.is_empty() {
            &dummy_f32[..]
        } else {
            idf_weights
        })
        .map_err(map_drv)?;
    let d_inv = stream
        .clone_htod(if inv_flat.is_empty() {
            &dummy_u32[..]
        } else {
            &inv_flat[..]
        })
        .map_err(map_drv)?;

    let total_slots = anchor.num_nodes * workspace.top_k;
    let mut d_out_dsts = stream.alloc_zeros::<u32>(total_slots).map_err(map_drv)?;
    let mut d_out_weights = stream.alloc_zeros::<f32>(total_slots).map_err(map_drv)?;
    let mut d_out_lens = stream
        .alloc_zeros::<u32>(anchor.num_nodes)
        .map_err(map_drv)?;

    let n_a = anchor.num_nodes as u32;
    let a_start = anchor.start_node_id;
    let b_start = incoming.start_node_id;
    let top_k_u32 = workspace.top_k as u32;
    let cfg = LaunchConfig::for_num_elems(n_a);

    // SAFETY: All device pointers match `jaccard_topk_cuda_ptx` parameter types and lengths.
    unsafe {
        stream
            .launch_builder(&cuda.jaccard_fn)
            .arg(&d_a_meta)
            .arg(&d_a_idx)
            .arg(&d_b_meta)
            .arg(&d_b_idx)
            .arg(&d_idf)
            .arg(&d_inv)
            .arg(&mut d_out_dsts)
            .arg(&mut d_out_weights)
            .arg(&mut d_out_lens)
            .arg(&n_a)
            .arg(&a_start)
            .arg(&b_start)
            .arg(&postings_offset)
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
