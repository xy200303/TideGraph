//! L1/L2 cache-blocked Tiled Matrix Multiplication Cosine KNN kernel (`*_cpu_simd`)
//! powered by `pulp` runtime AVX-512 / AVX2 / NEON instruction dispatch.
//!
//! Evaluates inner products over L2-normalized embedding blocks (`TILE_B = 64`) and fuses
//! threshold $\tau$ filtering + in-place Top-K min-heap updates without materializing an $N \times N$ matrix.

use pulp::{Arch, WithSimd};
use rayon::prelude::*;
use tg_core::{Error, Result, VectorTileShard};

use tg_backend::{TopKHeapWorkspace, update_row_topk_heap_inplace};

const BLOCK_B: usize = 64;

struct SimdDotProduct<'a> {
    a: &'a [f32],
    b: &'a [f32],
}

impl<'a> WithSimd for SimdDotProduct<'a> {
    type Output = f32;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (a_simd, a_tail) = S::as_simd_f32s(self.a);
        let (b_simd, b_tail) = S::as_simd_f32s(self.b);

        let mut acc0 = simd.splat_f32s(0.0);
        let mut acc1 = simd.splat_f32s(0.0);
        let mut acc2 = simd.splat_f32s(0.0);
        let mut acc3 = simd.splat_f32s(0.0);

        let chunks4 = a_simd.len() / 4;
        for i in 0..chunks4 {
            let idx = i * 4;
            acc0 = simd.mul_add_f32s(a_simd[idx], b_simd[idx], acc0);
            acc1 = simd.mul_add_f32s(a_simd[idx + 1], b_simd[idx + 1], acc1);
            acc2 = simd.mul_add_f32s(a_simd[idx + 2], b_simd[idx + 2], acc2);
            acc3 = simd.mul_add_f32s(a_simd[idx + 3], b_simd[idx + 3], acc3);
        }
        for i in (chunks4 * 4)..a_simd.len() {
            acc0 = simd.mul_add_f32s(a_simd[i], b_simd[i], acc0);
        }

        let sum01 = simd.add_f32s(acc0, acc1);
        let sum23 = simd.add_f32s(acc2, acc3);
        let total_vec = simd.add_f32s(sum01, sum23);
        let mut scalar = simd.reduce_sum_f32s(total_vec);

        for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
            scalar += x * y;
        }
        scalar
    }
}

/// Evaluate Cosine KNN Top-K between `anchor` and `incoming` L2-normalized vector tiles
/// using `pulp` AVX-512/AVX2/NEON SIMD dispatch and L2-cache blocking (`*_cpu_simd`).
pub fn cosine_knn_topk_cpu_simd_inplace(
    anchor: &VectorTileShard,
    incoming: &VectorTileShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    cosine_rows(
        anchor,
        incoming,
        &anchor.normalized_data,
        &incoming.normalized_data,
        threshold_tau,
        workspace,
    )
}

pub(crate) fn cosine_knn_f16_topk_cpu_simd_inplace(
    anchor: &VectorTileShard,
    incoming: &VectorTileShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    // Round once per input coordinate. Both tiles borrow their original
    // row metadata and share the same SIMD dot product and Top-K update.
    let ws = tg_core::Workspace::local();
    let round = |input: &[f32]| -> Result<_> {
        let mut values = ws.alloc_filled(input.len(), 0f32)?;
        for (y, &x) in values.iter_mut().zip(input) {
            *y = tg_backend::f16_bits_to_f32(tg_backend::f32_to_f16_bits(x));
        }
        Ok(values)
    };
    let a = round(&anchor.normalized_data)?;
    let b = round(&incoming.normalized_data)?;
    workspace.record_kernel_scratch((a.capacity() + b.capacity()) * size_of::<f32>());
    cosine_rows(anchor, incoming, &a, &b, threshold_tau, workspace)
}

fn cosine_rows(
    anchor: &VectorTileShard,
    incoming: &VectorTileShard,
    a: &[f32],
    b: &[f32],
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if !(-1.0..=1.0).contains(&threshold_tau) {
        return Err(Error::InvalidArgument(format!(
            "cosine threshold_tau {} must lie in [-1.0, 1.0]",
            threshold_tau
        )));
    }
    if anchor.dim == 0 || anchor.dim != incoming.dim {
        return Err(Error::InvalidArgument(format!(
            "vector dimension mismatch: anchor {} vs incoming {}",
            anchor.dim, incoming.dim
        )));
    }
    if workspace.num_anchor_nodes != anchor.num_nodes {
        return Err(Error::InvalidArgument(
            "workspace num_anchor_nodes != anchor.num_nodes".into(),
        ));
    }
    if anchor.num_nodes == 0 || incoming.num_nodes == 0 {
        return Ok(());
    }

    // SIMD accumulators use registers and the stack, no private heap arrays.
    workspace.record_kernel_scratch(0);
    let arch = Arch::new();
    let dim = anchor.dim;
    let top_k = workspace.top_k;
    let anchor_start_id = anchor.start_node_id;
    let incoming_start_id = incoming.start_node_id;
    let (entries, lengths) = workspace.row_slices_mut();

    entries
        .par_chunks_mut(top_k)
        .zip(lengths.par_iter_mut())
        .enumerate()
        .for_each(|(local_a, (row_heap, row_len))| {
            if anchor.is_zero_vec[local_a] {
                return;
            }
            let vec_a = &a[(local_a * dim)..((local_a + 1) * dim)];
            let global_src_id = anchor_start_id + (local_a as u32);

            // Process incoming vectors in L2-resident 64-vector blocks.
            let mut b_block_start = 0_usize;
            while b_block_start < incoming.num_nodes {
                let b_block_end = (b_block_start + BLOCK_B).min(incoming.num_nodes);
                for local_b in b_block_start..b_block_end {
                    if incoming.is_zero_vec[local_b] {
                        continue;
                    }
                    let global_dst_id = incoming_start_id + (local_b as u32);
                    if global_dst_id == global_src_id {
                        continue;
                    }
                    let vec_b = &b[(local_b * dim)..((local_b + 1) * dim)];
                    let sim = arch
                        .dispatch(SimdDotProduct { a: vec_a, b: vec_b })
                        .clamp(-1.0, 1.0);
                    if sim >= threshold_tau {
                        update_row_topk_heap_inplace(
                            top_k,
                            row_heap,
                            row_len,
                            global_src_id,
                            global_dst_id,
                            sim,
                            threshold_tau,
                        );
                    }
                }
                b_block_start = b_block_end;
            }
        });

    Ok(())
}
