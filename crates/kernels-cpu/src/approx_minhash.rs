//! Multi-core CPU SWAR SIMD POPCNT Top-K MinHash kernel (`*_cpu_simd`).

use rayon::prelude::*;
use tg_backend::{
    DophSignatureShard, SIG_WORDS, TopKHeapWorkspace, estimate_doph_jaccard_simd,
    update_row_topk_heap_inplace,
};
use tg_core::{Error, Result};

/// Approximate Jaccard Top-K tile kernel using 64-byte DOPH signatures and SIMD POPCNT (`*_cpu_simd`).
pub fn minhash_topk_cpu_simd_inplace(
    anchor_sigs: &DophSignatureShard,
    incoming_sigs: &DophSignatureShard,
    threshold_tau: f32,
    workspace: &mut TopKHeapWorkspace,
) -> Result<()> {
    if !(0.0..=1.0).contains(&threshold_tau) {
        return Err(Error::InvalidArgument(
            "threshold_tau must lie in [0.0, 1.0]".into(),
        ));
    }
    if workspace.num_anchor_nodes != anchor_sigs.num_nodes {
        return Err(Error::InvalidArgument(
            "workspace num_anchor_nodes != anchor_sigs.num_nodes".into(),
        ));
    }
    if anchor_sigs.num_nodes == 0 || incoming_sigs.num_nodes == 0 {
        return Ok(());
    }

    let top_k = workspace.top_k;
    let anchor_start_id = anchor_sigs.start_node_id;
    let incoming_start_id = incoming_sigs.start_node_id;
    let (entries, lengths) = workspace.row_slices_mut();

    entries
        .par_chunks_mut(top_k)
        .zip(lengths.par_iter_mut())
        .enumerate()
        .for_each(|(local_a, (row_heap, row_len))| {
            if anchor_sigs.is_empty_node[local_a] {
                return;
            }
            let base_a = local_a * SIG_WORDS;
            let sig_a: &[u64; SIG_WORDS] =
                match anchor_sigs.signatures[base_a..(base_a + SIG_WORDS)].try_into() {
                    Ok(arr) => arr,
                    Err(_) => return,
                };
            let global_src_id = anchor_start_id + (local_a as u32);

            for local_b in 0..incoming_sigs.num_nodes {
                if incoming_sigs.is_empty_node[local_b] {
                    continue;
                }
                let global_dst_id = incoming_start_id + (local_b as u32);
                if global_dst_id == global_src_id {
                    continue;
                }
                let base_b = local_b * SIG_WORDS;
                let sig_b: &[u64; SIG_WORDS] =
                    match incoming_sigs.signatures[base_b..(base_b + SIG_WORDS)].try_into() {
                        Ok(arr) => arr,
                        Err(_) => continue,
                    };
                let sim = estimate_doph_jaccard_simd(sig_a, sig_b);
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
        });

    Ok(())
}
