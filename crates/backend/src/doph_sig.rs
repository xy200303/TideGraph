//! Shared Densified One-Permutation Hashing (DOPH) 4-bit signature representation used by both
//! CPU SIMD and GPU (`wgpu` / `CUDA`) MinHash kernels.

use rayon::prelude::*;
use tg_core::{EntityTileShard, Error, Result};

/// Number of DOPH hash bins per node (128 bins * 4 bits = 512 bits = 64 bytes = 1 CPU cache line).
pub const DOPH_BINS: usize = 128;

/// Number of `u64` words per signature (`8 * 8 = 64` bytes).
pub const SIG_WORDS: usize = 8;

/// Default deterministic DOPH hash seed.
pub const DEFAULT_DOPH_SEED: u64 = 0x517C_C1B7_2722_0A95;

/// Compact 64-byte DOPH 4-bit signature shard for SIMD / GPU pairwise scanning.
#[derive(Debug, Clone)]
pub struct DophSignatureShard {
    /// Global node ID of local row 0.
    pub start_node_id: u32,
    /// Number of nodes in this shard.
    pub num_nodes: usize,
    /// Flat `[num_nodes * SIG_WORDS]` array of packed 4-bit signature words.
    pub signatures: Vec<u64>,
    /// True when local row `i` had an empty feature set.
    pub is_empty_node: Vec<bool>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Encode an [`EntityTileShard`] into 64-byte DOPH 4-bit weighted MinHash signatures.
pub fn encode_doph_signatures(
    shard: &EntityTileShard,
    idf_weights: &[f32],
    seed: u64,
) -> Result<DophSignatureShard> {
    if shard.num_entities != idf_weights.len() {
        return Err(Error::InvalidArgument(
            "shard num_entities != idf_weights.len()".into(),
        ));
    }

    let mut signatures = vec![0_u64; shard.num_nodes * SIG_WORDS];
    let mut is_empty_node = vec![false; shard.num_nodes];

    signatures
        .par_chunks_mut(SIG_WORDS)
        .zip(is_empty_node.par_iter_mut())
        .enumerate()
        .for_each(|(local_row, (sig_out, empty_flag))| {
            let row = shard.row_entities(local_row);
            if row.is_empty() || shard.node_weight_sums[local_row] <= 0.0 {
                *empty_flag = true;
                return;
            }

            let mut min_scores = [f32::INFINITY; DOPH_BINS];
            let mut min_nibbles = [0_u8; DOPH_BINS];

            for &eid in row {
                let w = idf_weights[eid as usize].max(1e-6);
                let base_key = ((eid as u64) << 8) ^ seed;
                for rep in 0_u64..8_u64 {
                    let h = splitmix64(base_key.wrapping_add(rep));
                    let bin = ((h >> 57) as usize) & (DOPH_BINS - 1);
                    let u_int = (((h >> 24) & 0x00FF_FFFF) as u32).max(1);
                    let u = (u_int as f32) * (1.0 / 16_777_216.0_f32);
                    let exp_score = -u.ln() / w;
                    if exp_score < min_scores[bin] {
                        min_scores[bin] = exp_score;
                        min_nibbles[bin] = (h & 0x0F) as u8;
                    }
                }
            }

            for b in 0..DOPH_BINS {
                if min_scores[b].is_infinite() {
                    let mut attempt = 1_u64;
                    loop {
                        let jump_h = splitmix64(((b as u64) << 32) ^ attempt ^ seed);
                        let src_bin = (jump_h as usize) & (DOPH_BINS - 1);
                        if min_scores[src_bin].is_finite() {
                            min_nibbles[b] = (min_nibbles[src_bin] ^ ((jump_h >> 17) as u8)) & 0x0F;
                            break;
                        }
                        attempt += 1;
                    }
                }
            }

            for (word_idx, out_word) in sig_out.iter_mut().enumerate().take(SIG_WORDS) {
                let mut packed = 0_u64;
                let base_bin = word_idx * 16;
                for nib_idx in 0..16 {
                    packed |= ((min_nibbles[base_bin + nib_idx] & 0x0F) as u64) << (nib_idx * 4);
                }
                *out_word = packed;
            }
        });

    Ok(DophSignatureShard {
        start_node_id: shard.start_node_id,
        num_nodes: shard.num_nodes,
        signatures,
        is_empty_node,
    })
}

/// Estimate debiased 4-bit MinHash Jaccard similarity between two 64-byte (`[u64; 8]`) signatures.
#[inline]
pub fn estimate_doph_jaccard_simd(sig_a: &[u64; SIG_WORDS], sig_b: &[u64; SIG_WORDS]) -> f32 {
    let mut neq_bins = 0_u32;
    for k in 0..SIG_WORDS {
        let diff = sig_a[k] ^ sig_b[k];
        let collapsed = (diff | (diff >> 1)) | ((diff >> 2) | (diff >> 3));
        neq_bins += (collapsed & 0x1111_1111_1111_1111_u64).count_ones();
    }
    let eq_bins = (DOPH_BINS as u32).saturating_sub(neq_bins) as f32;
    let raw_ratio = eq_bins * (1.0 / (DOPH_BINS as f32));
    ((raw_ratio - 0.0625) * (16.0 / 15.0)).clamp(0.0, 1.0)
}
