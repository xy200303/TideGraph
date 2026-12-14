//! Shared algorithm result structs, enumerations, and deterministic label compaction helpers.

use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use tg_core::Result;

/// Sentinel distance returned by [`AnalyticsPlugin::bfs`] for vertices unreachable from `source`.
pub const UNREACHABLE_HOP: u32 = u32::MAX;

/// Optional callback hook allowing distributed runtimes to `AllReduce` the compact `entity_scores`
/// vector across cluster nodes each iteration.
pub type EntityAllReduceHook<'a> = &'a mut dyn FnMut(&mut [f32]) -> Result<()>;

/// Similarity join precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimilarityMode {
    /// Lossless exact weighted/unweighted Jaccard via PPJoin rarity prefix filtering (`CPU` / `GPU` / `Distributed`).
    Exact,
    /// High-throughput approximate Jaccard via 64-byte DOPH 4-bit MinHash signatures (`CPU` / `GPU` / `Distributed`).
    ApproxDoph,
}

/// Numerical storage precision for dense embedding Cosine KNN (`build_cosine_knn`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VectorPrecision {
    /// Full IEEE-754 single precision (`f32` storage and `f32` dot-product accumulation).
    #[default]
    F32,
    /// Half-precision IEEE-754 binary16 storage (`2 x f16` packed per `u32` word, 2x lower VRAM/PCIe
    /// bandwidth) with `f32` mixed-precision dot-product accumulation.
    F16,
}

/// Convert an IEEE-754 `f32` to IEEE-754 binary16 (`f16`) bits using round-to-nearest-even (`RNE`).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16).max(1);
        return sign | 0x7C00 | payload;
    }

    let unbias = exp - 127 + 15;
    if unbias >= 31 {
        return sign | 0x7C00;
    }
    if unbias <= 0 {
        if unbias < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - unbias) as u32;
        let half_bit = 1_u32 << (shift - 1);
        let mask = half_bit - 1;
        let mut h_mant = (full_mant >> shift) as u16;
        if (full_mant & half_bit) != 0 && ((full_mant & mask) != 0 || (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | h_mant;
    }

    let mut h_exp = (unbias as u16) << 10;
    let mut h_mant = (mant >> 13) as u16;
    let round_bits = mant & 0x1FFF;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant >= 0x0400 {
            h_mant = 0;
            h_exp += 0x0400;
            if h_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
        }
    }
    sign | h_exp | h_mant
}

/// Convert IEEE-754 binary16 (`f16`) bits back to exact IEEE-754 `f32` (matching WGSL `unpack2x16float`).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127_i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Pack a row-major `num_nodes x dim` `f32` slice into `num_nodes x ceil(dim / 2)` packed `f16x2` `u32` words
/// (trailing odd lane padded with `+0.0`).
pub fn pack_f16x2_rows(data: &[f32], num_nodes: usize, dim: usize) -> Vec<u32> {
    let words_per_row = dim.div_ceil(2);
    let mut packed = Vec::with_capacity(num_nodes * words_per_row);
    for r in 0..num_nodes {
        let row = &data[(r * dim)..((r + 1) * dim)];
        let mut c = 0_usize;
        while c + 1 < dim {
            let lo = f32_to_f16_bits(row[c]) as u32;
            let hi = f32_to_f16_bits(row[c + 1]) as u32;
            packed.push(lo | (hi << 16));
            c += 2;
        }
        if c < dim {
            let lo = f32_to_f16_bits(row[c]) as u32;
            packed.push(lo);
        }
    }
    packed
}

/// Stationary score vector output for iterative spectral / random-walk centralities.
#[derive(Debug, Clone)]
pub struct PageRankResult {
    /// Score per vertex (`length == num_nodes`).
    pub scores: Vec<f32>,
    /// Number of iterations executed.
    pub iterations: u32,
    /// Final $L_1$ or $L_2$ residual norm.
    pub residual_l1: f32,
}

/// Output of Kleinberg `HITS` Hub & Authority centrality.
#[derive(Debug, Clone)]
pub struct HitsResult {
    /// L2-normalized hub score per vertex (`length == num_nodes`).
    pub hubs: Vec<f32>,
    /// L2-normalized authority score per vertex (`length == num_nodes`).
    pub authorities: Vec<f32>,
    /// Number of iterations executed.
    pub iterations: u32,
    /// Final $L_1$ residual norm.
    pub residual_l1: f32,
}

/// Objective function for multi-level `leiden` community clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QualityObjective {
    /// Newman-Girvan weighted Modularity $Q(\gamma)$.
    Modularity,
    /// Traag Constant Potts Model (`CPM`), immune to the modularity resolution limit.
    Cpm,
}

/// Output of `leiden`, `louvain`, or `lpa` community detection.
#[derive(Debug, Clone)]
pub struct CommunityResult {
    /// Compact `0..num_communities` cluster assignment per vertex.
    pub labels: Vec<u32>,
    /// Number of distinct communities discovered.
    pub num_communities: usize,
    /// Final quality score (Modularity $Q$ or CPM objective).
    pub modularity: f64,
}

/// Output of Degree-Ordered DAG triangle counting and clustering coefficient computation.
#[derive(Debug, Clone)]
pub struct TriangleResult {
    /// Total number of distinct undirected triangles in the graph.
    pub total_triangles: u64,
    /// Number of undirected triangles incident to each vertex (`length == num_nodes`).
    pub per_node_triangles: Vec<u64>,
    /// Local clustering coefficient $C_u \in [0.0, 1.0]$ per vertex (`length == num_nodes`).
    pub local_clustering: Vec<f32>,
    /// Mean local clustering coefficient $\frac{1}{N} \sum_u C_u$.
    pub average_clustering: f64,
    /// Global transitivity $\frac{3 \times \text{total\_triangles}}{\sum_u \binom{d_u}{2}}$.
    pub transitivity: f64,
}

/// Output of projection-free bipartite Personalized PageRank (`implicit_ppr`).
#[derive(Debug, Clone)]
pub struct ImplicitPprResult {
    /// Stationary relevance scores for all left-side nodes (`length == num_nodes`).
    pub node_scores: Vec<f32>,
    /// Stationary relevance scores for all right-side features (`length == num_entities`).
    pub entity_scores: Vec<f32>,
    /// Number of power iterations executed until convergence.
    pub iterations: u32,
    /// Final $L_1$ residual norm between consecutive node score vectors.
    pub residual_l1: f32,
}

/// Compact arbitrary vertex component/community IDs into contiguous `0..num_groups` in first-seen order.
pub fn compact_labels_inplace(labels: &mut [u32]) -> usize {
    let mut map = AHashMap::<u32, u32>::new();
    let mut next_id = 0_u32;
    for slot in labels.iter_mut() {
        let id = *map.entry(*slot).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        *slot = id;
    }
    next_id as usize
}
