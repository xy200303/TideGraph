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
    /// Lossless exact weighted/unweighted Jaccard via PPJoin rarity prefix filtering (`CPU` / `Distributed`).
    Exact,
    /// High-throughput approximate Jaccard via 64-byte DOPH 4-bit MinHash signatures (`CPU` / `GPU` / `Distributed`).
    ApproxDoph,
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
