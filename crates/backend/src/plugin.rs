//! Pluggable [`AnalyticsPlugin`] and [`KernelPlugin`] traits, operator enums, and capability descriptors.

use serde::{Deserialize, Serialize};
use tg_core::{EntityTileShard, Error, Result, VectorTileShard};
use tg_model::{BackingKind, FeatureView, GraphView};

use crate::doph_sig::DophSignatureShard;
use crate::programmable::{EdgeKernelSpec, NodeFeatureTable, PropagateResult, PropagateSpec};
use crate::topk_heap::TopKHeapWorkspace;
use crate::types::{
    BellmanFordResult, ColoringResult, CommunityResult, HitsResult, ImplicitPprResult,
    KTrussResult, LinkPredictionMetric, MatchingResult, MaxFlowResult, PageRankResult,
    QualityObjective, ShortestPath, TriangleResult,
};

/// Execution tier of a registered plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendTier {
    /// Local multi-core CPU (`cpu`, `cpu_simd`, `cpu_roaring`).
    LocalCpu,
    /// Local physical GPU (`wgpu`, `cuda`).
    LocalGpu,
    /// Dynamically attached host-language or external C plugin.
    ExternalPlugin,
    /// Multi-worker distributed cluster (`graphscope`, `distributed`).
    Distributed,
}

impl BackendTier {
    /// Canonical tier label for JSON introspection.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalCpu => "local_cpu",
            Self::LocalGpu => "local_gpu",
            Self::ExternalPlugin => "external_plugin",
            Self::Distributed => "distributed",
        }
    }
}

/// Capability level declared by a plugin for a specific operator and storage residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// Fully supported for all valid parameters.
    Full,
    /// Supported under a documented constraint (e.g. `"k_samples = Some(K) only"` or `"undirected only"`).
    Partial(&'static str),
    /// Unsupported on this backend, with a concrete actionable reason.
    None(&'static str),
}

impl Support {
    /// True if `Full` or `Partial`.
    #[inline]
    pub fn is_supported(self) -> bool {
        !matches!(self, Self::None(_))
    }

    /// Return the human-readable reason when `None`.
    #[inline]
    pub fn unsupported_reason(self) -> Option<&'static str> {
        match self {
            Self::None(reason) => Some(reason),
            _ => None,
        }
    }
}

/// Complete enumeration of TideGraph's 35 graph analysis operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnalyticsOp {
    DegreeCentrality,
    EigenvectorCentrality,
    KatzCentrality,
    PageRank,
    Ppr,
    ImplicitPpr,
    Hits,
    BetweennessCentrality,
    ClosenessCentrality,
    HarmonicCentrality,
    Bfs,
    Sssp,
    BellmanFord,
    Astar,
    KShortestPaths,
    Wcc,
    Scc,
    Toposort,
    FindCycle,
    Mst,
    SteinerTree,
    ArticulationPoints,
    Bridges,
    MaxFlow,
    MaxWeightMatching,
    GreedyColoring,
    Leiden,
    Louvain,
    Lpa,
    KCore,
    KTruss,
    Triangles,
    ClusteringCoefficient,
    LinkPrediction,
    Propagate,
}

impl AnalyticsOp {
    /// Canonical list of all 35 analytics operators in stable declaration order.
    pub const ALL: [Self; 35] = [
        Self::DegreeCentrality,
        Self::EigenvectorCentrality,
        Self::KatzCentrality,
        Self::PageRank,
        Self::Ppr,
        Self::ImplicitPpr,
        Self::Hits,
        Self::BetweennessCentrality,
        Self::ClosenessCentrality,
        Self::HarmonicCentrality,
        Self::Bfs,
        Self::Sssp,
        Self::BellmanFord,
        Self::Astar,
        Self::KShortestPaths,
        Self::Wcc,
        Self::Scc,
        Self::Toposort,
        Self::FindCycle,
        Self::Mst,
        Self::SteinerTree,
        Self::ArticulationPoints,
        Self::Bridges,
        Self::MaxFlow,
        Self::MaxWeightMatching,
        Self::GreedyColoring,
        Self::Leiden,
        Self::Louvain,
        Self::Lpa,
        Self::KCore,
        Self::KTruss,
        Self::Triangles,
        Self::ClusteringCoefficient,
        Self::LinkPrediction,
        Self::Propagate,
    ];

    /// Snake-case method identifier used in diagnostics and capability JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DegreeCentrality => "degree_centrality",
            Self::EigenvectorCentrality => "eigenvector_centrality",
            Self::KatzCentrality => "katz_centrality",
            Self::PageRank => "pagerank",
            Self::Ppr => "ppr",
            Self::ImplicitPpr => "implicit_ppr",
            Self::Hits => "hits",
            Self::BetweennessCentrality => "betweenness_centrality",
            Self::ClosenessCentrality => "closeness_centrality",
            Self::HarmonicCentrality => "harmonic_centrality",
            Self::Bfs => "bfs",
            Self::Sssp => "sssp",
            Self::BellmanFord => "bellman_ford",
            Self::Astar => "astar",
            Self::KShortestPaths => "k_shortest_paths",
            Self::Wcc => "wcc",
            Self::Scc => "scc",
            Self::Toposort => "toposort",
            Self::FindCycle => "find_cycle",
            Self::Mst => "mst",
            Self::SteinerTree => "steiner_tree",
            Self::ArticulationPoints => "articulation_points",
            Self::Bridges => "bridges",
            Self::MaxFlow => "max_flow",
            Self::MaxWeightMatching => "max_weight_matching",
            Self::GreedyColoring => "greedy_coloring",
            Self::Leiden => "leiden",
            Self::Louvain => "louvain",
            Self::Lpa => "lpa",
            Self::KCore => "k_core",
            Self::KTruss => "k_truss",
            Self::Triangles => "triangles",
            Self::ClusteringCoefficient => "clustering_coefficient",
            Self::LinkPrediction => "link_prediction",
            Self::Propagate => "propagate",
        }
    }
}

/// Complete enumeration of TideGraph's tiled similarity graph construction kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelOp {
    /// Lossless exact weighted/unweighted Jaccard via PPJoin rarity prefix filtering (`build_jaccard`).
    Jaccard,
    /// Approximate Jaccard via 64-byte DOPH 4-bit MinHash signatures (`build_minhash`).
    MinHash,
    /// Tiled dense L2-normalized Cosine KNN (`build_cosine_knn`).
    CosineKnn,
    /// Programmable feature-driven edge construction kernel (`build_from_kernel`).
    CustomEdgeKernel,
}

impl KernelOp {
    /// Canonical list of all 4 graph construction kernel operators.
    pub const ALL: [Self; 4] = [
        Self::Jaccard,
        Self::MinHash,
        Self::CosineKnn,
        Self::CustomEdgeKernel,
    ];

    /// Snake-case method identifier used in diagnostics and capability JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jaccard => "build_jaccard",
            Self::MinHash => "build_minhash",
            Self::CosineKnn => "build_cosine_knn",
            Self::CustomEdgeKernel => "build_edge_kernel",
        }
    }
}

/// Construct a typed [`Error::BackendUnsupported`] for an unimplemented [`AnalyticsOp`].
pub fn unsupported_analytics_op(backend: &str, op: AnalyticsOp, reason: &str) -> Error {
    Error::BackendUnsupported {
        backend: backend.to_string(),
        algorithm: op.as_str().to_string(),
        reason: reason.to_string(),
    }
}

/// Construct a typed [`Error::BackendUnsupported`] for an unimplemented [`KernelOp`].
pub fn unsupported_kernel_op(backend: &str, op: KernelOp, reason: &str) -> Error {
    Error::BackendUnsupported {
        backend: backend.to_string(),
        algorithm: op.as_str().to_string(),
        reason: reason.to_string(),
    }
}

/// Pluggable graph analytics backend contract.
///
/// Every operator defaults to returning [`Error::BackendUnsupported`]. A backend overrides only the
/// operators it genuinely implements, guaranteeing zero silent CPU fallback.
pub trait AnalyticsPlugin: Send + Sync + 'static {
    /// Unique lowercase plugin identifier (e.g. `"cpu"`, `"wgpu"`, `"cuda"`, `"graphscope"`, `"distributed"`).
    fn name(&self) -> &str;

    /// Execution tier (`LocalCpu`, `LocalGpu`, `ExternalPlugin`, `Distributed`).
    fn tier(&self) -> BackendTier;

    /// Probe whether hardware drivers or remote cluster sessions are ready at runtime.
    fn check_available(&self) -> std::result::Result<(), String>;

    /// Single source of truth declaring support for `op` under `backing`.
    fn supports(&self, op: AnalyticsOp, backing: BackingKind) -> Support;

    fn degree_centrality(&self, g: &GraphView<'_>, weighted: bool) -> Result<Vec<f32>> {
        let _ = (g, weighted);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::DegreeCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, max_iters, tol);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::EigenvectorCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, alpha, beta, max_iters, tol);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KatzCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, alpha, max_iters, tol_l1);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::PageRank,
            "operator is not implemented on this backend",
        ))
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let _ = (g, seeds, alpha, max_iters, tol_l1);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Ppr,
            "operator is not implemented on this backend",
        ))
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        let _ = (features, seeds, alpha, max_iters, tol_l1);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ImplicitPpr,
            "operator is not implemented on this backend",
        ))
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let _ = (g, max_iters, tol);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Hits,
            "operator is not implemented on this backend",
        ))
    }

    fn betweenness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
        normalized: bool,
    ) -> Result<Vec<f32>> {
        let _ = (g, k_samples, normalized);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::BetweennessCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn closeness_centrality(
        &self,
        g: &GraphView<'_>,
        k_samples: Option<usize>,
    ) -> Result<Vec<f32>> {
        let _ = (g, k_samples);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ClosenessCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn harmonic_centrality(&self, g: &GraphView<'_>, k_samples: Option<usize>) -> Result<Vec<f32>> {
        let _ = (g, k_samples);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::HarmonicCentrality,
            "operator is not implemented on this backend",
        ))
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        let _ = (g, source);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Bfs,
            "operator is not implemented on this backend",
        ))
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, delta: f32) -> Result<Vec<f32>> {
        let _ = (g, source, delta);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Sssp,
            "operator is not implemented on this backend",
        ))
    }

    fn astar(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        heuristic: &mut dyn FnMut(u32) -> f32,
    ) -> Result<Option<(f32, Vec<u32>)>> {
        let _ = (g, source, target, heuristic);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Astar,
            "point-to-point A* is a sequential priority-queue search; use sssp for parallel shortest paths",
        ))
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Wcc,
            "operator is not implemented on this backend",
        ))
    }

    fn scc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Scc,
            "Tarjan SCC is CPU-exact; use wcc for parallel weak connectivity",
        ))
    }

    fn toposort(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Toposort,
            "operator is not implemented on this backend",
        ))
    }

    fn mst(&self, g: &GraphView<'_>) -> Result<Vec<(u32, u32, f32)>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Mst,
            "Kruskal MST is CPU-only; use wcc for parallel connectivity",
        ))
    }

    fn articulation_points(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::ArticulationPoints,
            "DFS biconnected articulation points run on CPU",
        ))
    }

    fn bridges(&self, g: &GraphView<'_>) -> Result<Vec<(u32, u32)>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Bridges,
            "DFS bridge detection runs on CPU",
        ))
    }

    fn leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        let _ = (g, resolution, objective);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Leiden,
            "multi-level Leiden refinement runs on CPU",
        ))
    }

    fn louvain(&self, g: &GraphView<'_>, resolution: f32) -> Result<CommunityResult> {
        let _ = (g, resolution);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Louvain,
            "operator is not implemented on this backend",
        ))
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        let _ = (g, max_iters);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Lpa,
            "operator is not implemented on this backend",
        ))
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KCore,
            "degree-bucket peeling runs on CPU",
        ))
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Triangles,
            "operator is not implemented on this backend",
        ))
    }

    fn clustering_coefficient(&self, g: &GraphView<'_>) -> Result<Vec<f32>> {
        Ok(self.triangles(g)?.local_clustering)
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        let _ = (g, spec);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::Propagate,
            "programmable message passing is not implemented on this backend",
        ))
    }

    fn bellman_ford(&self, g: &GraphView<'_>, source: u32) -> Result<BellmanFordResult> {
        let _ = (g, source);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::BellmanFord,
            "Bellman-Ford negative-weight shortest paths run on CPU",
        ))
    }

    fn k_shortest_paths(
        &self,
        g: &GraphView<'_>,
        source: u32,
        target: u32,
        k: usize,
    ) -> Result<Vec<ShortestPath>> {
        let _ = (g, source, target, k);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KShortestPaths,
            "Yen's K-shortest loopless paths run on CPU",
        ))
    }

    fn find_cycle(&self, g: &GraphView<'_>, source: Option<u32>) -> Result<Option<Vec<u32>>> {
        let _ = (g, source);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::FindCycle,
            "iterative DFS cycle extraction runs on CPU",
        ))
    }

    fn max_flow(&self, g: &GraphView<'_>, source: u32, sink: u32) -> Result<MaxFlowResult> {
        let _ = (g, source, sink);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::MaxFlow,
            "Dinic blocking-flow maximum s-t flow runs on CPU",
        ))
    }

    fn k_truss(&self, g: &GraphView<'_>) -> Result<KTrussResult> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::KTruss,
            "triangle-support K-Truss edge peeling runs on CPU",
        ))
    }

    fn greedy_coloring(&self, g: &GraphView<'_>) -> Result<ColoringResult> {
        let _ = g;
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::GreedyColoring,
            "Welsh-Powell greedy vertex coloring runs on CPU",
        ))
    }

    fn link_prediction(
        &self,
        g: &GraphView<'_>,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
    ) -> Result<Vec<f32>> {
        let _ = (g, pairs, metric);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::LinkPrediction,
            "sorted-CSR pairwise link prediction runs on CPU",
        ))
    }

    fn max_weight_matching(
        &self,
        g: &GraphView<'_>,
        max_cardinality: bool,
    ) -> Result<MatchingResult> {
        let _ = (g, max_cardinality);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::MaxWeightMatching,
            "Edmonds Blossom maximum-weight matching runs on CPU",
        ))
    }

    fn steiner_tree(&self, g: &GraphView<'_>, terminals: &[u32]) -> Result<Vec<(u32, u32, f32)>> {
        let _ = (g, terminals);
        Err(unsupported_analytics_op(
            self.name(),
            AnalyticsOp::SteinerTree,
            "KMB terminal-closure Steiner minimum tree runs on CPU",
        ))
    }
}

/// Pluggable similarity & embedding tile construction kernel contract.
pub trait KernelPlugin: Send + Sync + 'static {
    /// Unique lowercase plugin identifier (e.g. `"cpu_simd"`, `"cpu_roaring"`, `"wgpu"`, `"cuda"`).
    fn name(&self) -> &str;

    /// Execution tier (`LocalCpu`, `LocalGpu`, `ExternalPlugin`, `Distributed`).
    fn tier(&self) -> BackendTier;

    /// Probe whether hardware drivers are ready at runtime.
    fn check_available(&self) -> std::result::Result<(), String>;

    /// Declare support for a tiled construction kernel.
    fn supports_kernel(&self, op: KernelOp) -> Support;

    /// Maximum Top-K neighbors per vertex supported by this kernel (`usize::MAX` for CPU).
    fn max_top_k(&self) -> usize {
        usize::MAX
    }

    fn jaccard_tile(
        &self,
        anchor_shard: &EntityTileShard,
        incoming_shard: &EntityTileShard,
        idf_weights: &[f32],
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let _ = (
            anchor_shard,
            incoming_shard,
            idf_weights,
            threshold_tau,
            workspace,
        );
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::Jaccard,
            "exact rarity-prefix filtered Jaccard (build_jaccard) is a CPU/Distributed algorithm; use build_minhash or build_cosine_knn for GPU execution",
        ))
    }

    fn minhash_tile(
        &self,
        anchor_sigs: &DophSignatureShard,
        incoming_sigs: &DophSignatureShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let _ = (anchor_sigs, incoming_sigs, threshold_tau, workspace);
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::MinHash,
            "DOPH MinHash tile kernel is not implemented on this backend",
        ))
    }

    fn cosine_knn_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let _ = (anchor_vecs, incoming_vecs, threshold_tau, workspace);
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::CosineKnn,
            "Cosine KNN tile kernel is not implemented on this backend",
        ))
    }

    /// Half-precision (`f16` storage, `f32` accumulation) Cosine KNN tile kernel.
    ///
    /// GPU backends override this with packed `f16x2` (`unpack2x16float` / CUDA half2) shaders;
    /// CPU backends quantize inputs through IEEE-754 binary16 and accumulate via SIMD `f32` GEMM.
    fn cosine_knn_f16_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let quantize_shard = |sh: &VectorTileShard| -> VectorTileShard {
            let qdata: Vec<f32> = sh
                .normalized_data
                .iter()
                .map(|&v| crate::types::f16_bits_to_f32(crate::types::f32_to_f16_bits(v)))
                .collect();
            VectorTileShard {
                start_node_id: sh.start_node_id,
                num_nodes: sh.num_nodes,
                dim: sh.dim,
                normalized_data: qdata,
                is_zero_vec: sh.is_zero_vec.clone(),
            }
        };
        let qa = quantize_shard(anchor_vecs);
        let qb = quantize_shard(incoming_vecs);
        self.cosine_knn_tile(&qa, &qb, threshold_tau, workspace)
    }

    /// Programmable feature-driven Top-$K$ edge construction over `anchor_range` $\times$ `incoming_range`.
    #[allow(clippy::too_many_arguments)]
    fn custom_edge_kernel_tile(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
        anchor_start: usize,
        anchor_count: usize,
        incoming_start: usize,
        incoming_count: usize,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let _ = (
            nodes,
            spec,
            anchor_start,
            anchor_count,
            incoming_start,
            incoming_count,
            workspace,
        );
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::CustomEdgeKernel,
            "custom edge kernel is not implemented on this backend",
        ))
    }
}
