//! Graph construction operator enumeration (`KernelOp`) and backend trait (`KernelPlugin`).

use serde::{Deserialize, Serialize};
use tg_core::{EntityTileShard, Error, Result, VectorTileShard};

use crate::doph_sig::DophSignatureShard;
use crate::programmable::{EdgeKernelSpec, NodeFeatureTable};
use crate::topk_heap::TopKHeapWorkspace;

use super::support::{BackendTier, OpPrecision, Support};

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
    /// Bounded rule construction into a caller-owned source block.
    StreamEdgeKernel,
    /// Compare two bounded pages of scalar rule columns.
    StreamRuleBlocks,
    /// Refine existing CSR entries with a rule.
    MapEdges,
}

impl KernelOp {
    /// Canonical list of all graph construction kernel operators.
    pub const ALL: [Self; 7] = [
        Self::Jaccard,
        Self::MinHash,
        Self::CosineKnn,
        Self::CustomEdgeKernel,
        Self::StreamEdgeKernel,
        Self::StreamRuleBlocks,
        Self::MapEdges,
    ];

    /// Snake-case method identifier used in diagnostics and capability JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jaccard => "build_jaccard",
            Self::MinHash => "build_minhash",
            Self::CosineKnn => "build_cosine_knn",
            Self::CustomEdgeKernel => "build_edges",
            Self::StreamEdgeKernel => "build_edges_stream",
            Self::StreamRuleBlocks => "build_edge_blocks",
            Self::MapEdges => "map_edges",
        }
    }

    /// Mathematical precision / approximation class of this graph construction kernel.
    pub fn precision(self) -> OpPrecision {
        match self {
            Self::Jaccard | Self::MapEdges => OpPrecision::Exact,
            Self::MinHash => OpPrecision::Heuristic,
            Self::CosineKnn
            | Self::CustomEdgeKernel
            | Self::StreamEdgeKernel
            | Self::StreamRuleBlocks => OpPrecision::ExactOrSampled,
        }
    }

    /// Concise factual note describing exactness vs sketch/quantization/blocking approximations.
    pub fn precision_note(self) -> &'static str {
        match self {
            Self::Jaccard => {
                "Lossless exact weighted/unweighted Jaccard Top-K via PPJoin prefix filtering"
            }
            Self::MinHash => "Randomized 64-byte DOPH 4-bit MinHash sketch approximation",
            Self::CosineKnn => {
                "Exact brute-force L2-normalized Top-K in F32 (default); quantized mixed-precision approximation in F16"
            }
            Self::MapEdges => "Evaluates the existing adjacency exactly",
            Self::CustomEdgeKernel | Self::StreamEdgeKernel | Self::StreamRuleBlocks => {
                "Exact over all pairs under CandidateBlocking::AllPairs; candidate-pruned under HashBucket or SortedWindow"
            }
        }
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

pub type JaccardTile =
    fn(&EntityTileShard, &EntityTileShard, &[f32], f32, &mut TopKHeapWorkspace) -> Result<()>;
pub type MinHashTile =
    fn(&DophSignatureShard, &DophSignatureShard, f32, &mut TopKHeapWorkspace) -> Result<()>;
pub type CosineTile =
    fn(&VectorTileShard, &VectorTileShard, f32, &mut TopKHeapWorkspace) -> Result<()>;
pub type PrepareTile =
    for<'a> fn(&'a NodeFeatureTable, &'a EdgeKernelSpec) -> Result<crate::EdgeTile<'a>>;

/// A cosine registration explicitly provides both public precision modes.
#[derive(Clone, Copy)]
pub struct CosineTiles {
    pub f32: CosineTile,
    pub f16: CosineTile,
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
    fn supports_kernel(&self, op: KernelOp) -> Support {
        let implemented = match op {
            KernelOp::Jaccard => self.jaccard_entry().is_some(),
            KernelOp::MinHash => self.minhash_entry().is_some(),
            KernelOp::CosineKnn => self.cosine_entry().is_some(),
            KernelOp::CustomEdgeKernel => self.edge_tile_entry().is_some(),
            KernelOp::StreamEdgeKernel => self.rule_stream_entry().is_some(),
            KernelOp::StreamRuleBlocks => self.rule_block_entry().is_some(),
            KernelOp::MapEdges => self.map_edges_entry().is_some(),
        };
        if implemented {
            Support::Full
        } else {
            Support::None("no registered construction kernel")
        }
    }

    fn jaccard_entry(&self) -> Option<JaccardTile> {
        None
    }
    fn minhash_entry(&self) -> Option<MinHashTile> {
        None
    }
    fn cosine_entry(&self) -> Option<CosineTiles> {
        None
    }
    fn edge_tile_entry(&self) -> Option<PrepareTile> {
        None
    }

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
        let run = self.jaccard_entry().ok_or_else(|| {
            unsupported_kernel_op(self.name(), KernelOp::Jaccard, "no registered tile kernel")
        })?;
        run(
            anchor_shard,
            incoming_shard,
            idf_weights,
            threshold_tau,
            workspace,
        )
    }

    fn minhash_tile(
        &self,
        anchor_sigs: &DophSignatureShard,
        incoming_sigs: &DophSignatureShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let run = self.minhash_entry().ok_or_else(|| {
            unsupported_kernel_op(self.name(), KernelOp::MinHash, "no registered tile kernel")
        })?;
        run(anchor_sigs, incoming_sigs, threshold_tau, workspace)
    }

    fn cosine_knn_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let run = self.cosine_entry().ok_or_else(|| {
            unsupported_kernel_op(
                self.name(),
                KernelOp::CosineKnn,
                "no registered tile kernel",
            )
        })?;
        (run.f32)(anchor_vecs, incoming_vecs, threshold_tau, workspace)
    }

    /// Half-precision (`f16` storage, `f32` accumulation) Cosine KNN tile kernel.
    ///
    /// GPU backends register packed `f16x2` (`unpack2x16float` / CUDA half2) shaders.
    /// CPU backends quantize inputs through IEEE-754 binary16 and accumulate via SIMD `f32` GEMM.
    fn cosine_knn_f16_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let run = self.cosine_entry().ok_or_else(|| {
            unsupported_kernel_op(
                self.name(),
                KernelOp::CosineKnn,
                "no registered tile kernel",
            )
        })?;
        (run.f16)(anchor_vecs, incoming_vecs, threshold_tau, workspace)
    }

    /// Preparation is called once before the first anchor block. The returned
    /// callable may borrow node columns and owns its compiled device program.
    fn prepare_edge_tile<'a>(
        &'a self,
        nodes: &'a NodeFeatureTable,
        spec: &'a EdgeKernelSpec,
    ) -> Result<crate::EdgeTile<'a>> {
        let run = self.edge_tile_entry().ok_or_else(|| {
            unsupported_kernel_op(
                self.name(),
                KernelOp::CustomEdgeKernel,
                "no registered tile kernel",
            )
        })?;
        run(nodes, spec)
    }

    /// Non-tiled candidate strategies and unbounded construction must be
    /// explicitly implemented. Return only owned source rows with global
    /// target IDs. Symmetry and output columns belong to the coordinator.
    fn build_edge_candidates(
        &self,
        _nodes: &NodeFeatureTable,
        _spec: &EdgeKernelSpec,
        _anchors: std::ops::Range<usize>,
    ) -> Result<tg_core::CsrGraph> {
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::CustomEdgeKernel,
            "requires bounded Top-K and all-pairs candidates",
        ))
    }

    /// A stream implementation must bound its temporary storage, finish one
    /// source block at a time and never allocate the complete adjacency.
    fn rule_stream_entry(&self) -> Option<crate::RuleStreamEntry> {
        None
    }

    /// Bounded scalar pages with a separate on-disk candidate index.
    fn rule_block_entry(&self) -> Option<crate::RuleBlockEntry> {
        None
    }

    /// A scoring kernel need not support expressions on the final adjacency.
    fn edge_attrs_entry(&self) -> Option<crate::EdgeAttrsEntry> {
        None
    }

    fn map_edges_entry(&self) -> Option<crate::MapEdgesEntry> {
        None
    }
}
