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

    /// Preparation is called once before the first anchor block. The returned
    /// callable may borrow node columns and owns its compiled device program.
    fn prepare_edge_tile<'a>(
        &'a self,
        _nodes: &'a NodeFeatureTable,
        _spec: &'a EdgeKernelSpec,
    ) -> Result<crate::EdgeTile<'a>> {
        Err(unsupported_kernel_op(
            self.name(),
            KernelOp::CustomEdgeKernel,
            "no tiled rule executor",
        ))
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
