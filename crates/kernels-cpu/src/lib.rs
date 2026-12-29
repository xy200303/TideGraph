//! `tg-kernels-cpu`: Pure multi-core CPU similarity & embedding construction kernel plugins
//! (`CpuSimdKernelPlugin` and `CpuRoaringKernelPlugin`).
//!
//! Strictly isolated from GPU drivers, filesystem I/O, environment variables, and networking.

pub mod approx_minhash;
pub mod cosine_knn;
pub mod custom_build;
pub mod exact_join;

use tg_backend::{
    BackendTier, DophSignatureShard, EdgeKernelSpec, KernelOp, KernelPlugin, NodeFeatureTable,
    Support, TopKHeapWorkspace,
};
use tg_core::{EntityTileShard, Result, VectorTileShard};

pub use approx_minhash::minhash_topk_cpu_simd_inplace;
pub use cosine_knn::cosine_knn_topk_cpu_simd_inplace;
pub use custom_build::{map_edges_kernel_cpu, prepare_edge_tile_cpu_rayon};
pub use exact_join::{
    compute_prefix_len, jaccard_topk_cpu_roaring_inplace, jaccard_topk_cpu_simd_inplace,
    sorted_weighted_intersection,
};

/// Default multi-core CPU SIMD / flat CSR prefix-filtered construction kernel plugin (`"cpu_simd"`).
#[derive(Debug, Default)]
pub struct CpuSimdKernelPlugin;

impl KernelPlugin for CpuSimdKernelPlugin {
    fn name(&self) -> &str {
        "cpu_simd"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalCpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Ok(())
    }

    fn supports_kernel(&self, _op: KernelOp) -> Support {
        Support::Full
    }

    fn jaccard_tile(
        &self,
        anchor_shard: &EntityTileShard,
        incoming_shard: &EntityTileShard,
        idf_weights: &[f32],
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        jaccard_topk_cpu_simd_inplace(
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
        minhash_topk_cpu_simd_inplace(anchor_sigs, incoming_sigs, threshold_tau, workspace)
    }

    fn cosine_knn_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        cosine_knn_topk_cpu_simd_inplace(anchor_vecs, incoming_vecs, threshold_tau, workspace)
    }

    fn prepare_edge_tile<'a>(
        &'a self,
        nodes: &'a NodeFeatureTable,
        spec: &'a EdgeKernelSpec,
    ) -> Result<tg_backend::EdgeTile<'a>> {
        prepare_edge_tile_cpu_rayon(nodes, spec)
    }
    fn build_edge_candidates(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
        anchors: std::ops::Range<usize>,
    ) -> Result<tg_core::CsrGraph> {
        custom_build::build_candidate_rows_cpu(nodes, spec, anchors)
    }

    fn rule_block_entry(&self) -> Option<tg_backend::RuleBlockEntry> {
        Some(custom_build::blocks::ENTRY)
    }

    fn rule_stream_entry(&self) -> Option<tg_backend::RuleStreamEntry> {
        Some(custom_build::stream::ENTRY)
    }

    fn edge_attrs_entry(&self) -> Option<tg_backend::EdgeAttrsEntry> {
        Some(custom_build::attach_edge_attrs_cpu_rayon)
    }
    fn map_edges_entry(&self) -> Option<tg_backend::MapEdgesEntry> {
        Some(map_edges_kernel_cpu)
    }
}

/// Multi-core CPU CRoaring compressed bitmap construction kernel plugin (`"cpu_roaring"`).
#[derive(Debug, Default)]
pub struct CpuRoaringKernelPlugin;

impl KernelPlugin for CpuRoaringKernelPlugin {
    fn name(&self) -> &str {
        "cpu_roaring"
    }

    fn tier(&self) -> BackendTier {
        BackendTier::LocalCpu
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Ok(())
    }

    fn supports_kernel(&self, _op: KernelOp) -> Support {
        Support::Full
    }

    fn jaccard_tile(
        &self,
        anchor_shard: &EntityTileShard,
        incoming_shard: &EntityTileShard,
        idf_weights: &[f32],
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        jaccard_topk_cpu_roaring_inplace(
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
        minhash_topk_cpu_simd_inplace(anchor_sigs, incoming_sigs, threshold_tau, workspace)
    }

    fn cosine_knn_tile(
        &self,
        anchor_vecs: &VectorTileShard,
        incoming_vecs: &VectorTileShard,
        threshold_tau: f32,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        cosine_knn_topk_cpu_simd_inplace(anchor_vecs, incoming_vecs, threshold_tau, workspace)
    }

    fn prepare_edge_tile<'a>(
        &'a self,
        nodes: &'a NodeFeatureTable,
        spec: &'a EdgeKernelSpec,
    ) -> Result<tg_backend::EdgeTile<'a>> {
        prepare_edge_tile_cpu_rayon(nodes, spec)
    }
    fn build_edge_candidates(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
        anchors: std::ops::Range<usize>,
    ) -> Result<tg_core::CsrGraph> {
        custom_build::build_candidate_rows_cpu(nodes, spec, anchors)
    }

    fn rule_block_entry(&self) -> Option<tg_backend::RuleBlockEntry> {
        Some(custom_build::blocks::ENTRY)
    }

    fn rule_stream_entry(&self) -> Option<tg_backend::RuleStreamEntry> {
        Some(custom_build::stream::ENTRY)
    }

    fn edge_attrs_entry(&self) -> Option<tg_backend::EdgeAttrsEntry> {
        Some(custom_build::attach_edge_attrs_cpu_rayon)
    }
    fn map_edges_entry(&self) -> Option<tg_backend::MapEdgesEntry> {
        Some(map_edges_kernel_cpu)
    }
}
