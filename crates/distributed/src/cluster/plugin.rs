//! `DistributedClusterPlugin` definition and `AnalyticsPlugin` / `DistributedFeatureBuilder` trait wiring.

use crate::ops::rank::PullStepMode;
use crate::protocol::{OP_PING, PeerConnectionPool};
use crate::transport::TransportStats;
use bytes::Bytes;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, CommunityResult, DistributedFeatureBuilder,
    EdgeKernelSpec, Engine, HitsResult, ImplicitPprResult, NodeFeatureTable, PageRankResult,
    PropagateResult, PropagateSpec, QualityObjective, Support, TriangleResult,
};
use tg_core::{CsrGraph, Error, Result};
use tg_model::{BackingKind, FeatureView, GraphView};

pub(crate) enum ClusterMode {
    InProc {
        world_size: usize,
        local_engine: Engine,
    },
    TcpPeers {
        pool: Arc<PeerConnectionPool>,
    },
}

/// Distributed execution plugin implementing partitioned PIE/BSP graph analytics and distributed
/// similarity graph construction without unidirectional rings or bandwidth rate-limiters.
pub struct DistributedClusterPlugin {
    pub(crate) name: String,
    pub(crate) mode: ClusterMode,
    pub(crate) pull_partitioning: super::PullPartitioning,
    pub(crate) shared_root: Option<PathBuf>,
    pub(crate) checkpoint_dir: Option<PathBuf>,
    pub(crate) checkpoint_interval: u32,
    pub(crate) tx_bytes: AtomicU64,
    pub(crate) rx_bytes: AtomicU64,
    pub(crate) messages_sent: AtomicU64,
    pub(crate) release_failures: AtomicU64,
    pub(crate) top_k_stats: std::sync::Mutex<crate::TopKStats>,
    pub(crate) pull_stats: std::sync::Mutex<crate::PullStats>,
    pub(crate) wcc_stats: std::sync::Mutex<crate::WccStats>,
}

impl DistributedClusterPlugin {
    pub(crate) fn probe(&self) -> Result<()> {
        match &self.mode {
            ClusterMode::InProc { .. } => Ok(()),
            ClusterMode::TcpPeers { pool } => {
                crate::coordinator::controls(pool.len(), |rank| {
                    pool.call(
                        rank,
                        OP_PING,
                        0,
                        Bytes::new(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    Ok(())
                })
                .0
            }
        }
    }

    pub(crate) fn world_size(&self) -> usize {
        match &self.mode {
            ClusterMode::InProc { world_size, .. } => *world_size,
            ClusterMode::TcpPeers { pool } => pool.len(),
        }
    }

    pub(crate) fn stats(&self) -> TransportStats {
        TransportStats {
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
            messages_sent: self.messages_sent.load(Ordering::Relaxed),
        }
    }
}

impl AnalyticsPlugin for DistributedClusterPlugin {
    fn distributed_builder(self: Arc<Self>) -> Option<Arc<dyn DistributedFeatureBuilder>> {
        Some(self)
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn tier(&self) -> BackendTier {
        BackendTier::Distributed
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        self.probe().map_err(|error| error.to_string())
    }

    fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
        match op {
            AnalyticsOp::DegreeCentrality
            | AnalyticsOp::EigenvectorCentrality
            | AnalyticsOp::KatzCentrality
            | AnalyticsOp::PageRank
            | AnalyticsOp::Ppr
            | AnalyticsOp::ImplicitPpr
            | AnalyticsOp::Hits
            | AnalyticsOp::Bfs
            | AnalyticsOp::Sssp
            | AnalyticsOp::Wcc
            | AnalyticsOp::Leiden
            | AnalyticsOp::Lpa
            | AnalyticsOp::KCore
            | AnalyticsOp::Triangles
            | AnalyticsOp::ClusteringCoefficient
            | AnalyticsOp::Propagate => Support::Full,
            _ => Support::None(
                "operator is not implemented on tg-distributed; use Engine::Cpu, Engine::Gpu, or Engine::named(\"graphscope\")",
            ),
        }
    }

    fn degree_centrality(
        &self,
        g: &GraphView<'_>,
        weighted: bool,
    ) -> Result<tg_core::ResultBuffer<f32>> {
        self.run_degree_centrality(g, weighted)
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        self.run_distributed_pull(g, PullStepMode::Eigenvector, None, 1.0, 0.0, max_iters, tol)
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
            return Err(Error::InvalidArgument(
                "Katz alpha must be > 0 and finite, beta must be finite".into(),
            ));
        }
        let mut res =
            self.run_distributed_pull(g, PullStepMode::Katz, None, alpha, beta, max_iters, tol)?;
        let norm_sq: f64 = res
            .scores
            .par_iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum();
        if norm_sq > 1e-24 && norm_sq.is_finite() {
            let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
            res.scores.par_iter_mut().for_each(|x| *x *= inv_norm);
        }
        Ok(res)
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        self.run_distributed_pull(
            g,
            PullStepMode::PageRank,
            None,
            alpha,
            0.0,
            max_iters,
            tol_l1,
        )
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        self.run_distributed_pull(
            g,
            PullStepMode::PageRank,
            Some(seeds),
            alpha,
            0.0,
            max_iters,
            tol_l1,
        )
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        self.run_wcc(g)
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        self.run_paths(g, source, crate::ops::paths::Algorithm::Bfs, |bits| bits)
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        self.run_bipartite(features, seeds, alpha, max_iters, tol_l1)
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        self.run_hits(g, max_iters, tol)
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, _delta: f32) -> Result<Vec<f32>> {
        self.run_paths(
            g,
            source,
            crate::ops::paths::Algorithm::Sssp,
            f32::from_bits,
        )
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<tg_core::ResultBuffer<u32>> {
        self.run_neighbors(g, crate::ops::neighbors::Algorithm::Core, u32::MAX)
            .map(|x| x.labels)
    }

    fn leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        self.run_distributed_leiden(g, resolution, objective)
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        self.run_neighbors(
            g,
            crate::ops::neighbors::Algorithm::Labels,
            max_iters.max(1),
        )
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        self.run_triangles(g)
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        self.run_propagation(g, spec)
    }
}

impl DistributedFeatureBuilder for DistributedClusterPlugin {
    fn shared_top_k(&self) -> Option<(usize, Engine)> {
        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => Some((*world_size, local_engine.clone())),
            ClusterMode::TcpPeers { .. } => None,
        }
    }

    fn dispatch_top_k(
        &self,
        workers: usize,
        run: &(dyn Fn(usize) -> Result<()> + Sync),
    ) -> Result<()> {
        let _ = crate::transport::TRAFFIC_MODEL_SHARED_TOP_K;
        if !matches!(&self.mode, ClusterMode::InProc { .. }) || workers > self.world_size() {
            return Err(Error::InvalidArgument(
                "invalid shared Top-K dispatch".into(),
            ));
        }
        // Each rank receives an index and writes directly to disjoint output
        // files or slices. No transport messages, row arrays or per-rank mesh.
        // Nested kernel parallelism shares the same pool. No peer barrier.
        (0..workers).into_par_iter().try_for_each(run)
    }

    fn top_k_layout(
        &self,
        request: tg_backend::TopKRequest<'_>,
        destination: &std::path::Path,
    ) -> Result<tg_backend::TopKLayout> {
        self.layout(request, destination)
    }

    fn write_top_k(
        &self,
        request: tg_backend::TopKRequest<'_>,
        writer: &mut tg_core::StreamingGraphArWriter,
        cancel: &tg_core::CancellationToken,
    ) -> Result<Vec<tg_backend::TopKReceipt>> {
        self.remote_graphar(request, writer, cancel)
    }

    fn build_top_k(&self, request: tg_backend::TopKRequest<'_>) -> Result<CsrGraph> {
        let ClusterMode::TcpPeers { pool } = &self.mode else {
            return Err(Error::BackendUnsupported {
                backend: self.name.clone(),
                algorithm: "build_top_k".into(),
                reason: "shared clusters require source-range dispatch".into(),
            });
        };
        self.remote_top_k(pool, request)
    }
    fn rule_workers(&self, destination: &std::path::Path) -> Result<usize> {
        let (pool, root) = self.shared_output()?;
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        if parent.canonicalize()? != root || destination.file_name().is_none() {
            return Err(Error::InvalidArgument(
                "rule output must be a direct child of the shared root".into(),
            ));
        }
        Ok(pool.len())
    }

    fn write_rule_pages(
        &self,
        request: tg_backend::RulePages<'_>,
        writer: &mut tg_core::StreamingGraphArWriter,
        cancel: &tg_core::CancellationToken,
    ) -> Result<Vec<tg_backend::TopKReceipt>> {
        self.remote_rules(request, writer, cancel)
    }

    fn build_rule_choices(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
    ) -> Result<CsrGraph> {
        self.run_build_rule_choices(nodes, spec)
    }
}
