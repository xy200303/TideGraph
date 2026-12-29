//! Synchronous weighted PageRank. A registration promises one concrete input
//! and state layout. The kernel never decides whether memory can spill.
use crate::Implementation;
use serde::Serialize;
use tg_core::{
    CancellationToken, CsrGraph, Error, IncomingCscIndex, Result,
    catalog::{ChunkWindow, WeightedScan},
    workspace::{PageIo, VertexPages},
};
use tg_model::BackingKind;

pub const PAGERANK_CONTRACT_VERSION: u16 = 2;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct PageRankParams {
    pub alpha: f32,
    pub max_iters: u32,
    pub tol_l1: f32,
}

impl Default for PageRankParams {
    fn default() -> Self {
        Self {
            alpha: 0.85,
            max_iters: 50,
            tol_l1: 1e-6,
        }
    }
}

impl PageRankParams {
    pub fn validate(self) -> Result<()> {
        if !(0.0..1.0).contains(&self.alpha)
            || self.max_iters == 0
            || !self.tol_l1.is_finite()
            || self.tol_l1 < 0.0
        {
            return Err(Error::InvalidArgument("PageRank requires 0 <= alpha < 1, positive max_iters and finite non-negative tol_l1".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PageRankStorage {
    Resident,
    PagedScores,
    Paged,
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct PageRankWork {
    pub iterations: u32,
    pub residual_l1: f32,
    pub converged: bool,
    /// Dangling score mass in the input of the last completed iteration.
    pub dangling_mass: f64,
    pub score_sum: f64,
    pub edges_scanned: u64,
    pub chunks_read: usize,
    pub edge_pages_read: usize,
    /// Weights read ahead to normalize a split row, separate from edge visits.
    pub weights_read_ahead: u64,
    pub chunk_cache_hits: usize,
    pub chunk_cache_peak_bytes: usize,
    pub chunk_cache_pressure_releases: usize,
    pub accumulator_io: PageIo,
}

type CsrRun = fn(
    &CsrGraph,
    PageRankParams,
    &CancellationToken,
    &mut [f32],
    &mut [f64],
) -> Result<PageRankWork>;
/// Pull borrows the shared index and private arrays. The latest scores
/// are always in `scores[0]` when the kernel returns.
pub struct PullWorkspace<'a> {
    pub csc: &'a IncomingCscIndex,
    pub scores: &'a mut [Vec<f32>; 2],
    pub out_weight_sums: &'a mut [f64],
    pub normalized: &'a mut [f32],
    pub personalized: Option<(&'a [u32], &'a mut [f32])>,
}

pub type PullRun = fn(&CsrGraph, PageRankParams, PullWorkspace<'_>) -> Result<(u32, f32)>;

pub enum RankRows<'a> {
    Csr(&'a CsrGraph),
    Chunks(&'a mut ChunkWindow<'a>),
    Pages(WeightedScan<'a>),
}

impl RankRows<'_> {
    pub fn num_nodes(&self) -> usize {
        match self {
            Self::Csr(graph) => graph.num_nodes,
            Self::Chunks(window) => window.num_nodes(),
            Self::Pages(scan) => scan.num_nodes(),
        }
    }
}

pub type FlatRun = fn(
    RankRows<'_>,
    PageRankParams,
    &CancellationToken,
    &mut [f32],
    &mut [f64],
    Option<&[u32]>,
) -> Result<PageRankWork>;

type ChunkRun<S, A> =
    fn(RankRows<'_>, PageRankParams, &CancellationToken, &mut S, &mut A) -> Result<PageRankWork>;

#[derive(Clone, Copy)]
pub enum PageRankEntry {
    Csr(CsrRun),
    Csc(PullRun),
    Chunks(FlatRun),
    PagedScores(ChunkRun<VertexPages<f32>, [f64]>),
    Paged(ChunkRun<VertexPages<f32>, VertexPages<f64>>),
}

#[derive(Clone, Copy)]
pub struct PageRankKernel {
    pub contract_version: u16,
    pub name: &'static str,
    pub entry: PageRankEntry,
}

pub fn pagerank_kernel(
    implementations: &[Implementation],
    backing: BackingKind,
    storage: PageRankStorage,
) -> Option<PageRankKernel> {
    implementations.iter().find_map(|implementation| {
        let Implementation::PageRank(kernel) = implementation else {
            return None;
        };
        (kernel.contract_version == PAGERANK_CONTRACT_VERSION
            && matches!(
                (backing, storage, kernel.entry),
                (
                    BackingKind::InMemory,
                    PageRankStorage::Resident,
                    PageRankEntry::Csr(_)
                ) | (
                    BackingKind::DiskScanned,
                    PageRankStorage::Resident,
                    PageRankEntry::Chunks(_)
                ) | (
                    BackingKind::DiskScanned,
                    PageRankStorage::PagedScores,
                    PageRankEntry::PagedScores(_)
                ) | (
                    BackingKind::DiskScanned,
                    PageRankStorage::Paged,
                    PageRankEntry::Paged(_)
                )
            ))
        .then_some(*kernel)
    })
}
