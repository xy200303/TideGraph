//! Pre-bound community and triangle-counting workspaces prepared by `tg-runtime`.
//! Compute kernels receive borrowed slices and projections without touching resource budgets.

use crate::{AnalyticsOp, symmetric::Rows, triangles::Dag, triangles::Intersection};
use std::sync::atomic::AtomicU64;
use tg_core::{CsrGraph, IncomingCscIndex, Result, Workspace};

pub const CONTRACT_VERSION: u16 = 2;

/// Workspace inputs for Batagelj-Zaversnik resident CSR K-core peeling.
/// `degrees` starts zeroed (`len == N`), `seen` starts filled with `u32::MAX` (`len == N`),
/// and degree buckets are dynamically allocated from `workspace` once the deduplicated
/// maximum simple degree is observed during the degree pass.
pub struct KCoreCsrWork<'a> {
    pub workspace: &'a Workspace,
    pub degrees: &'a mut [u32],
    pub seen: &'a mut [u32],
}

/// Workspace inputs for out-of-core streaming active-degree K-core peeling.
/// Both `core` and `seen` start filled with `u32::MAX` (`len == N`).
pub struct KCoreStreamWork<'a> {
    pub workspace: &'a Workspace,
    pub core: &'a mut [u32],
    pub seen: &'a mut [u32],
}

/// Pre-allocated workspace for synchronous weighted Label Propagation over a resident CSR.
/// `current` starts initialized to `0..N as u32`, `next` has length `N`, and `row_buffers`
/// provides one pre-reserved voting scratch vector per Rayon chunk of `chunk_width` rows.
pub struct LpaCsrWork<'a> {
    pub current: &'a mut [u32],
    pub next: &'a mut [u32],
    pub chunk_width: usize,
    pub row_buffers: &'a mut [Vec<(u32, f32)>],
}

/// Pre-allocated workspace for out-of-core streaming weighted Label Propagation.
/// `current` starts initialized to `0..N as u32`, `next` has length `N`, and `row_buffer`
/// is pre-reserved to `rows.max_row()` incident entries.
pub struct LpaStreamWork<'a> {
    pub current: &'a mut [u32],
    pub next: &'a mut [u32],
    pub row_buffer: &'a mut Vec<(u32, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    KCoreCsr,
    KCoreStream,
    LpaCsr,
    LpaStream,
    TrianglesCsr,
    TrianglesStream,
}

impl Kind {
    pub fn matches_operation(self, op: AnalyticsOp) -> bool {
        match self {
            Self::KCoreCsr | Self::KCoreStream => op == AnalyticsOp::KCore,
            Self::LpaCsr | Self::LpaStream => op == AnalyticsOp::Lpa,
            Self::TrianglesCsr | Self::TrianglesStream => {
                matches!(
                    op,
                    AnalyticsOp::Triangles | AnalyticsOp::ClusteringCoefficient
                )
            }
        }
    }
}

#[derive(Clone, Copy)]
pub enum Entry {
    KCoreCsr(fn(&CsrGraph, Option<&IncomingCscIndex>, KCoreCsrWork<'_>) -> Result<()>),
    KCoreStream(fn(&mut Rows<'_>, KCoreStreamWork<'_>) -> Result<()>),
    LpaCsr(fn(&CsrGraph, Option<&IncomingCscIndex>, u32, LpaCsrWork<'_>) -> usize),
    LpaStream(fn(&mut Rows<'_>, bool, u32, LpaStreamWork<'_>) -> Result<usize>),
    TrianglesCsr(fn(&Dag, &[AtomicU64], &mut [[u64; 64]])),
    TrianglesStream(fn() -> Box<dyn Intersection>),
}

#[derive(Clone, Copy)]
pub struct Kernel {
    pub name: &'static str,
    pub contract_version: u16,
    pub entry: Entry,
}

impl Kernel {
    pub fn kind(self) -> Kind {
        match self.entry {
            Entry::KCoreCsr(_) => Kind::KCoreCsr,
            Entry::KCoreStream(_) => Kind::KCoreStream,
            Entry::LpaCsr(_) => Kind::LpaCsr,
            Entry::LpaStream(_) => Kind::LpaStream,
            Entry::TrianglesCsr(_) => Kind::TrianglesCsr,
            Entry::TrianglesStream(_) => Kind::TrianglesStream,
        }
    }
}
