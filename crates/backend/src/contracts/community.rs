//! Pre-bound community and triangle-counting workspaces prepared by `tg-runtime`.
//! Compute kernels receive borrowed slices and projections without touching resource budgets.

use crate::{AnalyticsOp, symmetric::Rows, triangles::Dag, triangles::Intersection};
use std::sync::atomic::AtomicU64;
use tg_core::{CsrGraph, IncomingCscIndex, Result, Workspace};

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

pub type Labels = Result<(tg_core::ResultBuffer<u32>, usize)>;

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
    LpaCsr(fn(&CsrGraph, Option<&IncomingCscIndex>, u32, &Workspace) -> Labels),
    LpaStream(fn(&mut Rows<'_>, bool, u32, &Workspace) -> Labels),
    TrianglesCsr(fn(&Dag, &[AtomicU64], &mut [[u64; 64]])),
    TrianglesStream(fn() -> Box<dyn Intersection>),
}

#[derive(Clone, Copy)]
pub struct Kernel {
    pub name: &'static str,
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
