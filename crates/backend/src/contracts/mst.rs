//! Typed registrations couple a solver to its input view and its workspace estimator.
//! The entry point never receives a loading mode, engine name or algorithm selector.
use crate::Implementation;
use serde::Serialize;
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result, ResultBuffer, WorkspaceLease};
use tg_model::BackingKind;

/// Solvers project each non-loop edge independently and return edges ordered
/// by f32::total_cmp, then by canonical endpoints.
pub type ForestEdge = (u32, u32, f32);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MstAlgorithm {
    #[default]
    Boruvka,
    Kruskal,
}

impl std::str::FromStr for MstAlgorithm {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "boruvka" => Ok(Self::Boruvka),
            "kruskal" => Ok(Self::Kruskal),
            _ => Err(Error::InvalidArgument(
                "MST algorithm must be boruvka or kruskal".into(),
            )),
        }
    }
}

#[derive(Debug, Default)]
pub struct MstRun {
    pub edges: ResultBuffer<ForestEdge>,
    /// Number of passes over the solver input, excluding any conversion.
    pub passes: usize,
    pub chunks_read: usize,
}

#[derive(Clone, Copy)]
pub enum MstEntry {
    Csr(fn(&CsrGraph, &mut WorkspaceLease) -> Result<MstRun>),
    Chunks(fn(&DiskGraphCatalog, &mut WorkspaceLease) -> Result<MstRun>),
}

#[derive(Clone, Copy)]
pub struct MstKernel {
    pub algorithm: MstAlgorithm,
    pub name: &'static str,
    pub entry: MstEntry,
    /// Temporary host arrays, excluding input, chunk window and output.
    pub workspace_bytes: fn(usize, usize) -> Result<usize>,
}

pub fn mst_kernel(
    implementations: &[Implementation],
    algorithm: MstAlgorithm,
    backing: BackingKind,
) -> Option<MstKernel> {
    let mut conversion = None;
    for implementation in implementations {
        match implementation {
            Implementation::Mst(kernel) if kernel.algorithm == algorithm => {
                match (backing, kernel.entry) {
                    (BackingKind::InMemory, MstEntry::Csr(_))
                    | (BackingKind::DiskScanned, MstEntry::Chunks(_)) => return Some(*kernel),
                    (BackingKind::DiskScanned, MstEntry::Csr(_)) => conversion = Some(*kernel),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    conversion
}

pub fn forest_bytes(nodes: usize, entries: usize) -> Result<usize> {
    nodes
        .saturating_sub(1)
        .min(entries)
        .checked_mul(size_of::<ForestEdge>())
        .ok_or_else(|| Error::InvalidArgument("MST output size overflow".into()))
}
