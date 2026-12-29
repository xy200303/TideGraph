//! Registered BFS input shapes for ordered, bounded result delivery.
//! The caller owns the state and chooses its residence before entering a kernel.
use crate::Implementation;
use serde::Serialize;
use tg_core::{CancellationToken, CsrGraph, Result, catalog::SelectedRows, workspace::VertexPages};
use tg_model::BackingKind;

pub const BFS_CONTRACT_VERSION: u16 = 3;

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct BfsWork {
    pub levels: usize,
    pub visited_nodes: usize,
    pub chunks_read: usize,
    pub pages_read: usize,
    pub edges_scanned: u64,
    pub chunk_cache_hits: usize,
    pub chunk_cache_peak_bytes: usize,
    pub chunk_cache_pressure_releases: usize,
    pub sparse_levels: usize,
    pub dense_levels: usize,
}

#[derive(Clone, Copy)]
pub enum BfsEntry {
    Csr {
        ordered: fn(&CsrGraph, u32, &mut [u32], &CancellationToken) -> Result<BfsWork>,
        queue: fn(&CsrGraph, u32, &mut [u32], &mut Vec<u32>) -> Result<()>,
    },
    Chunks {
        flat: fn(SelectedRows<'_>, u32, &mut [u32], &CancellationToken) -> Result<BfsWork>,
        paged: fn(SelectedRows<'_>, u32, &mut VertexPages, &CancellationToken) -> Result<BfsWork>,
    },
}

#[derive(Clone, Copy)]
pub struct BfsKernel {
    pub contract_version: u16,
    pub name: &'static str,
    pub entry: BfsEntry,
    /// Auxiliary state excluding the distance vector and graph window.
    pub workspace_bytes: fn(usize) -> Result<usize>,
}

pub fn bfs_kernel(implementations: &[Implementation], backing: BackingKind) -> Option<BfsKernel> {
    implementations.iter().find_map(|implementation| {
        let Implementation::Bfs(kernel) = implementation else {
            return None;
        };
        (kernel.contract_version == BFS_CONTRACT_VERSION
            && matches!(
                (backing, kernel.entry),
                (BackingKind::InMemory, BfsEntry::Csr { .. })
                    | (BackingKind::DiskScanned, BfsEntry::Chunks { .. })
            ))
        .then_some(*kernel)
    })
}
