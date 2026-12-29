//! Single-pass weak connectivity. The output column doubles as the parent forest.
//! Only a paged entry may fault mutable state to disk.
use crate::Implementation;
use serde::Serialize;
use tg_core::{
    CancellationToken, CsrGraph, DiskGraphCatalog, Result, catalog::EdgeScan,
    workspace::VertexPages,
};

pub const CONTRACT_VERSION: u16 = 2;

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Work {
    pub components: usize,
    pub entries: usize,
    pub chunks_read: usize,
    /// Borrowed CSR fragments consumed, including continuation pages.
    pub pages_read: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Csr,
    Chunks,
    Prefetch,
    Paged,
}

pub type ChunkFn = fn(&DiskGraphCatalog, &mut [u32], &CancellationToken) -> Result<Work>;

#[derive(Clone, Copy)]
pub enum Entry {
    Csr(fn(&CsrGraph, &mut [u32], &CancellationToken) -> Result<Work>),
    Chunks(fn(EdgeScan<'_>, &mut [u32], &CancellationToken) -> Result<Work>),
    Prefetch(ChunkFn),
    Paged(fn(EdgeScan<'_>, &mut VertexPages, &CancellationToken) -> Result<Work>),
}

#[derive(Clone, Copy)]
pub struct Kernel {
    pub contract_version: u16,
    pub name: &'static str,
    pub entry: Entry,
}

impl Kernel {
    pub fn layout(self) -> Layout {
        match self.entry {
            Entry::Csr(_) => Layout::Csr,
            Entry::Chunks(_) => Layout::Chunks,
            Entry::Prefetch(_) => Layout::Prefetch,
            Entry::Paged(_) => Layout::Paged,
        }
    }
}

pub fn kernel(implementations: &[Implementation], layout: Layout) -> Option<Kernel> {
    implementations.iter().find_map(|item| match item {
        Implementation::Wcc(k)
            if k.contract_version == CONTRACT_VERSION && k.layout() == layout =>
        {
            Some(*k)
        }
        _ => None,
    })
}

/// A weak-component hook always lowers an ID. At position u, any
/// smaller parent already holds its dense label. Arbitrary community
/// assignments do not have this invariant and need their own compaction.
pub fn compact(labels: &mut [u32], cancel: &CancellationToken) -> Result<usize> {
    let mut next = 0;
    for u in 0..labels.len() {
        if u % 65536 == 0 {
            cancel.check()?;
        }
        let parent = labels[u] as usize;
        labels[u] = if parent == u {
            next += 1;
            next - 1
        } else {
            if parent > u {
                return Err(tg_core::Error::InvalidArgument(
                    "WCC parent must not exceed its node ID".into(),
                ));
            }
            labels[parent]
        };
    }
    Ok(next as usize)
}

/// The complete flag word is required. Missing readback is not convergence.
pub fn changed(flag: &[u32]) -> Result<bool> {
    match flag {
        [0] => Ok(false),
        [1] => Ok(true),
        _ => Err(tg_core::Error::Internal(
            "invalid WCC convergence flag".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotone_compaction_and_convergence_reject_invalid_state() -> Result<()> {
        let token = CancellationToken::default();
        let mut path = [0, 0, 1, 3, 2, 3, 6, 5];
        assert_eq!(compact(&mut path, &token)?, 3);
        assert_eq!(path, [0, 0, 0, 1, 0, 1, 2, 1]);
        assert!(compact(&mut [1, 0], &token).is_err());
        assert!(compact(&mut [0, u32::MAX], &token).is_err());
        assert!(changed(&[]).is_err());
        assert!(changed(&[2]).is_err());
        assert!(changed(&[0, 1]).is_err());
        assert!(!changed(&[0])? && changed(&[1])?);
        Ok(())
    }
}
