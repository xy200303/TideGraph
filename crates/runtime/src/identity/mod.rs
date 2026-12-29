//! Identity of an immutable CSR or catalog in this process. Weak references
//! prevent address reuse without pinning graph storage for a derived result.
mod content;
use crate::Graph;
pub(crate) use content::{catalog_source, graph_hash};
use std::sync::{Arc, Weak};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

#[derive(Debug, Clone)]
pub(crate) enum Snapshot {
    Csr(Weak<CsrGraph>),
    Chunks(Weak<DiskGraphCatalog>),
}

impl Snapshot {
    pub(crate) fn of(graph: &Graph) -> Result<Self> {
        if graph.needs_csr_compaction() {
            return Err(Error::InvalidArgument(
                "compact pending updates before binding a snapshot".into(),
            ));
        }
        if let Some(disk) = graph.as_disk_catalog_arc() {
            return Ok(Self::Chunks(Arc::downgrade(&disk)));
        }
        Ok(Self::Csr(Arc::downgrade(&graph.shared_csr()?)))
    }
    pub(crate) fn matches(&self, current: &Self) -> bool {
        match (self, current) {
            (Self::Csr(a), Self::Csr(b)) => a.ptr_eq(b),
            (Self::Chunks(a), Self::Chunks(b)) => a.ptr_eq(b),
            _ => false,
        }
    }
}
