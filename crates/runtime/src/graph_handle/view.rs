//! Zero-copy CSR/Arrow/timestamp/property views and borrowed `GraphView` projection.

use super::state::{Graph, GraphBacking};
use std::sync::Arc;
use tg_core::{ArrowCsrView, CsrGraph, DiskGraphCatalog, Error, RecordBatch, Result};
use tg_model::GraphView;

impl Graph {
    /// Clone the underlying `Arc<DiskGraphCatalog>` when this [`Graph`] is out-of-core (`DiskScanned`).
    pub fn as_disk_catalog_arc(&self) -> Option<Arc<DiskGraphCatalog>> {
        match &self.backing {
            GraphBacking::DiskScanned { catalog } => Some(Arc::clone(catalog)),
            GraphBacking::InMemory { .. } => None,
        }
    }

    /// Construct a borrowed [`GraphView`] for plugin execution (lazily compacting pending delta edges if any).
    #[inline]
    pub fn view(&self) -> Result<GraphView<'_>> {
        Ok(match &self.backing {
            GraphBacking::InMemory { state } => {
                GraphView::from_fragment(state.active_fragment()?, &self.cache)
            }
            GraphBacking::DiskScanned { catalog } => GraphView::from_catalog(catalog, &self.cache),
        })
    }

    /// Borrow underlying [`CsrGraph`] in $O(1)$ if `InMemory` (lazily compacting pending delta edges if any).
    pub fn as_csr(&self) -> Result<&CsrGraph> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.as_ref()),
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "zero-copy CSR slice view requires an InMemory graph (use mode=full or subgraph first)".into(),
            )),
        }
    }

    /// Borrow shared `Arc<CsrGraph>` for zero-copy DLPack / Arrow FFI buffer ownership pinning.
    pub fn shared_csr(&self) -> Result<Arc<CsrGraph>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(Arc::clone(&state.active_fragment()?.csr)),
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "zero-copy shared CSR requires an InMemory graph (use mode=full or subgraph first)"
                    .into(),
            )),
        }
    }

    /// Borrow zero-copy Arrow CSR buffers (`indptr`, `indices`, `weights`) in $O(1)$.
    pub fn as_arrow_csr(&self) -> Result<ArrowCsrView<'_>> {
        Ok(self.as_csr()?.as_arrow_csr())
    }

    /// Borrow raw `indptr` slice (`length == num_nodes + 1`) in $O(1)$.
    pub fn as_indptr(&self) -> Result<&[i64]> {
        Ok(&self.as_csr()?.indptr)
    }

    /// Borrow raw `indices` slice (`length == num_edges`) in $O(1)$.
    pub fn as_indices(&self) -> Result<&[u32]> {
        Ok(&self.as_csr()?.indices)
    }

    /// Borrow raw `weights` slice (`length == num_edges`) in $O(1)$.
    pub fn as_weights(&self) -> Result<&[f32]> {
        Ok(&self.as_csr()?.weights)
    }

    /// Borrow optional external string node labels (`length == num_nodes`) for `InMemory` graphs.
    pub fn node_names(&self) -> Option<&[String]> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                state.active_fragment().ok()?.csr.node_names.as_deref()
            }
            GraphBacking::DiskScanned { .. } => None,
        }
    }

    /// Load optional external string node labels (`length == num_nodes`) for either `InMemory` or `DiskScanned` graphs.
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.node_names.clone()),
            GraphBacking::DiskScanned { catalog } => catalog.load_node_names(),
        }
    }

    pub(crate) fn disk_catalog(&self) -> Result<&DiskGraphCatalog> {
        match &self.backing {
            GraphBacking::DiskScanned { catalog } => Ok(catalog),
            GraphBacking::InMemory { .. } => Err(Error::InvalidArgument(
                "disk_catalog requested on an InMemory graph".into(),
            )),
        }
    }

    /// True if per-edge millisecond timestamps are attached to this graph.
    pub fn has_timestamps(&self) -> bool {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                state.delta.has_timestamps(&state.base_fragment.csr)
            }
            GraphBacking::DiskScanned { catalog } => catalog.has_timestamps,
        }
    }

    /// Borrow per-edge millisecond timestamps (`length == num_edges`) when attached.
    pub fn as_timestamps_ms(&self) -> Result<Option<&[i64]>> {
        Ok(self.as_csr()?.timestamps_ms.as_deref())
    }

    /// Borrow attached multi-column Apache Arrow vertex property table if present.
    pub fn node_properties(&self) -> Result<Option<&RecordBatch>> {
        match &self.backing {
            GraphBacking::InMemory { .. } => Ok(self.as_csr()?.node_properties.as_ref()),
            GraphBacking::DiskScanned { catalog } => catalog.node_properties(),
        }
    }

    /// Borrow attached multi-column Apache Arrow edge property table if present.
    pub fn edge_properties(&self) -> Result<Option<&RecordBatch>> {
        match &self.backing {
            GraphBacking::InMemory { .. } => Ok(self.as_csr()?.edge_properties.as_ref()),
            GraphBacking::DiskScanned { catalog } => catalog.edge_properties(),
        }
    }
}
