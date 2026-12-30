//! One graph edit surface. A resident graph owns a mutable buffer, while
//! catalog readers pin sealed batches and never mutate the input directory.
use super::{BackendCache, DiskGraphCatalog, Error, Graph, GraphBacking, Result};
use std::{path::Path, sync::Arc};
use tg_core::{
    CancellationToken, CatalogSource, EdgeIdentity, GraphEdit, Headroom, RecordBatch, Resource,
    dynamic::FullDeltaEdge, export_graph_ipc,
};
use tg_model::Fragment;

/// Completed immutable files and the exact parent from which they were written.
pub struct DiskCompaction {
    parent: Arc<DiskGraphCatalog>,
    compacted: Arc<DiskGraphCatalog>,
    version: String,
}

impl Graph {
    /// Apply one borrowed batch. Validation and publication happen inside TG.
    pub fn apply_edit(&mut self, edit: GraphEdit<'_>) -> Result<()> {
        if edit.entries() == 0 {
            return Ok(());
        }
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                state.prepare_for_mutation();
                state.delta.apply(&state.base_fragment.csr, edit)?;
                self.cache = BackendCache::new();
                state.maybe_auto_compact()
            }
            GraphBacking::DiskScanned { catalog } => {
                *catalog = catalog.edited(edit)?;
                self.cache = BackendCache::new();
                Ok(())
            }
        }
    }

    /// Insert or replace all occurrences at each endpoint pair.
    pub fn add_edges(&mut self, edges: &[(u32, u32, f32)]) -> Result<()> {
        self.apply_edit(GraphEdit::Weighted(edges))
    }
    pub fn add_temporal_edges(&mut self, edges: &[(u32, u32, f32, i64)]) -> Result<()> {
        self.apply_edit(GraphEdit::Temporal(edges))
    }
    pub fn add_typed_edges(&mut self, edges: &[(u32, u32, f32, u16, i64)]) -> Result<()> {
        self.apply_edit(GraphEdit::Typed(edges))
    }
    /// Replace endpoint pairs with weight, time, type and provenance together.
    pub fn add_full_edges(&mut self, edges: &[FullDeltaEdge]) -> Result<()> {
        self.apply_edit(GraphEdit::Full(edges))
    }
    pub fn set_node_types(&mut self, updates: &[(u32, u16)]) -> Result<()> {
        self.apply_edit(GraphEdit::NodeTypes(updates))
    }
    /// Remove every occurrence matching a pair.
    pub fn remove_edges(&mut self, pairs: &[(u32, u32)]) -> Result<()> {
        self.apply_edit(GraphEdit::Remove(pairs))
    }
    /// Remove exactly one visible occurrence per unique nonzero identity.
    pub fn remove_edges_by_id(&mut self, ids: &[EdgeIdentity]) -> Result<()> {
        self.apply_edit(GraphEdit::RemoveById(tg_core::EdgeTargets::rows(ids)))
    }

    /// Borrow a validated Arrow batch and seal one atomic removal operation.
    pub fn remove_edges_by_id_batch(&mut self, batch: &tg_core::RecordBatch) -> Result<()> {
        self.apply_edit(GraphEdit::RemoveById(tg_core::EdgeTargets::from_batch(
            batch,
        )?))
    }

    /// Compact with an exclusive handle. Use prepare/install separately
    /// when a writer should remain available during the export.
    pub fn compact_disk(&mut self, path: &Path, cancel: &CancellationToken) -> Result<()> {
        let prepared = self.prepare_disk_compaction(path, cancel)?;
        cancel.check()?;
        self.install_disk_compaction(prepared)
    }

    /// Write a fresh IPC generation, or a GraphAr directory for Arrow properties. The old graph can keep
    /// serving reads or receive writes while a clone performs this work.
    pub fn prepare_disk_compaction(
        &self,
        path: &Path,
        cancel: &CancellationToken,
    ) -> Result<DiskCompaction> {
        let parent = self
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::InvalidArgument("expected a disk graph".into()))?;
        let source = if parent.has_property_tables() {
            parent.export_graphar_cancellable(path, parent.chunk_nodes, cancel)?;
            CatalogSource::GraphAr { root_dir: path }
        } else {
            parent.export_ipc_cancellable(path, cancel)?;
            CatalogSource::Ipc {
                prefix: path,
                chunk_nodes: parent.chunk_nodes,
            }
        };
        cancel.check()?;
        let version = source.version()?;
        let bytes = source.mount_bytes(source.index_bytes()?)?;
        let budget = Arc::clone(parent.resource_budget());
        let quota = budget.reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)?;
        let catalog = source.open()?.retain_mount(quota, bytes, budget)?;
        source.verify(&version)?;
        if catalog.num_nodes != parent.num_nodes
            || catalog.edge_counts() != parent.edge_counts()
            || catalog.directed != parent.directed
            || catalog.max_degree != parent.max_degree
        {
            return Err(Error::InvalidArgument(
                "compaction changed graph metadata".into(),
            ));
        }
        cancel.check()?;
        Ok(DiskCompaction {
            parent,
            compacted: Arc::new(catalog),
            version,
        })
    }

    /// Install only over the same parent. A failed install never deletes a
    /// completed export. Its path belongs to the caller.
    pub fn install_disk_compaction(&mut self, prepared: DiskCompaction) -> Result<()> {
        let GraphBacking::DiskScanned { catalog } = &mut self.backing else {
            return Err(Error::InvalidArgument("expected a disk graph".into()));
        };
        if !Arc::ptr_eq(catalog, &prepared.parent) {
            return Err(Error::InvalidArgument(
                "stale disk compaction parent".into(),
            ));
        }
        catalog.verify_base()?;
        prepared.compacted.verify_files(&prepared.version)?;
        *catalog = prepared.compacted;
        self.cache = BackendCache::new();
        Ok(())
    }
}

impl Graph {
    /// Explicitly compact buffered delta insertions and tombstones into the base 64B-aligned CSR.
    pub fn compact(&mut self) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                // Physical compaction leaves the logical snapshot unchanged.
                state.compact_now()
            }
            GraphBacking::DiskScanned { catalog } if catalog.has_pending_changes() => Err(Error::InvalidArgument(
                "disk compaction needs a fresh IPC destination, use compact_to_ipc or prepare_disk_compaction".into(),
            )),
            GraphBacking::DiskScanned { .. } => Ok(()),
        }
    }

    /// Stream a single-pass two-pointer linear merge of the base CSR and any pending delta
    /// insertions/tombstones directly to 64-byte aligned Arrow IPC files (`<path>.indptr.arrow`,
    /// `<path>.edges.arrow`) without duplicating the base CSR in memory.
    pub fn compact_to_ipc(&self, path: &Path) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return export_graph_ipc(&snap.csr, path);
                }
                state.delta.compact_to_ipc(&state.base_fragment.csr, path)
            }
            GraphBacking::DiskScanned { catalog } => catalog.export_ipc(path),
        }
    }

    /// Only a mutable resident overlay requires constructing a complete CSR
    /// before a consumer can pin its contents. Disk batches are already sealed.
    pub(crate) fn needs_csr_compaction(&self) -> bool {
        matches!(&self.backing,GraphBacking::InMemory {state} if state.compacted_snapshot.get().is_none() && !state.delta.is_empty())
    }

    /// Number of uncompacted delta upsert and tombstone entries currently buffered.
    pub fn pending_delta_edges(&self) -> usize {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if state.compacted_snapshot.get().is_some() {
                    0
                } else {
                    state.delta.pending_entries()
                }
            }
            GraphBacking::DiskScanned { catalog } => catalog.pending_delta_edges(),
        }
    }

    /// Configure the buffered delta entry threshold triggering automatic background CSR compaction.
    pub fn set_auto_compact_threshold(&mut self, threshold_edges: usize) {
        if let GraphBacking::InMemory { state } = &mut self.backing {
            state.auto_compact_threshold_edges = threshold_edges.max(1);
        }
    }

    /// Attach or replace multi-column Apache Arrow vertex properties (`num_rows == num_nodes`).
    pub fn set_node_properties(&mut self, batch: Option<RecordBatch>) -> Result<()> {
        self.compact()?;
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                let updated = state
                    .base_fragment
                    .csr
                    .as_ref()
                    .clone()
                    .with_node_properties(batch)?;
                state.base_fragment = Fragment::from_single_csr(Arc::new(updated));
                Ok(())
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "set_node_properties requires an InMemory graph".into(),
            )),
        }
    }

    /// Builder-style attachment of multi-column Apache Arrow vertex properties.
    pub fn with_node_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        self.set_node_properties(batch)?;
        Ok(self)
    }

    /// Attach or replace multi-column Apache Arrow edge properties (`num_rows == num_edges`).
    pub fn set_edge_properties(&mut self, batch: Option<RecordBatch>) -> Result<()> {
        self.compact()?;
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                let updated = state
                    .base_fragment
                    .csr
                    .as_ref()
                    .clone()
                    .with_edge_properties(batch)?;
                state.base_fragment = Fragment::from_single_csr(Arc::new(updated));
                Ok(())
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "set_edge_properties requires an InMemory graph".into(),
            )),
        }
    }

    /// Builder-style attachment of multi-column Apache Arrow edge properties.
    pub fn with_edge_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        self.set_edge_properties(batch)?;
        Ok(self)
    }
}

/// Stream a single-pass linear merge of `graph`'s base CSR and pending delta mutations directly into Arrow IPC files.
pub fn compact_to_ipc(graph: &Graph, ipc_path: &Path) -> Result<()> {
    graph.compact_to_ipc(ipc_path)
}
