//! Immutable changes to a catalog. A fork shares the original files and
//! sealed batches. Reading one block never walks a chain of decoded parents.
use super::{CatalogBacking, CatalogMeta, CatalogSource, CsrChunk, DiskGraphCatalog};
use crate::{
    Error, GraphEdit, Headroom, MicroDeltaSegment, Resident, Resource, Result, SnapshotRowScratch,
    snapshot::rows::RowEdge,
};
use std::sync::Arc;

mod merge;
mod stats;

#[derive(Debug)]
struct Batch {
    segment: MicroDeltaSegment,
    // Sorted by source. Only edited rows have a new degree.
    degrees: Vec<(u32, u32)>,
    _lease: Resident,
}

#[derive(Debug)]
pub(super) struct Changes {
    base: Arc<DiskGraphCatalog>,
    version: String,
    batches: Vec<Arc<Batch>>,
    pending: usize,
    window_bytes: usize,
    base_window_bytes: usize,
    scratch_bytes: usize,
    max_block_entries: usize,
    _index: Resident,
}

fn too_large() -> Error {
    Error::InvalidArgument("catalog delta exceeds address space".into())
}

fn size(n: u128) -> Result<usize> {
    usize::try_from(n).map_err(|_| too_large())
}

impl Changes {
    pub(super) fn degree(&self, node: usize) -> Option<u32> {
        let id = node as u32;
        self.batches
            .iter()
            .rev()
            .find_map(|b| {
                b.degrees
                    .binary_search_by_key(&id, |&(u, _)| u)
                    .ok()
                    .map(|i| b.degrees[i].1)
            })
            .or_else(|| (node >= self.base.num_nodes).then_some(0))
    }

    pub(super) fn node_type(&self, node: usize, original: u16) -> u16 {
        self.type_override(node).unwrap_or(original)
    }

    pub(super) fn type_override(&self, node: usize) -> Option<u16> {
        self.batches
            .iter()
            .rev()
            .find_map(|b| b.segment.lookup_node_type(node as u32))
    }

    pub(super) fn window_bytes(&self) -> usize {
        self.window_bytes
    }

    pub(super) fn base(&self) -> &DiskGraphCatalog {
        &self.base
    }

    pub(super) fn verify(&self) -> Result<()> {
        self.base.source().verify(&self.version)
    }
}

impl DiskGraphCatalog {
    fn source(&self) -> CatalogSource<'_> {
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => CatalogSource::GraphAr { root_dir },
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => CatalogSource::Ipc {
                prefix,
                chunk_nodes: self.chunk_nodes,
            },
        }
    }

    /// Recheck the underlying files before installing a prepared generation.
    pub fn verify_files(&self, version: &str) -> Result<()> {
        self.source().verify(version)
    }

    /// A path-only consumer cannot observe these changes until an export.
    pub fn has_pending_changes(&self) -> bool {
        self.changes.is_some()
    }

    /// Physical edit records since the last persisted catalog, including mirrors.
    pub fn pending_delta_edges(&self) -> usize {
        self.changes.as_ref().map_or(0, |d| d.pending)
    }

    /// Verify immutable source files backing pending edits.
    pub fn verify_base(&self) -> Result<()> {
        if let Some(changes) = &self.changes {
            changes.verify()?;
        }
        Ok(())
    }

    /// Freeze an entire batch or leave the parent untouched. Only the newest
    /// batch's affected blocks are decoded to compute the new metadata.
    pub fn edited(self: &Arc<Self>, edit: GraphEdit<'_>) -> Result<Arc<Self>> {
        if edit.entries() == 0 {
            return Ok(Arc::clone(self));
        }
        let topology = !matches!(edit, GraphEdit::NodeTypes(_));
        if topology && self.edge_properties_bytes != 0 {
            return Err(Error::InvalidArgument(
                "edge edits require a property-aware writer for this GraphAr catalog".into(),
            ));
        }
        let previous = self.changes.as_deref();
        let base = Arc::clone(previous.map_or(self, |d| &d.base));
        let version = match previous {
            Some(d) => {
                d.verify()?;
                d.version.clone()
            }
            None => self.source().version()?,
        };
        let layers = previous
            .map_or(0, |d| d.batches.len())
            .checked_add(1)
            .ok_or_else(too_large)?;
        let index_bytes = size(
            size_of::<Changes>() as u128
                + version.len() as u128
                + layers as u128 * size_of::<Arc<Batch>>() as u128,
        )?;
        // Sealing retains sorted scalar columns, both orientations and touched
        // bitmaps. Include the temporary endpoint maps and sort permutation.
        let records = edit.entries() as u128 * if self.directed { 1 } else { 2 };
        let seal_bytes = size(4096 + records * 512 + index_bytes as u128)?;
        let budget = self.resource_budget();
        let mut quota =
            budget.reserve_measured(&[(Resource::Host, seal_bytes)], Headroom::measure_host)?;
        let segment = edit.seal(
            i64::try_from(layers).map_err(|_| too_large())?,
            self.directed,
        )?;
        let mut meta = self.meta.clone();
        if !matches!(edit, GraphEdit::Remove(_) | GraphEdit::RemoveById(_)) {
            meta.num_nodes = meta.num_nodes.max(segment.min_num_nodes);
        }
        if meta.num_nodes > self.num_nodes
            && (self.has_node_names || self.node_properties_bytes != 0)
        {
            return Err(Error::InvalidArgument(
                "new nodes would leave the external ID or property table incomplete".into(),
            ));
        }
        meta.num_chunks = meta.num_nodes.div_ceil(meta.chunk_nodes);
        meta.has_timestamps |= segment.timestamps_ms.is_some();
        meta.has_edge_types |= segment.edge_types.iter().any(|&v| v != 0);
        meta.has_edge_seq_ids |= segment.edge_seq_ids.iter().any(|&v| v != 0);
        meta.has_node_types |= !segment.node_types.is_empty();
        let additions = segment
            .sources
            .chunk_by(|a, b| *a as usize / meta.chunk_nodes == *b as usize / meta.chunk_nodes)
            .map(<[_]>::len)
            .max()
            .unwrap_or(0);
        let max_upserts = segment
            .out_indptr
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        let max_deleted = segment
            .tombstones
            .chunk_by(|a, b| a.0 == b.0)
            .map(<[_]>::len)
            .max()
            .unwrap_or(0);
        let row_edits = max_upserts + max_deleted + segment.max_removed_in_row();
        let scratch_bytes = size(
            previous.map_or(0, |d| d.scratch_bytes) as u128
                + row_edits as u128 * (2 * size_of::<RowEdge>() + 64) as u128,
        )?;
        let base_window = match previous {
            Some(d) => d.base_window_bytes,
            None => base.single_window_bytes()?,
        };
        let width = |m: &CatalogMeta| {
            8 + usize::from(m.has_timestamps) * 8
                + usize::from(m.has_edge_seq_ids) * 8
                + usize::from(m.has_edge_types) * 2
        };
        let prior_max = previous.map_or(base_window / width(&base), |d| d.max_block_entries);
        // One source block plus row scratch. A dirty unsorted row may need
        // one permutation of all its entries. No work buffers span the graph.
        let merge_scratch = size(
            scratch_bytes as u128
                + 2 * base.max_degree.max(self.max_degree) as u128 * size_of::<RowEdge>() as u128,
        )?;
        if !segment.touched_out.is_empty() {
            let workspace = size(
                previous.map_or(base_window, |d| d.window_bytes) as u128 + merge_scratch as u128,
            )?;
            quota.grow_measured(&[(Resource::Host, workspace)], Headroom::measure_host)?;
        }
        let degrees = self.edited_stats(&segment, &mut meta)?;
        let max_block_entries = prior_max.saturating_add(additions).min(meta.num_edges);
        let output = (meta.chunk_nodes.min(meta.num_nodes) as u128 + 1) * 8
            + width(&meta) as u128 * max_block_entries as u128;
        let window_bytes = size(base_window as u128 + output + merge_scratch as u128)?;
        let retained = size(
            size_of::<Batch>() as u128
                + segment.estimated_heap_bytes() as u128
                + degrees.capacity() as u128 * size_of::<(u32, u32)>() as u128,
        )?;
        let pending = self
            .pending_delta_edges()
            .checked_add(segment.entry_count())
            .ok_or_else(too_large)?;
        let mut batches = Vec::with_capacity(layers);
        if let Some(d) = previous {
            batches.extend_from_slice(&d.batches);
        }
        let index = quota
            .split(Resource::Host, index_bytes)?
            .into_resident(index_bytes)?;
        batches.push(Arc::new(Batch {
            segment,
            degrees,
            _lease: quota.into_resident(retained)?,
        }));
        let changes = Changes {
            base,
            version,
            batches,
            pending,
            window_bytes,
            base_window_bytes: base_window,
            scratch_bytes,
            max_block_entries,
            _index: index,
        };
        changes.verify()?;
        Ok(Arc::new(Self {
            meta,
            backing: self.backing.clone(),
            mount: self.mount.clone(),
            changes: Some(Arc::new(changes)),
        }))
    }
}
