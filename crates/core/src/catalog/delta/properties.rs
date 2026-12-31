//! Match the resident snapshot's nullable Arrow take. Topology-only
//! queries never open a property file or construct a global permutation.
use super::{Changes, DiskGraphCatalog, Headroom, Resource, Result, size, too_large};
use crate::{CancellationToken, RecordBatch, catalog::PropertyTable, take_record_batch_rows};

impl DiskGraphCatalog {
    pub fn has_property_tables(&self) -> bool {
        self.node_properties_bytes != 0 || self.edge_properties_bytes != 0
    }

    pub(in crate::catalog) fn remaps(&self, index: usize) -> bool {
        self.changes.as_ref().is_some_and(|d| {
            if index == 0 {
                self.num_nodes != d.base.num_nodes
            } else {
                d.batches.iter().any(|b| !b.segment.touched_out.is_empty())
            }
        })
    }

    pub(in crate::catalog) fn edited_table(
        &self,
        index: usize,
        cancel: &CancellationToken,
    ) -> Result<&RecordBatch> {
        let changes = self.changes.as_ref().ok_or_else(too_large)?;
        let slot = &changes.properties[index];
        if let Some(table) = slot.get() {
            return Ok(&table.batch);
        }
        cancel.check()?;
        changes.verify()?;
        let (batch, rows, window) = if index == 0 {
            (changes.base.node_properties()?, self.num_nodes, 0)
        } else {
            (
                changes.base.edge_properties()?,
                self.num_edges,
                changes.window_bytes(),
            )
        };
        let batch = batch.ok_or_else(too_large)?;
        // The base table stays pinned by the original mount. Release the
        // topology window before Arrow allocates its nullable take indices.
        let ws = self.workspace();
        let mut order = ws.alloc_filled(rows, 0usize)?;
        if index == 0 {
            for (id, pos) in order.iter_mut().enumerate() {
                *pos = id;
            }
        } else {
            let _window = ws.lease_bytes(window)?;
            changes.edge_origins(self, &mut order, cancel)?;
        }
        cancel.check()?;
        let _indices = ws.lease_bytes(size(rows as u128 * 8 + rows.div_ceil(8) as u128)?)?;
        let batch = take_record_batch_rows(batch, &order)?;
        drop((_indices, order));
        changes.verify()?;
        cancel.check()?;
        let bytes = batch.get_array_memory_size();
        let held = self
            .resource_budget()
            .reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)?
            .into_resident(bytes)?;
        let _ = slot.set(PropertyTable {
            batch,
            _quota: held,
        });
        slot.get().map(|t| &t.batch).ok_or_else(too_large)
    }
}

impl Changes {
    fn edge_origins(
        &self,
        catalog: &DiskGraphCatalog,
        order: &mut [usize],
        cancel: &CancellationToken,
    ) -> Result<()> {
        let mut first = 0usize;
        let mut written = 0usize;
        for index in 0..catalog.num_chunks {
            cancel.check()?;
            let start = index * catalog.chunk_nodes;
            let rows = catalog.chunk_nodes.min(catalog.num_nodes - start);
            let mut invalid = false;
            let (_, count) = self.read_origins(catalog, index, start, rows, |pos| {
                if written >= order.len() {
                    invalid = true;
                } else if pos == usize::MAX {
                    order[written] = pos;
                    written += 1;
                } else if let Some(id) = first.checked_add(pos).filter(|&i| i < self.base.num_edges)
                {
                    order[written] = id;
                    written += 1;
                } else {
                    invalid = true;
                }
            })?;
            if invalid {
                return Err(too_large());
            }
            first = first.checked_add(count).ok_or_else(too_large)?;
        }
        if first != self.base.num_edges || written != catalog.num_edges {
            return Err(crate::Error::InvalidArgument(
                "property row count disagrees with delta".into(),
            ));
        }
        Ok(())
    }
}
