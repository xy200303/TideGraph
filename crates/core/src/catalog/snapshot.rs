//! Bind the column layout and non-adjacency files once per scan.
//! No path or timestamp enters the content identity. The caller hashes
//! the consumed CSR chunks in source order to finish the snapshot.
use super::{CatalogBacking, CatalogMeta, DiskGraphCatalog, properties};
use crate::{
    Error, Result,
    artifact::{Fingerprint, check_entry},
};
use std::path::Path;

fn file(path: &Path, h: &mut Fingerprint) -> Result<usize> {
    check_entry(path, false)?;
    let size = usize::try_from(path.metadata()?.len())
        .map_err(|_| Error::InvalidArgument("graph file too large".into()))?;
    h.file(path)?;
    Ok(size)
}

impl CatalogMeta {
    fn identity(&self, h: &mut Fingerprint) {
        for n in [
            self.num_nodes,
            self.num_edges,
            self.counts.logical,
            self.counts.self_loops,
            self.chunk_nodes,
            self.num_chunks,
            self.max_degree as usize,
            self.node_properties_bytes,
            self.edge_properties_bytes,
        ] {
            h.number(n as u64);
        }
        for flag in [
            self.directed,
            self.has_timestamps,
            self.has_edge_types,
            self.has_edge_seq_ids,
            self.has_node_names,
            self.has_node_types,
        ] {
            h.number(u64::from(flag));
        }
    }

    pub(crate) fn graphar_identity(
        &self,
        h: &mut Fingerprint,
        manifest: &[u8],
        mut add: impl FnMut(&str, &mut Fingerprint) -> Result<usize>,
    ) -> Result<()> {
        h.bytes(b"graphar");
        self.identity(h);
        h.bytes(manifest);
        if self.has_node_names {
            add("vertex/node/names.txt", h)?;
        }
        if self.has_node_types {
            add("vertex/node/node_types.bin", h)?;
        }
        for (name, bytes) in [
            (properties::NODES, self.node_properties_bytes),
            (properties::EDGES, self.edge_properties_bytes),
        ] {
            if bytes != 0 && add(name, h)? != bytes {
                return Err(Error::InvalidArgument(
                    "GraphAr property length changed".into(),
                ));
            }
        }
        Ok(())
    }

    /// Conservative capacity for one decoded Parquet chunk including Vec growth.
    pub fn graphar_window_bytes(&self) -> Result<usize> {
        if self.num_nodes == 0 {
            return Ok(0);
        }
        let rows = self.chunk_nodes.min(self.num_nodes);
        let entries = self
            .num_edges
            .min(rows.saturating_mul(self.max_degree as usize))
            .max(4);
        let width = 8
            + 8 * usize::from(self.has_timestamps)
            + 2 * usize::from(self.has_edge_types)
            + 8 * usize::from(self.has_edge_seq_ids);
        let bytes = (8 * (rows as u128 + 1) + width as u128 * entries as u128) * 2;
        usize::try_from(bytes)
            .map_err(|_| Error::InvalidArgument("chunk byte count overflow".into()))
    }
}

impl DiskGraphCatalog {
    pub fn snapshot_header(&self, h: &mut Fingerprint) -> Result<()> {
        if let Some(changes) = &self.changes {
            changes.verify()?;
            changes.base().snapshot_header(h)?;
            h.bytes(b"tg-local-edits-v1");
            self.identity(h);
            if self.has_node_types {
                self.visit_types(|ty| {
                    h.number(u64::from(ty));
                    Ok(())
                })?;
            }
            return Ok(());
        }
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                check_entry(&root_dir.join("tidegraph.graph.yml"), false)?;
                let (meta, manifest) = Self::read_graphar_header(root_dir)?;
                if meta != self.meta {
                    return Err(Error::InvalidArgument(
                        "GraphAr manifest changed after mount".into(),
                    ));
                }
                self.graphar_identity(h, manifest.as_bytes(), |key, h| {
                    file(&root_dir.join(key), h)
                })
            }
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => {
                h.bytes(b"ipc");
                self.identity(h);
                if self.has_node_names {
                    file(&prefix.with_extension("names.arrow"), h)?;
                }
                if self.has_node_types {
                    file(&prefix.with_extension("node_types.arrow"), h)?;
                }
                Ok(())
            }
        }
    }
}
