//! Rechunking without edits preserves CSR order. A delta can change
//! occurrence positions even when the total number of edges is unchanged.
use super::{CatalogBacking, DiskGraphCatalog, Result, Workspace, bytes, invalid};
use crate::{
    CancellationToken, Error,
    artifact::{OutputStage, check_entry},
    graphar::{
        GraphArMetadata, properties,
        snapshot::{GROUP, Rechunk},
        write_label,
    },
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

impl DiskGraphCatalog {
    fn stage_vertices(&self, root: &Path, chunk_nodes: usize, work: &mut Workspace) -> Result<()> {
        let vertex = root.join("vertex/node");
        fs::create_dir_all(&vertex)?;
        if self.has_node_types {
            let mut out = BufWriter::new(File::create_new(vertex.join("node_types.bin"))?);
            self.visit_types(|value| Ok(out.write_all(&value.to_le_bytes())?))?;
            out.flush()?;
        }
        if self.has_node_names {
            let mut out = BufWriter::new(File::create_new(vertex.join("names.txt"))?);
            let (mut row, mut payload) = (0usize, 0usize);
            self.visit_node_names(&mut |name| {
                if row.is_multiple_of(chunk_nodes) {
                    payload = 0;
                }
                payload = payload
                    .checked_add(name.len())
                    .filter(|&v| v <= i32::MAX as usize)
                    .ok_or_else(invalid)?;
                row += 1;
                if row.is_multiple_of(chunk_nodes) || row == self.num_nodes {
                    work.allow(bytes(payload as u128 * 6)?)?;
                }
                write_label(&mut out, name)
            })?;
            out.flush()?;
        }
        Ok(())
    }

    fn transfer_properties(&self, out: &Path, cancel: &CancellationToken) -> Result<()> {
        let CatalogBacking::GraphArDir { root_dir } = &self.backing else {
            return Ok(());
        };
        for (name, size, rows) in [
            (
                properties::NODES,
                self.node_properties_bytes,
                self.num_nodes,
            ),
            (
                properties::EDGES,
                self.edge_properties_bytes,
                self.num_edges,
            ),
        ] {
            let src = root_dir.join(name);
            if properties::size(&src)? != size {
                return Err(invalid());
            }
            if size == 0 {
                continue;
            }
            if name == properties::EDGES && !self.directed {
                return Err(Error::InvalidArgument(
                    "cannot validate mirrored Arrow edge properties".into(),
                ));
            }
            check_entry(&src, false)?;
            let path = out.join(name);
            let index = usize::from(name == properties::EDGES);
            if self.remaps(index) {
                properties::write(&path, Some(self.edited_table(index, cancel)?))?;
                crate::ipc::check_properties(&path, rows)?;
                continue;
            }
            let mut file = File::create_new(&path)?;
            if std::io::copy(&mut File::open(&src)?, &mut file)? != size as u64 {
                return Err(invalid());
            }
            drop(file);
            crate::ipc::check_properties(&path, rows)?;
        }
        Ok(())
    }

    pub fn export_graphar(&self, destination: &Path, chunk_nodes: usize) -> Result<()> {
        self.export_graphar_cancellable(destination, chunk_nodes, &CancellationToken::default())
    }

    pub fn export_graphar_cancellable(
        &self,
        destination: &Path,
        chunk_nodes: usize,
        cancel: &CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        if chunk_nodes == 0 {
            return Err(Error::InvalidArgument(
                "chunk_nodes must be positive".into(),
            ));
        }
        let rows = chunk_nodes.min(self.num_nodes) as u128;
        let entries = self.num_edges as u128;
        let chunks = self.num_nodes.div_ceil(chunk_nodes) as u128;
        let groups = entries.div_ceil(GROUP as u128);
        let mut transformed = 0u128;
        for (index, len) in [self.node_properties_bytes, self.edge_properties_bytes]
            .into_iter()
            .enumerate()
        {
            if len != 0 && self.remaps(index) {
                transformed += self.edited_table(index, cancel)?.get_array_memory_size() as u128;
            }
        }
        let disk = (64 << 10)
            + transformed
            + chunks * (32 << 10)
            + entries * 40
            + self.num_nodes as u128 * 32
            + self.node_properties_bytes as u128
            + self.edge_properties_bytes as u128
            + 3 * self.label_payload_bytes()? as u128;
        let host =
            (8 << 20) + transformed + rows * 64 + entries.min(GROUP as u128) * 96 + groups * 4096;
        let mut work = self.export_workspace(destination, host, disk)?;
        let stage = OutputStage::new(destination)?;
        let dir = stage.path();
        self.stage_vertices(dir, chunk_nodes, &mut work)?;
        self.transfer_properties(dir, cancel)?;
        let mut sink = Rechunk::new(
            dir,
            self.num_nodes,
            chunk_nodes,
            self.has_edge_types,
            self.has_edge_seq_ids,
            self.has_timestamps,
        )?;
        self.export_blocks(dir, &mut work, cancel, |block, _| sink.block(&block))?;
        sink.finish()?;
        GraphArMetadata {
            total_nodes: self.num_nodes,
            counts: self.edge_counts(),
            chunk_nodes,
            directed: self.directed,
            max_degree: self.max_degree,
            temporal: self.has_timestamps,
            edge_types: self.has_edge_types,
            edge_seq_ids: self.has_edge_seq_ids,
        }
        .write(dir, None)?;
        self.verify_base()?;
        stage.publish(cancel)?;
        Ok(())
    }
}
