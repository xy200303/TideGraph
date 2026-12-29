//! Bounded catalog exports. A writer never owns the complete graph.
//! Each borrowed input block expires before decoding the next one.
use super::{CatalogBacking, CsrChunk, DiskGraphCatalog};
use crate::{Error, Headroom, Reservation, Resource, ResourceBudget, Result};
use std::{path::Path, sync::Arc};

mod csv;
mod graphar;
mod ipc;
mod mirrors;
pub use csv::export_graph_csv;

fn invalid() -> Error {
    Error::InvalidArgument("invalid catalog export size or metadata".into())
}
fn bytes(n: u128) -> Result<usize> {
    usize::try_from(n).map_err(|_| invalid())
}

/// Base capacity for input, writers and validation. Extra capacity is the
/// largest live output block, not the sum of all blocks seen so far.
struct Workspace {
    quota: Reservation,
    extra: usize,
}
impl Workspace {
    fn new(budget: &Arc<ResourceBudget>, path: &Path, host: usize, scratch: usize) -> Result<Self> {
        // Stage and destination are siblings. The destination may be a
        // regular file or a logical IPC prefix, never a scratch directory.
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let quota = budget.reserve_measured(
            &[(Resource::Host, host), (Resource::Scratch(0), scratch)],
            || {
                let now = Headroom::local(Some(parent));
                [
                    (Resource::Host, now.default_host_bytes().unwrap_or(0)),
                    (Resource::Scratch(0), now.scratch_bytes.unwrap_or(0)),
                ]
            },
        )?;
        Ok(Self { quota, extra: 0 })
    }
    fn allow(&mut self, extra: usize) -> Result<()> {
        if extra > self.extra {
            self.quota.grow_measured(
                &[(Resource::Host, extra - self.extra)],
                Headroom::measure_host,
            )?;
            self.extra = extra;
        }
        Ok(())
    }
}

impl DiskGraphCatalog {
    pub(super) fn visit_types(&self, mut visit: impl FnMut(u16) -> Result<()>) -> Result<()> {
        if let Some(changes) = &self.changes {
            let mut row = 0usize;
            if changes.base().has_node_types {
                changes.base().visit_base_types(&mut |v| {
                    visit(changes.node_type(row, v))?;
                    row += 1;
                    Ok(())
                })?;
            }
            for u in row..self.num_nodes {
                visit(changes.node_type(u, 0))?;
            }
            return Ok(());
        }
        self.visit_base_types(&mut visit)
    }

    fn visit_base_types(&self, mut visit: impl FnMut(u16) -> Result<()>) -> Result<()> {
        use std::io::{BufReader, Read};
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let path = root_dir.join("vertex/node/node_types.bin");
                crate::artifact::check_entry(&path, false)?;
                let file = std::fs::File::open(path)?;
                if file.metadata()?.len() != 2 * self.num_nodes as u64 {
                    return Err(invalid());
                }
                let mut reader = BufReader::new(file);
                let mut buf = [0; 2];
                for _ in 0..self.num_nodes {
                    reader.read_exact(&mut buf)?;
                    visit(u16::from_le_bytes(buf))?;
                }
                Ok(())
            }
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => {
                crate::ipc::visit_node_types(prefix, self.num_nodes, visit)
            }
        }
    }

    fn export_workspace(&self, path: &Path, host: u128, scratch: u128) -> Result<Workspace> {
        self.verify_base()?;
        let (mirror_host, mirror_disk) = mirrors::storage(self)?;
        let window = self.single_window_bytes()?;
        Workspace::new(
            self.resource_budget(),
            path,
            bytes(host + window as u128 + mirror_host)?,
            bytes(scratch + mirror_disk)?,
        )
    }

    fn export_blocks(
        &self,
        dir: &Path,
        workspace: &mut Workspace,
        cancel: &crate::CancellationToken,
        mut write: impl FnMut(CsrChunk, &mut Workspace) -> Result<()>,
    ) -> Result<()> {
        let mut mirrors = mirrors::Check::new(self, dir)?;
        let mut entries = 0usize;
        let mut loops = 0usize;
        let mut max_degree = 0;
        for i in 0..self.num_chunks {
            cancel.check()?;
            let chunk = self.read_chunk(i)?;
            entries = entries
                .checked_add(chunk.indices.len())
                .filter(|&v| v <= self.num_edges)
                .ok_or_else(invalid)?;
            for (row, span) in chunk.indptr.windows(2).enumerate() {
                let u = (chunk.start_node + row) as u32;
                max_degree = max_degree.max((span[1] - span[0]) as u32);
                for pos in span[0] as usize..span[1] as usize {
                    if chunk.indices[pos] == u {
                        loops += 1;
                    } else if let Some(m) = &mut mirrors {
                        m.push(&chunk, u, pos)?;
                    }
                }
            }
            write(chunk, workspace)?;
        }
        if max_degree != self.max_degree
            || entries != self.num_edges
            || loops != self.edge_counts().self_loops
        {
            return Err(invalid());
        }
        if let Some(m) = mirrors {
            m.verify(self, workspace, cancel)?;
        }
        self.verify_base()
    }
}
