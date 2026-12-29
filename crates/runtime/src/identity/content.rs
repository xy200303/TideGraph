//! Portable across process restarts for one immutable storage layout. Never use
//! a path, a pointer or an admission timestamp as persistent node identity.
use super::{Error, Graph, Result, Snapshot};
use tg_core::{CancellationToken, CatalogSource, DiskGraphCatalog, artifact::Fingerprint};

fn column<T: bytemuck::Pod>(h: &mut Fingerprint, column: Option<&[T]>) {
    h.number(u64::from(column.is_some()));
    if let Some(values) = column {
        h.bytes(bytemuck::cast_slice(values));
    }
}

pub(crate) fn graph_hash(
    graph: &Graph,
    cancel: &CancellationToken,
    domain: &str,
) -> Result<String> {
    cancel.check()?;
    Snapshot::of(graph)?;
    let mut h = Fingerprint::new(domain);
    h.number(u64::from(cfg!(target_endian = "little")));
    h.number(graph.num_nodes() as u64);
    h.number(u64::from(graph.is_directed()));
    if let Some(catalog) = graph.as_disk_catalog_arc() {
        let source = catalog_source(&catalog);
        let version = source.version()?;
        let _window = catalog
            .resource_budget()
            .reserve_output::<u8>(catalog.single_window_bytes()?)?;
        catalog.snapshot_header(&mut h)?;
        let mut rows = 0;
        let mut edges = 0usize;
        for i in 0..catalog.num_chunks {
            cancel.check()?;
            let chunk = catalog.read_chunk(i)?;
            if chunk.start_node != rows || chunk.chunk_idx != i {
                return Err(Error::InvalidArgument(
                    "nonconsecutive graph partition".into(),
                ));
            }
            rows += chunk.num_nodes;
            edges = edges
                .checked_add(chunk.indices.len())
                .ok_or_else(|| Error::InvalidArgument("graph size overflow".into()))?;
            h.bytes(bytemuck::cast_slice(&chunk.indptr));
            h.bytes(bytemuck::cast_slice(&chunk.indices));
            h.bytes(bytemuck::cast_slice(&chunk.weights));
            column(&mut h, chunk.edge_types.as_deref());
            column(&mut h, chunk.edge_seq_ids.as_deref());
            column(&mut h, chunk.timestamps_ms.as_deref());
        }
        if rows != catalog.num_nodes || edges != catalog.num_edges {
            return Err(Error::InvalidArgument("incomplete source graph".into()));
        }
        source.verify(&version)?;
    } else {
        let csr = graph.as_csr()?;
        h.bytes(b"csr");
        h.number(u64::from(csr.node_names.is_some()));
        if let Some(names) = &csr.node_names {
            if names.len() != csr.num_nodes {
                return Err(Error::InvalidArgument("missing global node names".into()));
            }
            for (i, name) in names.iter().enumerate() {
                if i.is_multiple_of(4096) {
                    cancel.check()?;
                }
                h.bytes(name.as_bytes());
            }
        }
        h.bytes(bytemuck::cast_slice(&csr.indptr));
        h.bytes(bytemuck::cast_slice(&csr.indices));
        h.bytes(bytemuck::cast_slice(&csr.weights));
        column(&mut h, csr.node_types.as_deref());
        column(&mut h, csr.edge_types.as_deref());
        column(&mut h, csr.edge_seq_ids.as_deref());
        column(&mut h, csr.timestamps_ms.as_deref());
    }
    cancel.check()?;
    Ok(h.finish())
}

pub(crate) fn catalog_source(catalog: &DiskGraphCatalog) -> CatalogSource<'_> {
    if catalog.is_graphar() {
        CatalogSource::GraphAr {
            root_dir: catalog.backing_path(),
        }
    } else {
        CatalogSource::Ipc {
            prefix: catalog.backing_path(),
            chunk_nodes: catalog.chunk_nodes,
        }
    }
}

impl Graph {
    /// Content and node order for a specific immutable CSR or disk layout.
    /// Reads every edge and at most one disk chunk at a time.
    pub fn snapshot_fingerprint(&self, cancel: &CancellationToken) -> Result<String> {
        graph_hash(self, cancel, "tg/graph-snapshot/v1")
    }
}
