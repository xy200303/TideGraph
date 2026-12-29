//! Disk catalog metadata parsing, GraphAr/IPC mounting, and CSR row-offset validation.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use super::{CatalogBacking, CatalogMeta, CsrChunk, DiskGraphCatalog};
use crate::error::{Error, Result};
use crate::graphar::properties;
use crate::ipc::IpcGraph;

impl CatalogMeta {
    pub(crate) fn parse_graphar(text: &str) -> Result<Self> {
        let mut meta = HashMap::new();
        for line in text.lines() {
            if let Some((key, value)) = line.split_once(':')
                && meta.insert(key.trim(), value.trim()).is_some()
            {
                return Err(Error::InvalidArgument(format!(
                    "duplicate GraphAr key {key}"
                )));
            }
        }
        let invalid =
            || Error::InvalidArgument("invalid or missing GraphAr expanded-csr-v1 metadata".into());
        if meta.get("tg_layout") != Some(&"expanded-csr-v1") {
            return Err(invalid());
        }
        let number = |name: &str| meta.get(name).and_then(|s| s.parse::<usize>().ok());
        let flag = |name: &str| {
            meta.get(name)
                .and_then(|s| s.parse::<bool>().ok())
                .ok_or_else(invalid)
        };
        let num_nodes = number("vertex_num").ok_or_else(invalid)?;
        let num_edges = number("edge_num").ok_or_else(invalid)?;
        let chunk_nodes = number("chunk_nodes")
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        let num_chunks = number("num_chunks").ok_or_else(invalid)?;
        let max_degree = number("max_degree")
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(invalid)?;
        let directed = flag("directed")?;
        let counts = crate::EdgeCounts::read(
            directed,
            num_edges,
            number("logical_edges"),
            number("self_loops"),
        )?;
        let edge_properties_bytes = number("edge_properties_bytes").ok_or_else(invalid)?;
        if (!directed && edge_properties_bytes != 0)
            || num_nodes > u32::MAX as usize
            || num_chunks != num_nodes.div_ceil(chunk_nodes)
            || max_degree as usize > num_edges
            || num_nodes.saturating_mul(max_degree as usize) < num_edges
        {
            return Err(invalid());
        }
        Ok(Self {
            num_nodes,
            num_edges,
            counts,
            chunk_nodes,
            num_chunks,
            directed,
            max_degree,
            has_timestamps: flag("timestamps_ms")?,
            has_edge_types: flag("edge_types")?,
            has_edge_seq_ids: flag("edge_seq_ids")?,
            has_node_types: flag("node_types")?,
            has_node_names: flag("node_names")?,
            node_properties_bytes: number("node_properties_bytes").ok_or_else(invalid)?,
            edge_properties_bytes,
        })
    }

    pub(crate) fn validate_chunk(&self, chunk: &CsrChunk) -> Result<()> {
        let chunk_idx = chunk.chunk_idx;
        let num_nodes = chunk.num_nodes;
        let (edges, max_degree) = validate_indptr(&chunk.indptr, num_nodes)?;
        if edges > self.num_edges
            || max_degree > self.max_degree
            || edges != chunk.indices.len()
            || edges != chunk.weights.len()
            || chunk.indices.iter().any(|&v| v as usize >= self.num_nodes)
            || chunk.weights.iter().any(|w| !w.is_finite())
            || chunk.edge_types.is_some() != self.has_edge_types
            || chunk.edge_seq_ids.is_some() != self.has_edge_seq_ids
            || chunk.timestamps_ms.is_some() != self.has_timestamps
            || chunk
                .timestamps_ms
                .as_ref()
                .is_some_and(|v| v.len() != edges)
            || chunk.edge_types.as_ref().is_some_and(|v| v.len() != edges)
            || chunk
                .edge_seq_ids
                .as_ref()
                .is_some_and(|v| v.len() != edges)
        {
            return Err(Error::InvalidArgument(format!(
                "inconsistent CSR data in chunk {chunk_idx}"
            )));
        }
        Ok(())
    }
}

impl DiskGraphCatalog {
    /// Mount a TG expanded CSR layout. Missing direction or counts make a
    /// legacy directory ambiguous and must not trigger a hidden full import.
    pub fn scan_graphar(root_dir: &Path) -> Result<Self> {
        let (meta, _) = Self::read_graphar_header(root_dir)?;
        Ok(Self {
            meta,
            mount: None,
            changes: None,
            backing: CatalogBacking::GraphArDir {
                root_dir: root_dir.to_path_buf(),
            },
        })
    }

    pub(super) fn read_graphar_header(root_dir: &Path) -> Result<(CatalogMeta, String)> {
        let text = fs::read_to_string(root_dir.join("tidegraph.graph.yml"))?;
        let meta = CatalogMeta::parse_graphar(&text)?;
        if meta.node_properties_bytes != properties::size(&root_dir.join(properties::NODES))?
            || meta.edge_properties_bytes != properties::size(&root_dir.join(properties::EDGES))?
            || meta.has_node_names != root_dir.join("vertex/node/names.txt").try_exists()?
            || meta.has_node_types != root_dir.join("vertex/node/node_types.bin").try_exists()?
        {
            return Err(Error::InvalidArgument(
                "vertex files disagree with GraphAr header".into(),
            ));
        }
        Ok((meta, text))
    }

    /// Mount 64-byte aligned Arrow IPC graph files lazily for sliding-window out-of-core scanning.
    pub fn scan_ipc(ipc_prefix: &Path, chunk_nodes: usize) -> Result<Self> {
        let c_nodes = chunk_nodes.max(1);
        let graph = Arc::new(IpcGraph::open(ipc_prefix)?);
        let num_nodes = graph.num_nodes();
        let num_edges = graph.counts.entries;
        let max_degree = graph.max_degree;
        let meta = CatalogMeta {
            counts: graph.counts,
            node_properties_bytes: 0,
            edge_properties_bytes: 0,
            directed: graph.directed,
            has_edge_types: ipc_prefix.with_extension("edge_types.arrow").try_exists()?,
            has_edge_seq_ids: ipc_prefix
                .with_extension("edge_seq_ids.arrow")
                .try_exists()?,
            has_node_names: ipc_prefix.with_extension("names.arrow").try_exists()?,
            has_node_types: ipc_prefix.with_extension("node_types.arrow").try_exists()?,
            has_timestamps: ipc_prefix.with_extension("timestamps.arrow").try_exists()?,
            num_nodes,
            num_edges,
            chunk_nodes: c_nodes,
            num_chunks: num_nodes.div_ceil(c_nodes),
            max_degree,
        };
        Ok(Self {
            meta,
            mount: None,
            changes: None,
            backing: CatalogBacking::ArrowIpcPrefix {
                prefix: ipc_prefix.to_path_buf(),
                graph,
            },
        })
    }
}

pub(super) fn validate_indptr(indptr: &[i64], num_nodes: usize) -> Result<(usize, u32)> {
    if num_nodes > u32::MAX as usize
        || num_nodes.checked_add(1) != Some(indptr.len())
        || indptr.first() != Some(&0)
    {
        return Err(Error::InvalidArgument(
            "invalid CSR indptr length or initial value".into(),
        ));
    }
    let mut max_degree = 0;
    for w in indptr.windows(2) {
        let degree = w[1]
            .checked_sub(w[0])
            .and_then(|d| u32::try_from(d).ok())
            .ok_or_else(|| Error::InvalidArgument("invalid CSR row span".into()))?;
        max_degree = max_degree.max(degree);
    }
    let edges = usize::try_from(indptr[num_nodes])
        .map_err(|_| Error::InvalidArgument("edge count overflow".into()))?;
    Ok((edges, max_degree))
}
