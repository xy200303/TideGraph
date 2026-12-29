//! Eager in-memory named-column CSV graph loaders (`import_graph_csv_with`, `read_csv_full`).

use std::path::Path;

use ahash::AHashMap;

use super::rows::{self, Row};
use super::{CsvEdgeOpts, ProbeLimits, SourceStats, probe_csv};
use crate::error::{Error, Result};
use crate::graph::CsrGraph;

/// Import an existing graph into memory from a CSV/TSV edge list with [`CsvEdgeOpts`]
/// (supporting explicit `src_col`, `dst_col`, `weight_col`, and optional companion `nodes_path` + `node_col`).
pub fn import_graph_csv_with(path: &Path, opts: &CsvEdgeOpts) -> Result<CsrGraph> {
    let stats = probe_csv(path, opts, ProbeLimits::complete(16 << 20))?;
    read_csv_full(path, opts, &stats)
}

/// The planner admits both the edge vectors and final CSR before this call.
pub fn read_csv_full(path: &Path, opts: &CsvEdgeOpts, stats: &SourceStats) -> Result<CsrGraph> {
    let mut map: AHashMap<Vec<u8>, u32> = AHashMap::new();
    let mut edges = Vec::new();
    let mut temporal = Vec::new();
    if stats.temporal {
        temporal.try_reserve_exact(stats.edge_rows)
    } else {
        edges.try_reserve_exact(stats.edge_rows)
    }
    .map_err(|e| Error::Runtime(format!("cannot reserve edge rows: {e}")))?;
    let mut name_bytes = 0usize;
    let mut intern = |raw: &[u8]| -> Result<u32> {
        if let Some(&id) = map.get(raw) {
            return Ok(id);
        }
        name_bytes = name_bytes.saturating_add(raw.len());
        if map.len() >= stats.upper_nodes() || name_bytes > stats.upper_label_bytes() {
            return Err(Error::InvalidArgument(
                "CSV labels changed during import".into(),
            ));
        }
        let id = map.len() as u32;
        map.insert(raw.to_vec(), id);
        Ok(id)
    };
    let progress = rows::walk(path, opts, stats.limits()?, |event| {
        match event {
            Row::Node(label) => {
                intern(label)?;
            }
            Row::Edge {
                src,
                dst,
                weight,
                timestamp,
            } => {
                if edges.len() + temporal.len() >= stats.edge_rows
                    || timestamp.is_some() != stats.temporal
                {
                    return Err(Error::InvalidArgument(
                        "CSV edges changed during import".into(),
                    ));
                }
                let (u, v) = (intern(src)?, intern(dst)?);
                if let Some(ts) = timestamp {
                    temporal.push((u, v, weight, ts));
                } else {
                    edges.push((u, v, weight));
                }
            }
        }
        Ok(())
    })?;
    stats.verify(progress)?;
    // Move the interned bytes to their final IDs, then free the map before assembly.
    let mut names = vec![String::new(); map.len()];
    for (bytes, id) in map {
        names[id as usize] = String::from_utf8(bytes)
            .map_err(|_| Error::InvalidArgument("invalid UTF-8 vertex label".into()))?;
    }
    let graph = if stats.temporal {
        CsrGraph::from_temporal_edges(Some(names.len()), &temporal, opts.directed)?
    } else {
        CsrGraph::from_edges(Some(names.len()), &edges, opts.directed)?
    };
    opts.cancellation.check()?;
    graph.with_node_names(Some(names))
}
