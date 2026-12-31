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
    read_csv_full(path, opts, &stats, crate::process_budget(), None)
}

/// The complete pass supplies the edge count. The dictionary can grow beyond
/// the tracked prefix. Its backing table is gone before CSR assembly starts.
pub fn read_csv_full(
    path: &Path,
    opts: &CsvEdgeOpts,
    stats: &SourceStats,
    budget: &std::sync::Arc<crate::ResourceBudget>,
    limit: Option<usize>,
) -> Result<CsrGraph> {
    use crate::workspace::table::table_bytes;
    let limits = stats.limits()?;
    let mut quota = budget.reserve(&[])?;
    let mut admit = |bytes: usize| {
        if limit.is_some_and(|max| bytes > max) {
            return Err(Error::BudgetExceeded {
                worker: "CSV import".into(),
                resource: crate::Resource::Host,
                requested_bytes: bytes,
                available_bytes: limit,
            });
        }
        quota.resize_host_to(bytes)
    };
    let row_width = if stats.temporal {
        size_of::<(u32, u32, f32, i64)>()
    } else {
        size_of::<(u32, u32, f32)>()
    };
    let row_bytes = stats
        .edge_rows
        .checked_mul(row_width)
        .ok_or_else(|| Error::InvalidArgument("CSV edge array overflow".into()))?;
    admit(row_bytes)?;
    let mut map: AHashMap<Vec<u8>, u32> = AHashMap::new();
    let mut edges = Vec::new();
    let mut temporal = Vec::new();
    if stats.temporal {
        temporal.try_reserve_exact(stats.edge_rows)
    } else {
        edges.try_reserve_exact(stats.edge_rows)
    }
    .map_err(|e| Error::Runtime(format!("cannot reserve edge rows: {e}")))?;
    let rows = (edges.capacity() + temporal.capacity()) * row_width;
    // Match the two geometrically growing record buffers in rows::walk.
    let parser = stats
        .max_record_bytes
        .max(4096)
        .next_power_of_two()
        .saturating_add(
            stats
                .max_fields
                .max(64)
                .next_power_of_two()
                .saturating_mul(size_of::<usize>()),
        );
    let decode = rows.saturating_add(parser);
    let mut labels = stats.label_bytes;
    let mut table = table_bytes::<Vec<u8>, u32>(stats.nodes)?;
    admit(decode.saturating_add(labels).saturating_add(table))?;
    map.try_reserve(stats.nodes)
        .map_err(|e| Error::Runtime(e.to_string()))?;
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
        if name_bytes > labels {
            labels = name_bytes
                .saturating_add(4095)
                .min(stats.upper_label_bytes());
            let fixed = decode.saturating_add(table);
            if limit.is_some_and(|cap| fixed.saturating_add(labels) > cap) {
                labels = name_bytes;
            }
            admit(fixed.saturating_add(labels))?;
        }
        if map.len() == map.capacity() {
            let next = table_bytes::<Vec<u8>, u32>(map.len() + 1)?;
            let fixed = decode.saturating_add(labels);
            admit(fixed.saturating_add(table).saturating_add(next))?;
            map.try_reserve(1)
                .map_err(|e| Error::Runtime(e.to_string()))?;
            table = table_bytes::<Vec<u8>, u32>(map.capacity())?;
            admit(fixed.saturating_add(table))?;
        }
        let id = map.len() as u32;
        map.insert(raw.to_vec(), id);
        Ok(id)
    };
    let progress = rows::walk(path, opts, limits, |event| {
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
    let live = rows
        .saturating_add(name_bytes)
        .saturating_add(map.len().saturating_mul(size_of::<String>()));
    admit(live.saturating_add(table))?;
    let mut names = vec![String::new(); map.len()];
    for (bytes, id) in map {
        names[id as usize] = String::from_utf8(bytes)
            .map_err(|_| Error::InvalidArgument("invalid UTF-8 vertex label".into()))?;
    }
    let assembly = crate::import_costs::edge_assembly_bytes(
        names.len() as u128,
        stats.entries as u128,
        stats.temporal,
    );
    admit(live.saturating_add(usize::try_from(assembly).unwrap_or(usize::MAX)))?;
    let graph = if stats.temporal {
        CsrGraph::from_temporal_edges(Some(names.len()), &temporal, opts.directed)?
    } else {
        CsrGraph::from_edges(Some(names.len()), &edges, opts.directed)?
    };
    opts.cancellation.check()?;
    graph
        .with_node_names(Some(names))?
        .retain_import_quota(quota)
}
