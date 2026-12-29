//! Compact induced CSR assembly over selected context or causal vertices and edges.

use super::memory;
use super::types::{ContextEdge, ContextSubgraphResult};
use crate::ResultBuffer;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use ahash::AHashMap;

pub(super) fn compact_subgraph<'a>(
    budget: &std::sync::Arc<crate::ResourceBudget>,
    nodes: impl ExactSizeIterator<Item = (u32, u16, Option<&'a str>)> + Clone,
    edges: &[ContextEdge],
    id_to_local: &AHashMap<u32, usize>,
    directed: bool,
    temporal: bool,
) -> Result<CsrGraph> {
    let labels = if nodes.clone().any(|(_, _, name)| name.is_some()) {
        Some(nodes.clone().try_fold(0usize, |sum, (_, _, name)| {
            sum.checked_add(name.map_or(10, str::len))
                .ok_or_else(memory::overflow)
        })?)
    } else {
        None
    };
    let bytes = memory::compact_bytes(nodes.len(), labels, edges, directed, temporal)?;
    let quota = memory::reserve(budget, bytes)?;
    let node_types = nodes.clone().map(|(_, kind, _)| kind).collect();
    let names = labels.is_some().then(|| {
        nodes
            .clone()
            .map(|(id, _, name)| name.map_or_else(|| id.to_string(), str::to_owned))
            .collect()
    });
    let mut typed = Vec::with_capacity(edges.len());
    let mut timestamps = temporal.then(|| Vec::with_capacity(edges.len()));
    for e in edges {
        let local = |id| {
            id_to_local
                .get(&id)
                .copied()
                .and_then(|i| u32::try_from(i).ok())
                .ok_or_else(|| Error::Internal("missing subgraph endpoint".into()))
        };
        typed.push((
            local(e.src)?,
            local(e.dst)?,
            e.weight,
            e.edge_type,
            e.edge_seq_id,
        ));
        if let Some(ts) = &mut timestamps {
            ts.push(e.timestamp_ms.ok_or_else(|| {
                Error::InvalidArgument("missing timestamp in temporal subgraph".into())
            })?);
        }
    }
    CsrGraph::from_typed_observations(
        Some(nodes.len()),
        &typed,
        Some(node_types),
        directed,
        timestamps.as_deref(),
    )?
    .with_node_names(names)?
    .retain_import_quota(quota)
}

pub(super) fn build_empty_context_result(
    directed: bool,
    temporal: bool,
) -> Result<ContextSubgraphResult> {
    Ok(ContextSubgraphResult {
        nodes: ResultBuffer::default(),
        edges: ResultBuffer::default(),
        subgraph: CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed)?
            .with_timestamps_ms(temporal.then(Vec::new))?,
    })
}
