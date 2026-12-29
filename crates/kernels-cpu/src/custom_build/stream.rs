//! Directed rule construction. The index lives once per job, outside all
//! source loops. Each partition mutates only the caller's Top-K workspace.
use super::{
    candidates::Rule, index::OrderedIndex, prepare_edge_tile_cpu_rayon, score_rows_cpu_rayon,
};
use tg_backend::{
    CandidateBlocking, EdgeKernelSpec, NodeFeatureTable, RuleInputs, RuleRows, RuleStreamEntry,
    update_row_topk_heap_inplace,
};
use tg_core::{Error, Result};

pub(crate) const ENTRY: RuleStreamEntry = RuleStreamEntry {
    identity: "rule_rows_cpu_rayon/v1",
    workspace_bytes,
    prepare: prepare_rows_cpu_rayon,
};

fn workspace_bytes(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    inputs: &RuleInputs<'_>,
) -> Result<usize> {
    let entries = match spec.blocking {
        CandidateBlocking::AllPairs => 0,
        CandidateBlocking::BucketBy { .. } | CandidateBlocking::WindowBy { .. } => nodes.num_nodes,
        _ => {
            return Err(Error::BackendUnsupported {
                backend: "cpu".into(),
                algorithm: "build_edges_stream".into(),
                reason: "bounded rules require all-pairs, a bucket or a time window".into(),
            });
        }
    };
    entries
        .checked_mul(size_of::<u32>())
        .and_then(|bytes| bytes.checked_add(inputs.vm_program_bytes()))
        .ok_or_else(|| Error::InvalidArgument("rule workspace overflow".into()))
}

fn prepare_rows_cpu_rayon<'a>(
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
) -> Result<RuleRows<'a>> {
    if matches!(spec.blocking, CandidateBlocking::AllPairs) {
        let tile = prepare_edge_tile_cpu_rayon(nodes, spec)?;
        return Ok(Box::new(move |workspace, cancel| {
            spec.fill_edge_block(nodes.num_nodes, tile.as_ref(), workspace, cancel)
        }));
    }
    let index = OrderedIndex::build(nodes, spec)?;
    let rule = Rule::compile(nodes, spec)?;
    Ok(Box::new(move |workspace, cancel| {
        score_rows_cpu_rayon(nodes.num_nodes, spec, workspace, |u, heap, len| {
            cancel.check()?;
            for batch in index.neighbors(u).chunks(4096) {
                cancel.check()?;
                for &dst in batch {
                    if let Some(weight) = rule.score(u, dst) {
                        update_row_topk_heap_inplace(
                            spec.top_k,
                            heap,
                            len,
                            u as u32,
                            dst,
                            weight,
                            spec.threshold_tau,
                        );
                    }
                }
            }
            Ok(())
        })
    }))
}
