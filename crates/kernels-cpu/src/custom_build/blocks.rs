//! A compact source/target pair reuses the scalar VM. Only heap updates
//! and candidate ties use global IDs. The columns stay local to this call.
use super::{eval_pair_directed, index::Lookup, score_rows_cpu_rayon};
use tg_backend::{
    CompiledExpr, EdgeKernelSpec, NodeFeatureTable, RuleBlockEntry, RuleBlockKernel, RuleSpan,
    RuleWork, update_row_topk_heap_inplace,
};
use tg_core::{Error, Result};

pub(crate) const ENTRY: RuleBlockEntry = RuleBlockEntry {
    identity: "rule_blocks_cpu_rayon/v1",
    index: index_cpu_rayon,
    prepare: prepare_cpu_rayon,
};

fn invalid() -> Error {
    Error::InvalidArgument("invalid rule page or local permutation".into())
}

fn index_cpu_rayon(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    order: &mut [u32],
) -> Result<RuleSpan> {
    if nodes.num_nodes != order.len() || order.is_empty() || order.len() > u32::MAX as usize {
        return Err(invalid());
    }
    if matches!(spec.blocking, tg_backend::CandidateBlocking::AllPairs) {
        for (i, id) in order.iter_mut().enumerate() {
            *id = i as u32;
        }
        return Ok(RuleSpan::Integer(0, 0));
    }
    let lookup = Lookup::new(nodes, spec)?;
    lookup.sort(order);
    Ok(lookup.span(order[0] as usize, order[order.len() - 1] as usize))
}

fn prepare_cpu_rayon<'a>(
    schema: &NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
) -> Result<RuleBlockKernel<'a>> {
    let predicate = spec
        .where_expr
        .as_ref()
        .map(|expr| CompiledExpr::compile(expr, Some(schema), None))
        .transpose()?;
    let weight = CompiledExpr::compile(&spec.weight_expr, Some(schema), None)?;
    Ok(Box::new(move |page, workspace, cancel| {
        let rows = workspace.num_anchor_nodes;
        let start = workspace.start_node_id as usize;
        let end = start.checked_add(rows).ok_or_else(invalid)?;
        let count = page.order.len();
        if rows.checked_add(count) != Some(page.columns.num_nodes)
            || page
                .target_start
                .checked_add(count)
                .is_none_or(|n| n > u32::MAX as usize)
            || page.order.iter().any(|&v| v as usize >= count)
        {
            return Err(invalid());
        }
        let lookup = if matches!(spec.blocking, tg_backend::CandidateBlocking::AllPairs) {
            None
        } else {
            Some(Lookup::new(page.columns, spec)?)
        };
        RuleWork::tile();
        score_rows_cpu_rayon(end, spec, workspace, |u, heap, len| {
            cancel.check()?;
            let local_u = u - start;
            let matches = match &lookup {
                Some(lookup) => {
                    lookup.candidates(page.order, local_u, start, page.target_start, rows)
                }
                None => page.order,
            };
            for batch in matches.chunks(4096) {
                cancel.check()?;
                for &id in batch {
                    let v = page.target_start + id as usize;
                    if u == v {
                        continue;
                    }
                    if let Some(score) = eval_pair_directed(
                        local_u,
                        rows + id as usize,
                        spec.direction,
                        page.columns,
                        predicate.as_ref(),
                        &weight,
                    )
                    .filter(|score| score.is_finite() && *score >= spec.threshold_tau)
                    {
                        update_row_topk_heap_inplace(
                            spec.top_k,
                            heap,
                            len,
                            u as u32,
                            v as u32,
                            score,
                            spec.threshold_tau,
                        );
                    }
                }
            }
            Ok(())
        })
    }))
}
