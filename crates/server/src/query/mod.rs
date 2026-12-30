//! Shared query resolution, masked subgraph projection, and operator execution.
#![allow(clippy::result_large_err)]

pub(crate) mod graph;
pub(crate) mod propagate;
pub(crate) mod resolve;
pub(crate) mod statistics;

use crate::context::ServerContext;
use crate::error::tg_err_to_status;
use crate::flight::ticket::QueryTicket;
use arrow_array::RecordBatch;
use tg_runtime::Graph;
use tonic::Status;

pub(crate) fn execute_query_batch(
    ctx: &ServerContext,
    mut ticket: QueryTicket,
) -> std::result::Result<RecordBatch, Status> {
    let stats_req = statistics::Request::take(&mut ticket)?;
    let engine = ctx.resolve_ticket_engine(ticket.engine.as_deref())?;
    let mask_opt = ticket.take_roaring_mask()?;
    ticket.max_iters = ticket.effective_max_iters();

    let (graph, applied_seq) = ctx.query_snapshot(&ticket.graph, ticket.min_required_seq, false)?;
    if let Some(request) = stats_req {
        return request.execute(
            &graph,
            engine,
            mask_opt.as_deref(),
            applied_seq,
            &ticket.graph,
        );
    }
    resolve::resolve(&graph, &mut ticket)?;
    let batch = graph::run_query_on_graph(&graph, &ticket, engine, mask_opt.as_deref())?;
    if ticket.include_external_id {
        return resolve::attach(&graph, batch);
    }
    Ok(batch)
}

pub(crate) fn extract_masked_subgraph(
    g: &Graph,
    mask: &[u8],
) -> std::result::Result<(Vec<u32>, Graph), Status> {
    let bm = tg_core::decode_roaring_bitmap(mask).map_err(tg_err_to_status)?;
    let limit = g.num_nodes().min(u32::MAX as usize) as u32;
    let allowed: Vec<u32> = bm.iter().take_while(|&u| u < limit).collect();
    let sub = g.filter_nodes_roaring(mask).map_err(tg_err_to_status)?;
    Ok((allowed, sub))
}
