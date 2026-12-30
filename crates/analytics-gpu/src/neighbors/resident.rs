//! Immutable topology is scoped to one snapshot and one projection.
//! Iterations never upload another adjacency or borrow another job's scratch.
use super::{Columns, Kind, Topology, kernel::Workspace, memory};
use std::sync::Arc;
use tg_backend::{CommunityResult, lpa, symmetric::column};
use tg_core::{CsrGraph, Result, ResultBuffer};
use tg_kernels_gpu::wgpu::{WgpuSharedContext, shared_wgpu_context};
use tg_model::BackendCache;

pub(super) struct Layout {
    topology: Topology,
    entries: usize,
    degrees: Option<Vec<u32>>,
    _quota: memory::Cached,
}

impl Layout {
    fn upload(ctx: &WgpuSharedContext, g: &CsrGraph, kind: Kind) -> Result<Arc<Self>> {
        let n = g.num_nodes;
        let budget = g.resource_budget();
        let reverse = g.directed.then(|| g.incoming_csc()).transpose()?;
        let cap = g.num_edges().saturating_mul(if g.directed { 2 } else { 1 });
        let max_row = (0..n)
            .map(|i| {
                (g.indptr[i + 1] - g.indptr[i]) as usize
                    + reverse
                        .as_ref()
                        .map_or(0, |r| r.indptr[i + 1] - r.indptr[i])
            })
            .max()
            .unwrap_or_default();
        let weighted = kind == Kind::Labels;
        let host_words = cap
            .saturating_mul(if weighted { 2 } else { 1 })
            .saturating_add(n + 1)
            .saturating_add(max_row.saturating_mul(2));
        let _staging = budget.reserve_output::<u32>(host_words)?;
        let mut columns = Columns::new(kind, n, cap)?;
        let mut row = memory::staging(max_row)?;
        let project = kind.projection(g.directed);
        for (u, p) in g.indptr.windows(2).enumerate() {
            row.clear();
            row.extend((p[0] as usize..p[1] as usize).map(|j| (g.indices[j], g.weights[j])));
            if let Some(r) = &reverse {
                for j in r.indptr[u]..r.indptr[u + 1] {
                    let v = r.srcs[j];
                    if v as usize != u {
                        row.push((v, g.weights[r.edge_ids[j]]));
                    }
                }
            }
            project(u, &mut row);
            if columns.neighbors.len().saturating_add(row.len()) > u32::MAX as usize {
                return Err(kind.unsupported("projected adjacency exceeds u32 index range"));
            }
            columns.append(&row, |id| id);
        }
        drop(reverse);
        let entries = columns.neighbors.len();
        let counts = [n + 1, entries, entries];
        let upload = memory::neighbor_buffers(
            ctx,
            budget,
            kind.op(),
            &counts[..if weighted { 3 } else { 2 }],
            0,
            if weighted { 0 } else { n },
        )?;
        let degrees = if weighted {
            None
        } else {
            let mut values = memory::staging(n)?;
            values.extend(columns.indptr.windows(2).map(|p| p[1] - p[0]));
            Some(values)
        };
        let d = &ctx.device;
        let topology = Topology {
            indptr: crate::upload_topology(d, "row pointers", &columns.indptr),
            neighbors: crate::upload_topology(d, "neighbor slots", &columns.neighbors),
            weights: columns
                .weights
                .as_ref()
                .map(|w| crate::upload_topology(d, "vote weights", w)),
        };
        Ok(Arc::new(Self {
            topology,
            entries,
            degrees,
            _quota: upload.finish()?,
        }))
    }
}

fn run(cache: &BackendCache, g: &CsrGraph, kind: Kind, rounds: u32) -> Result<Vec<u32>> {
    let ctx = shared_wgpu_context()?;
    let n = g.num_nodes;
    if n == 0 {
        return Ok(Default::default());
    }
    let layout = cache.get_or_try_init_scoped(kind.scope(), || Layout::upload(&ctx, g, kind))?;
    let sizes = [n, n, n + 1, 1, 4, layout.entries, layout.entries];
    let _quota = memory::neighbor_buffers(
        &ctx,
        g.resource_budget(),
        kind.op(),
        &sizes[..if kind == Kind::Core { 5 } else { 7 }],
        n + 1,
        0,
    )?;
    let mut values = column(n, 0)?;
    if let Some(initial) = &layout.degrees {
        values.copy_from_slice(initial);
    } else {
        for (i, x) in values.iter_mut().enumerate() {
            *x = i as u32;
        }
    }
    let pipeline = kind.indexed(&ctx.device);
    let ws = Workspace::new(&ctx.device, kind, n, layout.entries);
    let groups = [
        ws.bind(&ctx.device, pipeline, &layout.topology, false)?,
        ws.bind(&ctx.device, pipeline, &layout.topology, true)?,
    ];
    ctx.queue
        .write_buffer(&ws.input, 0, bytemuck::cast_slice(&values));
    let mut slot = 0;
    for iter in 0..rounds.max(1) {
        let changed = ws.dispatch(
            &ctx,
            pipeline,
            &groups[slot],
            [n as u32, 0, iter, 0],
            &mut [],
        )?;
        slot ^= 1;
        if !changed {
            break;
        }
    }
    let result = if slot == 0 { &ws.input } else { &ws.output };
    ws.finish(&ctx, result, &mut values)?;
    Ok(values)
}

pub(crate) fn k_core_gpu_wgpu(cache: &BackendCache, g: &CsrGraph) -> Result<ResultBuffer<u32>> {
    let output = g.resource_budget().reserve_output::<u32>(g.num_nodes)?;
    let values = run(cache, g, Kind::Core, u32::MAX)?;
    output.into_buffer(values)
}

pub(crate) fn lpa_gpu_wgpu(
    cache: &BackendCache,
    g: &CsrGraph,
    rounds: u32,
) -> Result<CommunityResult> {
    let budget = g.resource_budget();
    let output = budget.reserve_output::<u32>(g.num_nodes)?;
    let mut labels = run(cache, g, Kind::Labels, rounds)?;
    let groups = {
        let _map = budget.reserve_output::<u32>(g.num_nodes)?;
        lpa::compact(&mut labels, &mut column(g.num_nodes, 0)?)
    };
    lpa::score_csr(g, output.into_buffer(labels)?, groups)
}
