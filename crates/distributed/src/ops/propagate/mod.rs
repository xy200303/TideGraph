//! A shared-memory job compiles the rules once and borrows a single read
//! vector. A Flight worker owns its input and patches only incoming mirrors.
pub(crate) mod ipc;
mod layout;
#[cfg(test)]
mod tests;
pub(crate) mod transfer;
mod worker;
use super::{GraphPartitionShard, validate_distributed_propagate_spec};
use crate::device::Device;
use layout::Layout;
use rayon::prelude::*;
use std::borrow::Cow;
use tg_backend::PropagationShardView;
use tg_backend::{
    CompiledExpr, EdgeFeatureTable, Engine, EvalContext, PropagateDirection, PropagateReduceOp,
    PropagateResult, PropagateSpec,
};
use tg_core::{Error, Result, ResultBuffer};
pub(crate) use worker::LocalPropagateJob;

#[inline]
fn prop_l1_diff(a: f32, b: f32) -> f64 {
    if a.to_bits() == b.to_bits() {
        return 0.0;
    }
    let d = (a as f64) - (b as f64);
    if d.is_nan() { 0.0 } else { d.abs() }
}

struct Program<'a> {
    spec: Cow<'a, PropagateSpec>,
    active_prog: Option<CompiledExpr>,
    msg_prog: CompiledExpr,
    upd_prog: CompiledExpr,
    global_out_degs: ResultBuffer<u32>,
    global_in_degs: ResultBuffer<u32>,
    global_out_wsums: ResultBuffer<f32>,
}

impl<'a> Program<'a> {
    fn new(
        mut spec: Cow<'a, PropagateSpec>,
        nodes: usize,
        global_out_degs: ResultBuffer<u32>,
        global_in_degs: ResultBuffer<u32>,
        global_out_wsums: ResultBuffer<f32>,
    ) -> Result<Self> {
        validate_distributed_propagate_spec("distributed", &spec)?;
        let needs = spec.inputs(nodes, false)?;
        if global_out_degs.len() != nodes * usize::from(needs.out_degree)
            || global_in_degs.len() != nodes * usize::from(needs.in_degree)
            || global_out_wsums.len() != nodes * usize::from(needs.out_weight_sum)
            || spec
                .node_features
                .as_ref()
                .is_some_and(|t| t.num_nodes != nodes)
        {
            return Err(Error::InvalidArgument(
                "inconsistent propagation input shape".into(),
            ));
        }
        if spec
            .node_features
            .as_ref()
            .is_some_and(|table| table.raw_vectors.is_some() && table.norm_vectors.is_none())
            && let Some(table) = spec.to_mut().node_features.as_mut()
        {
            table.ensure_derived_caches()?;
        }
        let nodes_ref = spec.node_features.as_ref();
        let empty_edges = EdgeFeatureTable::default();
        let active_prog = match &spec.active_expr {
            Some(e) => Some(CompiledExpr::compile(e, nodes_ref, Some(&empty_edges))?),
            None => None,
        };
        let msg_prog = CompiledExpr::compile(&spec.message_expr, nodes_ref, Some(&empty_edges))?;
        let upd_prog = CompiledExpr::compile(&spec.update_expr, nodes_ref, Some(&empty_edges))?;

        Ok(Self {
            spec,
            active_prog,
            msg_prog,
            upd_prog,
            global_out_degs,
            global_in_degs,
            global_out_wsums,
        })
    }
}

struct Step<'a> {
    job: &'a Program<'a>,
    shard: &'a GraphPartitionShard,
    layout: &'a Layout,
    iter: u32,
    cur_states: &'a [f32],
}

fn bind(
    engine: &Engine,
    job: &Program<'_>,
    shard: &GraphPartitionShard,
    layout: &Layout,
) -> Result<Option<Device>> {
    let rows = layout.rows(shard);
    let Some(plugin) = tg_runtime::global_registry().resolve_shard_plugin(
        engine,
        tg_backend::ShardOp::Propagate,
        rows.indices.len(),
    )?
    else {
        return Ok(None);
    };
    if shard.num_local_nodes == 0 {
        return Ok(None);
    }
    let _indices = if rows.incoming_global {
        Some(crate::memory::reserve(size_of_val(rows.indices))?)
    } else {
        None
    };
    let handle = plugin.upload_propagation_shard(&PropagationShardView {
        start_node: layout.start,
        num_local_nodes: shard.num_local_nodes,
        indptr: rows.indptr,
        indices: &rows.gpu_indices(shard)?,
        weights: rows.weights,
        out_degrees: &job.global_out_degs,
        in_degrees: &job.global_in_degs,
        out_weight_sums: &job.global_out_wsums,
        spec: &job.spec,
    })?;
    Ok(Some((plugin, handle)))
}

impl Step<'_> {
    fn run(&self, device: &Option<Device>, output: &mut [f32]) -> Result<f64> {
        if let Some((plugin, handle)) = device {
            let _readback = crate::memory::reserve(size_of_val(output))?;
            let (values, diff) = plugin.propagate_step(handle, self.iter, self.cur_states)?;
            if values.len() != output.len() || diff.is_nan() || diff < 0. {
                return Err(Error::Internal(
                    "invalid propagation result or residual".into(),
                ));
            }
            output.copy_from_slice(&values);
            Ok(diff)
        } else {
            self.cpu(output)
        }
    }

    fn cpu(&self, output: &mut [f32]) -> Result<f64> {
        let rows = self.layout.rows(self.shard);
        let range = |i: usize| rows.indptr[i] as usize..rows.indptr[i + 1] as usize;
        Ok(if rows.incoming_global {
            self.rows_cpu_rayon(output, range, |p| rows.global(self.shard, p))
        } else {
            self.rows_cpu_rayon(output, range, |p| {
                (rows.indices[p] as usize, rows.weights[p])
            })
        })
    }

    fn rows_cpu_rayon(
        &self,
        next_owned: &mut [f32],
        range: impl Fn(usize) -> std::ops::Range<usize> + Sync,
        edge: impl Fn(usize) -> (usize, f32) + Sync,
    ) -> f64 {
        let Self {
            job,
            shard,
            iter,
            cur_states,
            ..
        } = *self;
        let m = shard.num_local_nodes;
        let channels = job.spec.channels.max(1);
        let empty_edges = EdgeFeatureTable::default();
        next_owned
            .par_chunks_mut(channels)
            .enumerate()
            .for_each(|(row, out)| {
                let v = self.layout.start + row;
                let neighbors = range(row);
                for (c, value) in out.iter_mut().enumerate() {
                    let mut ctx = EvalContext {
                        u: v,
                        v,
                        nodes: job.spec.node_features.as_ref(),
                        edges: Some(&empty_edges),
                        edge_idx: 0,
                        edge_weight: 0.,
                        edge_ts_ms: None,
                        states: cur_states,
                        init_states: &job.spec.init_state,
                        channels,
                        cur_channel: c,
                        agg_val: 0.,
                        has_msg: false,
                        out_degrees: &job.global_out_degs,
                        in_degrees: &job.global_in_degs,
                        out_weight_sums: &job.global_out_wsums,
                        iter,
                    };
                    let reduce = job.spec.reduce_op;
                    let mut acc = reduce.identity();
                    let mut count = 0usize;
                    for pos in neighbors.clone() {
                        (ctx.u, ctx.edge_weight) = edge(pos);
                        if job
                            .active_prog
                            .as_ref()
                            .is_some_and(|active| active.eval(&ctx) == 0.)
                        {
                            continue;
                        }
                        acc = reduce.combine(acc, job.msg_prog.eval(&ctx));
                        count += 1;
                    }
                    // Updates belong to the target, independent of the last edge.
                    ctx.u = v;
                    ctx.edge_weight = 0.;
                    ctx.has_msg = count != 0;
                    ctx.agg_val = if count == 0 {
                        0.
                    } else if reduce == PropagateReduceOp::Mean {
                        acc / count as f32
                    } else {
                        acc
                    };
                    *value = job.upd_prog.eval(&ctx);
                }
            });

        let s_off = self.layout.start * channels;
        let prev_owned = &cur_states[s_off..(s_off + m * channels)];
        next_owned
            .iter()
            .zip(prev_owned.iter())
            .map(|(&a, &b)| prop_l1_diff(a, b))
            .sum()
    }
}

/// One write range per owner. No network sends, shadow states or boundary
/// packing. Rayon joins before the swap, including on any worker error.
pub(crate) fn propagate_shared(
    engine: &Engine,
    shards: &[GraphPartitionShard],
    spec: &PropagateSpec,
    (out_degrees, in_degrees, sums): (ResultBuffer<u32>, ResultBuffer<u32>, ResultBuffer<f32>),
    ws: &tg_core::Workspace,
) -> Result<PropagateResult> {
    let nodes = spec.init_state.len() / spec.channels.max(1);
    let channels = spec.channels.max(1);
    let program = Program::new(Cow::Borrowed(spec), nodes, out_degrees, in_degrees, sums)?;
    let mut layouts = ws.with_capacity(shards.len())?;
    // Errors are checked before publishing states. Preserve owner order
    // without allocating an unbounded parallel collector.
    let mut prepared = ws.parallel(shards.par_iter().map(|shard| -> Result<_> {
        let layout = Layout::new(shard, spec.direction, false)?;
        let device = bind(engine, &program, shard, &layout)?;
        Ok((layout, device))
    }))?;
    for pair in prepared.drain() {
        layouts.push(pair?)?;
    }
    drop(prepared);
    let mut partials = ws.alloc_filled(shards.len(), 0f64)?;
    let mut current = ws.copy(&spec.init_state)?;
    let mut next = ws.alloc_filled(current.len(), 0.)?;
    let mut iterations = 0;
    let mut residual_l1 = f32::MAX;
    for iter in 0..spec.max_iters.max(1) {
        let mut ranges = ws.with_capacity(shards.len())?;
        let mut tail = next.as_mut_slice();
        for (shard, (layout, device)) in shards.iter().zip(&layouts) {
            if shard.num_local_nodes == 0 {
                continue;
            }
            let start = current.len() - tail.len();
            if shard.start_node.checked_mul(channels) != Some(start)
                || shard.num_local_nodes > tail.len() / channels
            {
                return Err(Error::Internal(
                    "overlap or gap in propagation ranges".into(),
                ));
            }
            let (output, rest) = tail.split_at_mut(shard.num_local_nodes * channels);
            tail = rest;
            let step = Step {
                job: &program,
                cur_states: &current,
                iter,
                shard,
                layout,
            };
            ranges.push((step, device, output))?;
        }
        if !tail.is_empty() {
            return Err(Error::Internal("incomplete propagation ranges".into()));
        }
        let active = ranges.len();
        ranges
            .par_iter_mut()
            .zip(&mut partials[..active])
            .try_for_each(|((step, device, output), slot)| -> Result<()> {
                *slot = step.run(device, output)?;
                Ok(())
            })?;
        drop(ranges);
        residual_l1 = partials[..active].iter().sum::<f64>() as f32;
        iterations = iter + 1;
        std::mem::swap(&mut current, &mut next);
        if residual_l1 <= spec.tol_l1 {
            break;
        }
    }
    Ok(PropagateResult {
        states: current.into_column(),
        channels,
        iterations,
        residual_l1,
    })
}
