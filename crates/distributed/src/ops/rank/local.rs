//! In-process owners can borrow the prior generation directly. No socket
//! buffers, subscriptions or blocking barriers on failure. Only the mirror
//! slots required by the local CSC are gathered before scores change.
use rayon::prelude::*;
use tg_backend::{Engine, PageRankResult};
use tg_core::Result;

use super::PullInput;
use super::{BoundPull, PullStepMode, Report, base, coordinator::reduce, invalid, reserve};
use crate::GraphPartitionShard;
use tg_core::workspace::staging;

struct Partition {
    kernel: BoundPull,
    input: PullInput,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inproc(
    stats: &std::sync::Mutex<super::PullStats>,
    shards: &[GraphPartitionShard],
    engine: &Engine,
    mode: PullStepMode,
    teleport: Option<&super::Seeds>,
    alpha: f32,
    beta: f32,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    let n = shards
        .first()
        .ok_or_else(|| invalid("missing shards"))?
        .global_num_nodes;
    let width = n.div_ceil(shards.len()).max(1);
    let uniform = shards
        .iter()
        .enumerate()
        .all(|(i, s)| s.start_node == (i * width).min(n));
    let mut end = 0;
    for (index, s) in shards.iter().enumerate() {
        if s.rank != index
            || s.world_size != shards.len()
            || s.start_node != end
            || s.num_local_nodes > n - end
            || s.global_num_nodes != n
            || s.mirror_gids.iter().any(|&id| id as usize >= n)
        {
            return Err(invalid("invalid local shard range"));
        }
        end += s.num_local_nodes;
    }
    if end != n {
        return Err(invalid("incomplete owner coverage"));
    }
    let owner_of = |id: usize| {
        if uniform {
            id / width
        } else {
            shards.partition_point(|s| s.start_node <= id) - 1
        }
    };
    let bytes = shards.iter().fold(n.saturating_mul(16), |total, s| {
        total
            .saturating_add(s.mirror_gids.len().saturating_mul(4))
            .saturating_add(1024)
    });
    let mut quota = reserve(bytes)?;
    let mut parts = staging::column(shards.len())?;
    let mut current = staging::column(shards.len())?;
    let mut reports = staging::filled(shards.len(), Report::default())?;
    let initial = match mode {
        PullStepMode::PageRank => 1. / n as f32,
        PullStepMode::Eigenvector => 1. / (n as f32).sqrt(),
        PullStepMode::Katz => 0.,
    };
    let mut groups = 0;
    let mut seen = staging::filled(shards.len(), usize::MAX)?;
    for (index, s) in shards.iter().enumerate() {
        for &id in &s.mirror_gids {
            let mark = &mut seen[owner_of(id as usize)];
            if *mark != index {
                groups += 1;
                *mark = index;
            }
        }
        let tp = teleport
            .map(|v| v.weights(s.start_node, s.num_local_nodes))
            .transpose()?;
        let scores = match &tp {
            Some(v) => staging::copy(v)?,
            None => staging::filled(s.num_local_nodes, initial)?,
        };
        reports[index].dangling = s
            .local_out_weight_sums
            .iter()
            .zip(&scores)
            .filter(|(w, _)| **w <= 0.)
            .map(|(_, x)| f64::from(*x))
            .sum();
        current.push(scores);
        parts.push(Partition {
            kernel: BoundPull::bind(engine, s)?,
            input: PullInput {
                mode,
                alpha,
                beta_base: 0.,
                mirror_values: staging::filled(s.mirror_gids.len(), 0.)?,
                owned_values: Default::default(),
                owned_teleport: tp,
            },
        });
    }
    let mut total = reduce(&reports);
    let mut iterations = 0;
    for step in 1..=max_iters {
        let beta_base = base(mode, alpha, beta, teleport.is_some(), n, total.dangling);
        parts.par_iter_mut().zip(shards).for_each(|(part, s)| {
            for (slot, &id) in part.input.mirror_values.iter_mut().zip(&s.mirror_gids) {
                let owner = owner_of(id as usize);
                *slot = current[owner][id as usize - shards[owner].start_node];
            }
        });
        parts
            .par_iter_mut()
            .zip(current.par_iter_mut())
            .zip(reports.par_iter_mut())
            .zip(shards)
            .try_for_each(|(((part, output), report), s)| -> Result<()> {
                std::mem::swap(&mut part.input.owned_values, output);
                part.input.beta_base = beta_base;
                (report.l1, report.l2_sq, report.dangling) =
                    part.kernel.run(s, &part.input, output)?;
                Ok(())
            })?;
        total = reduce(&reports);
        if mode == PullStepMode::Eigenvector {
            let norm = total.norm()?;
            current
                .par_iter_mut()
                .zip(&parts)
                .zip(reports.par_iter_mut())
                .for_each(|((values, part), report)| {
                    report.l1 = 0.;
                    for (value, old) in values.iter_mut().zip(&part.input.owned_values) {
                        if norm > 0. {
                            *value /= norm;
                        }
                        report.l1 += f64::from((*value - *old).abs());
                    }
                });
            total = reduce(&reports);
        }
        iterations = step;
        if total.l1 as f32 <= tol {
            break;
        }
    }
    let rounds = u64::from(iterations);
    stats
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .merge(super::PullStats {
            rounds,
            nonuniform_jobs: u64::from(!uniform),
            max_shard_in_edges: shards
                .iter()
                .map(|s| s.in_raw_weights.len() as u64)
                .max()
                .unwrap_or_default(),
            boundary_batches: rounds * groups,
            boundary_value_bytes: rounds
                * 4
                * shards
                    .iter()
                    .map(|s| s.mirror_gids.len() as u64)
                    .sum::<u64>(),
            ..super::PullStats::default()
        });
    let mut scores = staging::column(n)?;
    for part in current {
        scores.extend_from_slice(&part);
    }
    Ok(PageRankResult {
        scores: quota.take_buffer(scores)?,
        iterations,
        residual_l1: total.l1 as f32,
    })
}
