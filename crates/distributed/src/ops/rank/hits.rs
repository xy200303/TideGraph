//! Two generations form one HITS iteration. Odd generations compute
//! authorities from hubs (CSC). Even generations compute hubs from the
//! normalized authorities (CSR). Compare each vector with its own predecessor.
use rayon::prelude::*;
use std::sync::Mutex;
use tg_backend::{Engine, HitsResult};
use tg_core::Result;

use super::{
    BoundPull, PullInput, PullStats, PullStepMode, Report, coordinator::reduce, invalid,
    kernel::Forward, reserve, routes::Routes,
};
use crate::GraphPartitionShard;
use tg_core::workspace::staging;

pub(crate) fn hits_rounds(max_iters: u32) -> Result<u32> {
    let count = max_iters.max(1);
    count
        .checked_mul(2)
        .ok_or_else(|| invalid("HITS exceeds u32 half-step domain"))?;
    Ok(count)
}

// f64 norm accumulation and the zero threshold agree with the CPU HITS kernel.
pub(super) fn inverse(l2_sq: f64) -> Result<f32> {
    if !l2_sq.is_finite() || l2_sq < 0. {
        return Err(invalid("invalid HITS squared norm"));
    }
    Ok(if l2_sq > 1e-24 {
        l2_sq.sqrt().recip() as f32
    } else {
        0.
    })
}

pub(super) fn scale(values: &mut [f32], old: &[f32], inverse: f32) -> Result<f64> {
    let mut l1 = 0.;
    for (x, prior) in values.iter_mut().zip(old) {
        *x *= inverse;
        l1 += f64::from((*x - *prior).abs());
    }
    if !l1.is_finite() {
        return Err(invalid("non-finite HITS residual"));
    }
    Ok(l1)
}

// One progress event means both directions have been normalized. Never
// return half an iteration as a finished result or count a replay twice.
pub(super) fn iterate(
    stats: &Mutex<PullStats>,
    rounds: u32,
    tol: f32,
    mut advance: impl FnMut(u32) -> Result<Report>,
) -> Result<(u32, f32)> {
    let mut residual = f32::MAX;
    for iteration in 1..=rounds {
        let authorities = advance(2 * iteration - 1)?;
        let hubs = advance(2 * iteration)?;
        residual = (authorities.l1 + hubs.l1) as f32;
        let mut traffic = authorities.traffic;
        traffic.merge(hubs.traffic);
        traffic.rounds = 1;
        stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .merge(traffic);
        if residual <= tol {
            return Ok((iteration, residual));
        }
    }
    Ok((rounds, residual))
}

// Compact outgoing indices, mirror IDs, incoming/outgoing routing lists,
// in-flight responses, normalization scratch and optional GPU staging.
pub(super) fn extra_bytes(s: &GraphPartitionShard) -> usize {
    let mirrors = s
        .out_indices
        .len()
        .min(s.global_num_nodes.saturating_sub(s.num_local_nodes));
    let sends = s.in_local_or_mirror_srcs.len().min(
        s.num_local_nodes
            .saturating_mul(s.world_size.saturating_sub(1)),
    );
    s.out_indices
        .len()
        .saturating_mul(4)
        .saturating_add(mirrors.saturating_mul(32))
        .saturating_add(sends.saturating_mul(8))
        .saturating_add(s.num_local_nodes.saturating_mul(4))
}

struct Local {
    kernel: BoundPull,
    forward: Forward,
    input: PullInput,
    next: Vec<f32>,
    groups: [usize; 2],
}

pub(crate) fn inproc_hits(
    stats: &Mutex<PullStats>,
    shards: &[GraphPartitionShard],
    engine: &Engine,
    rounds: u32,
    tol: f32,
) -> Result<HitsResult> {
    let n = shards
        .first()
        .ok_or_else(|| invalid("missing HITS shards"))?
        .global_num_nodes;
    let width = n.div_ceil(shards.len()).max(1);
    let bytes = shards.iter().fold(n.saturating_mul(20), |total, s| {
        total
            .saturating_add(extra_bytes(s))
            .saturating_add(s.mirror_gids.len().saturating_mul(4))
            .saturating_add(1024)
    });
    let mut quota = reserve(bytes)?;
    let init = 1. / (n as f32).sqrt();
    let mut current = staging::column(shards.len())?;
    let mut parts = staging::column(shards.len())?;
    let mut reports = staging::filled(shards.len(), Report::default())?;
    let mut seen = staging::filled(shards.len(), usize::MAX)?;
    for (rank, s) in shards.iter().enumerate() {
        Routes::validate(s)?;
        if s.rank != rank
            || s.world_size != shards.len()
            || s.global_num_nodes != n
            || s.mirror_gids.iter().any(|&id| id as usize >= n)
        {
            return Err(invalid("invalid HITS shard range"));
        }
        let forward = Forward::new(s)?;
        let groups = [
            super::owner_count(&s.mirror_gids, width, &mut seen, rank),
            forward
                .destinations
                .chunk_by(|a, b| *a as usize / width == *b as usize / width)
                .count(),
        ];
        let capacity = s.mirror_gids.len().max(forward.destinations.len());
        current.push(staging::filled(s.num_local_nodes, init)?);
        parts.push(Local {
            kernel: forward.bind(engine, s)?,
            forward,
            input: PullInput {
                mode: PullStepMode::Eigenvector,
                alpha: 1.,
                beta_base: 0.,
                mirror_values: staging::column(capacity)?,
                owned_values: staging::filled(s.num_local_nodes, init)?,
                owned_teleport: None,
            },
            next: staging::filled(s.num_local_nodes, 0.)?,
            groups,
        });
    }
    let (iterations, residual_l1) = iterate(stats, rounds, tol, |generation| {
        let hubs = generation.is_multiple_of(2);
        parts.par_iter_mut().zip(shards).for_each(|(part, s)| {
            let ids = if hubs {
                &part.forward.destinations
            } else {
                &s.mirror_gids
            };
            let mirrors = &mut part.input.mirror_values;
            mirrors.clear();
            mirrors.extend(
                ids.iter()
                    .map(|&id| current[id as usize / width][id as usize % width]),
            );
        });
        parts
            .par_iter_mut()
            .zip(&mut current)
            .zip(shards)
            .zip(&mut reports)
            .try_for_each(|(((part, old), s), report)| -> Result<()> {
                std::mem::swap(&mut part.input.owned_values, old);
                report.l2_sq = if hubs {
                    part.forward
                        .run(&part.kernel, s, &part.input, &mut part.next)?
                } else {
                    part.kernel.run(s, &part.input, &mut part.next)?.1
                };
                report.traffic.boundary_batches = part.groups[usize::from(hubs)] as u64;
                report.traffic.boundary_value_bytes = part.input.mirror_values.len() as u64 * 4;
                Ok(())
            })?;
        let factor = inverse(reduce(&reports).l2_sq)?;
        parts
            .par_iter_mut()
            .zip(&mut current)
            .zip(&mut reports)
            .try_for_each(|((part, old), report)| -> Result<()> {
                report.l1 = scale(&mut part.next, old, factor)?;
                std::mem::swap(&mut part.next, old);
                Ok(())
            })?;
        Ok(reduce(&reports))
    })?;
    let mut hubs = staging::column(n)?;
    let mut authorities = staging::column(n)?;
    for (part, values) in parts.into_iter().zip(current) {
        hubs.extend_from_slice(&values);
        authorities.extend_from_slice(&part.input.owned_values);
    }
    Ok(HitsResult {
        hubs: quota.take_buffer(hubs)?,
        authorities: quota.take_buffer(authorities)?,
        iterations,
        residual_l1,
    })
}
