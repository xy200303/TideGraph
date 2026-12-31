//! Per-job CPU/GPU binding shared by local and remote partitions.
use super::{PullInput, PullStepMode};
use crate::GraphPartitionShard;
use rayon::prelude::*;
use std::sync::Arc;
use tg_backend::{Engine, ShardPullMode};
use tg_core::{Error, Result};
use tg_runtime::global_registry;

pub(crate) enum BoundPull {
    Cpu,
    Device(
        Arc<dyn tg_backend::ShardComputePlugin>,
        tg_backend::OpaqueDeviceShard,
    ),
}

impl BoundPull {
    pub(crate) fn bind(engine: &Engine, shard: &GraphPartitionShard) -> Result<Self> {
        Ok(
            match shard.bind_device(engine, tg_backend::ShardOp::Pull)? {
                None => Self::Cpu,
                Some((gpu, dev)) => Self::Device(gpu, dev),
            },
        )
    }

    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Cpu => "cpu",
            Self::Device(gpu, _) => gpu.name(),
        }
    }

    pub(crate) fn run(
        &self,
        shard: &GraphPartitionShard,
        req: &PullInput,
        next: &mut tg_core::ResultBuffer<f32>,
    ) -> Result<(f64, f64, f64)> {
        if req.owned_values.len() != shard.num_local_nodes
            || req.mirror_values.len() != shard.mirror_gids.len()
            || req
                .owned_teleport
                .as_ref()
                .is_some_and(|v| v.len() != shard.num_local_nodes)
        {
            return Err(Error::InvalidArgument("pull input size mismatch".into()));
        }
        let Self::Device(gpu, dev) = self else {
            if next.len() != shard.num_local_nodes {
                *next = tg_core::process_budget().allocate_output(shard.num_local_nodes)?;
            }
            return checked_stats(pull_cpu_rayon(shard, req, next));
        };
        let mode = match req.mode {
            PullStepMode::PageRank => ShardPullMode::PageRank,
            PullStepMode::Eigenvector => ShardPullMode::Eigenvector,
            PullStepMode::Katz => ShardPullMode::Katz,
        };
        let out = gpu.pull_step(
            dev,
            mode,
            req.alpha,
            req.beta_base,
            &req.owned_values,
            &req.mirror_values,
            req.owned_teleport.as_deref(),
        )?;
        if out.next_owned.len() != shard.num_local_nodes {
            return Err(Error::Internal(
                "worker GPU returned wrong pull length".into(),
            ));
        }
        *next = tg_core::process_budget().adopt_column(shard.num_local_nodes, out.next_owned)?;
        checked_stats((out.local_l1_diff, out.local_l2_sq, out.local_dangling_sum))
    }
}

// Shard reports cross a JSON boundary remotely. A non-finite value must
// stop both execution paths before the destination becomes readable.
fn checked_stats(stats: (f64, f64, f64)) -> Result<(f64, f64, f64)> {
    let (l1, l2_sq, dangling) = stats;
    if !l1.is_finite() || !l2_sq.is_finite() || !dangling.is_finite() || l2_sq < 0. {
        return Err(super::invalid("non-finite or invalid pull result"));
    }
    Ok(stats)
}

fn pull_cpu_rayon(
    shard: &GraphPartitionShard,
    req: &PullInput,
    next_owned: &mut [f32],
) -> (f64, f64, f64) {
    let m = shard.num_local_nodes;
    // Select weights and the row transform once per shard. The edge loop
    // only loads the source value and accumulates its weighted contribution.
    let beta = f64::from(req.beta_base);
    let alpha = f64::from(req.alpha);
    match (req.mode, req.owned_teleport.as_deref()) {
        (PullStepMode::PageRank, Some(tp)) => accumulate_cpu_rayon(
            &shard.in_indptr,
            &shard.in_local_or_mirror_srcs,
            req,
            &shard.in_norm_weights,
            next_owned,
            |v, acc| beta * f64::from(tp[v]) + alpha * acc,
        ),
        (PullStepMode::PageRank, None) => accumulate_cpu_rayon(
            &shard.in_indptr,
            &shard.in_local_or_mirror_srcs,
            req,
            &shard.in_norm_weights,
            next_owned,
            |_, acc| beta + alpha * acc,
        ),
        (PullStepMode::Eigenvector, _) => accumulate_cpu_rayon(
            &shard.in_indptr,
            &shard.in_local_or_mirror_srcs,
            req,
            &shard.in_raw_weights,
            next_owned,
            |_, acc| acc,
        ),
        (PullStepMode::Katz, _) => accumulate_cpu_rayon(
            &shard.in_indptr,
            &shard.in_local_or_mirror_srcs,
            req,
            &shard.in_raw_weights,
            next_owned,
            |_, acc| beta + alpha * acc,
        ),
    }

    let mut local_l1_diff = 0.0_f64;
    let mut local_l2_sq = 0.0_f64;
    let mut local_dangling_sum = 0.0_f64;
    for i in 0..m {
        local_l1_diff += (next_owned[i] - req.owned_values[i]).abs() as f64;
        local_l2_sq += (next_owned[i] as f64) * (next_owned[i] as f64);
        if shard.local_out_weight_sums[i] <= 0.0 {
            local_dangling_sum += next_owned[i] as f64;
        }
    }

    (local_l1_diff, local_l2_sq, local_dangling_sum)
}

fn accumulate_cpu_rayon(
    indptr: &[i64],
    indices: &[u32],
    req: &PullInput,
    weights: &[f32],
    next_owned: &mut [f32],
    transform: impl Fn(usize, f64) -> f64 + Sync,
) {
    let m = req.owned_values.len();
    next_owned.par_iter_mut().enumerate().for_each(|(v, dst)| {
        let range = indptr[v] as usize..indptr[v + 1] as usize;
        let mut sum = 0.;
        for (&index, &w) in indices[range.clone()].iter().zip(&weights[range]) {
            let i = index as usize;
            let src = if i < m {
                req.owned_values[i]
            } else {
                req.mirror_values[i - m]
            };
            sum += f64::from(src) * f64::from(w);
        }
        *dst = transform(v, sum) as f32;
    });
}

// Compact CSR slots index [owned | destination mirrors]. Keep weights and
// indptr borrowed from the installed CSR, including parallel edges.
pub(super) struct Forward {
    indices: tg_core::ResultBuffer<u32>,
    pub destinations: tg_core::ResultBuffer<u32>,
}

impl Forward {
    pub fn new(shard: &GraphPartitionShard) -> Result<Self> {
        let (indices, destinations) = shard.compact_neighbors(&shard.out_indices)?;
        Ok(Self {
            indices: indices.into_result()?,
            destinations,
        })
    }

    pub fn bind(&self, engine: &Engine, shard: &GraphPartitionShard) -> Result<BoundPull> {
        let Some(gpu) = global_registry().resolve_shard_plugin(
            engine,
            tg_backend::ShardOp::Hits,
            shard.edge_work_estimate(),
        )?
        else {
            return Ok(BoundPull::Cpu);
        };
        // This handle has compact outgoing indices, so must never enter the
        // general global-ID device cache shared by other graph algorithms.
        let dev = gpu.upload_compact_shard(&shard.as_view(), &self.indices, &self.destinations)?;
        Ok(BoundPull::Device(gpu, dev))
    }

    pub fn run(
        &self,
        kernel: &BoundPull,
        shard: &GraphPartitionShard,
        input: &PullInput,
        next: &mut tg_core::ResultBuffer<f32>,
    ) -> Result<f64> {
        let m = shard.num_local_nodes;
        if input.owned_values.len() != m || input.mirror_values.len() != self.destinations.len() {
            return Err(super::invalid("invalid HITS hub input"));
        }
        let l2_sq = match kernel {
            BoundPull::Cpu => {
                if next.len() != m {
                    *next = tg_core::process_budget().allocate_output(m)?;
                }
                self.forward_cpu_rayon(shard, input, next)
            }
            BoundPull::Device(gpu, dev) => {
                let (values, sum) =
                    gpu.forward_spmv_step(dev, &input.owned_values, &input.mirror_values)?;
                if values.len() != m {
                    return Err(super::invalid("invalid HITS hub output"));
                }
                *next = tg_core::process_budget().adopt_column(m, values)?;
                sum
            }
        };
        checked_stats((0., l2_sq, 0.))?;
        Ok(l2_sq)
    }

    fn forward_cpu_rayon(
        &self,
        shard: &GraphPartitionShard,
        input: &PullInput,
        next: &mut [f32],
    ) -> f64 {
        accumulate_cpu_rayon(
            &shard.out_indptr,
            &self.indices,
            input,
            &shard.out_weights,
            next,
            |_, sum| sum,
        );
        next.iter().map(|&v| f64::from(v).powi(2)).sum()
    }
}
