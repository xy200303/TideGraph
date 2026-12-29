//! In-process workers borrow one immutable source. Rank i owns a consecutive
//! range of source tiles and checks every candidate block for that range.
use super::{BuildOpts, Error, Inputs, Result, TopKHeapWorkspace, TopKPlan, produce};
use crate::DistributedFeatureBuilder;
use std::sync::{Arc, OnceLock};
pub(super) use tg_backend::top_k_range as range;
use tg_backend::{Engine, RegistrySnapshot};
use tg_core::{CancellationToken, StreamingGraphArWriter};

pub(super) struct Team {
    pub builder: Arc<dyn DistributedFeatureBuilder>,
    pub workers: usize,
}

pub(super) enum Route {
    Kernel(Engine, Option<Team>),
    Remote(Arc<dyn DistributedFeatureBuilder>),
}

/// Bind the named cluster once, independently of result residency.
pub(super) fn route(
    snapshot: &RegistrySnapshot,
    engine: Engine,
    nodes: usize,
    opts: &mut BuildOpts,
) -> Result<Route> {
    if let Engine::Named(name) = &engine
        && let Some(builder) = snapshot.distributed_builder(name)?
    {
        let Some((workers, local)) = builder.shared_top_k() else {
            if opts.neighbors != tg_core::NeighborPolicy::Directed {
                return Err(Error::BackendUnsupported {
                    backend: name.to_string(),
                    algorithm: "partitioned_top_k".into(),
                    reason: "remote paired neighbors require a cross-owner merge phase".into(),
                });
            }
            return Ok(Route::Remote(builder));
        };
        if workers == 0 || matches!(local, Engine::Named(_)) {
            return Err(Error::BackendUnsupported {
                backend: name.to_string(),
                algorithm: "partitioned_top_k".into(),
                reason: "expected local CPU/GPU workers".into(),
            });
        }
        // A large default tile size must not route the entire graph to rank 0.
        opts.tile_nodes = opts.tile_nodes.min(nodes.div_ceil(workers).max(1));
        let workers = workers.min(nodes.div_ceil(opts.tile_nodes));
        return Ok(Route::Kernel(local, Some(Team { builder, workers })));
    }
    Ok(Route::Kernel(engine, None))
}

/// Source-owner trace before the optional cross-range merge. The digest
/// covers directed choices for paired output, encoded files otherwise.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TopKPartition {
    pub kernel: String,
    pub rank: usize,
    pub start_node: usize,
    pub num_nodes: usize,
    pub tiles: usize,
    pub edges: usize,
    pub largest_tile_edges: usize,
    pub checkpoint_hits: usize,
    pub digest: [u8; 32],
}

/// Workers produce disjoint source rows concurrently. Only the transfer of
/// a completed tile to the bounded staging buffers takes the shared lock.
/// The final merge starts once every owner has returned its report.
pub(super) fn write_pairs(
    builder: &dyn DistributedFeatureBuilder,
    plan: &TopKPlan,
    writer: &StreamingGraphArWriter,
    inputs: &Inputs,
    opts: &BuildOpts,
    cancel: &CancellationToken,
    fill: impl Fn(usize, &mut TopKHeapWorkspace) -> Result<()> + Sync,
) -> Result<(Vec<TopKPartition>, tg_core::PairBuckets)> {
    let buckets = std::sync::Mutex::new(
        writer
            .pair_buckets(opts.neighbors)?
            .ok_or_else(|| Error::Internal("missing pair buckets".into()))?,
    );
    let poisoned = || Error::Internal("pair bucket writer failed".into());
    let workers = plan.partition_workers;
    let reports: Vec<_> = (0..workers).map(|_| OnceLock::new()).collect();
    builder.dispatch_top_k(workers, &|rank| {
        cancel.check()?;
        let chunks = range(plan.tiles, workers, rank)?;
        let mut largest_tile_edges = 0;
        let mut edges = 0usize;
        let hits = produce(
            chunks.clone(),
            plan.num_nodes,
            inputs,
            opts,
            cancel,
            &fill,
            |index, tile| {
                edges = edges
                    .checked_add(tile.num_edges())
                    .ok_or_else(|| Error::InvalidArgument("worker edge count overflow".into()))?;
                largest_tile_edges = largest_tile_edges.max(tile.num_edges());
                buckets
                    .lock()
                    .map_err(|_| poisoned())?
                    .push(writer, index, &tile, cancel)
            },
        )?;
        let start_node = chunks.start * plan.tile_nodes;
        let end = chunks
            .end
            .saturating_mul(plan.tile_nodes)
            .min(plan.num_nodes);
        let digest = buckets
            .lock()
            .map_err(|_| poisoned())?
            .partition_digest(chunks.clone())?;
        reports[rank]
            .set(TopKPartition {
                kernel: plan.kernel.clone(),
                rank,
                start_node,
                num_nodes: end - start_node,
                tiles: chunks.len(),
                edges,
                largest_tile_edges,
                checkpoint_hits: hits,
                digest,
            })
            .map_err(|_| Error::InvalidArgument("duplicate pair worker".into()))
    })?;
    let reports = reports
        .into_iter()
        .map(|r| {
            r.into_inner()
                .ok_or_else(|| Error::InvalidArgument("missing pair worker".into()))
        })
        .collect::<Result<_>>()?;
    Ok((reports, buckets.into_inner().map_err(|_| poisoned())?))
}

pub(super) fn write(
    builder: &dyn DistributedFeatureBuilder,
    plan: &TopKPlan,
    writer: &mut StreamingGraphArWriter,
    inputs: &Inputs,
    opts: &BuildOpts,
    cancel: &CancellationToken,
    fill: impl Fn(usize, &mut TopKHeapWorkspace) -> Result<()> + Sync,
) -> Result<Vec<TopKPartition>> {
    let workers = plan.partition_workers;
    let receipts: Vec<_> = (0..workers).map(|_| OnceLock::new()).collect();
    builder.dispatch_top_k(workers, &|rank| {
        cancel.check()?;
        let chunks = range(plan.tiles, workers, rank)?;
        let mut output = writer.partition(chunks.clone())?;
        let hits = produce(
            chunks,
            plan.num_nodes,
            inputs,
            opts,
            cancel,
            &fill,
            |index, tile| output.write_tile(index, &tile),
        )?;
        let receipt = output.seal(cancel)?;
        receipts[rank]
            .set(tg_backend::TopKReceipt {
                partition: receipt,
                kernel: plan.kernel.clone(),
                checkpoint_hits: hits,
            })
            .map_err(|_| Error::InvalidArgument("duplicate partition receipt".into()))
    })?;
    let results = receipts
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .ok_or_else(|| Error::InvalidArgument("missing Top-K worker receipt".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    accept(plan, writer, cancel, results)
}

pub(super) fn accept(
    plan: &TopKPlan,
    writer: &mut StreamingGraphArWriter,
    cancel: &CancellationToken,
    receipts: Vec<tg_backend::TopKReceipt>,
) -> Result<Vec<TopKPartition>> {
    let workers = plan.partition_workers;
    if receipts.len() != workers {
        return Err(Error::InvalidArgument(
            "missing Top-K worker receipt".into(),
        ));
    }
    let mut reports = Vec::with_capacity(workers);
    for (rank, result) in receipts.into_iter().enumerate() {
        let tg_backend::TopKReceipt {
            partition: receipt,
            kernel,
            checkpoint_hits: hits,
        } = result;
        if kernel.is_empty() || kernel.len() > 256 || kernel.chars().any(char::is_control) {
            return Err(Error::InvalidArgument("invalid worker kernel name".into()));
        }
        cancel.check()?;
        let chunks = receipt.chunks();
        if chunks != range(plan.tiles, workers, rank)? || hits > chunks.len() {
            return Err(Error::InvalidArgument("Top-K worker range mismatch".into()));
        }
        let start_node = chunks.start * plan.tile_nodes;
        let end = chunks
            .end
            .saturating_mul(plan.tile_nodes)
            .min(plan.num_nodes);
        reports.push(TopKPartition {
            kernel,
            rank,
            start_node,
            num_nodes: end - start_node,
            tiles: chunks.len(),
            edges: receipt.edges(),
            largest_tile_edges: receipt.largest_tile_edges(),
            checkpoint_hits: hits,
            digest: receipt.digest(),
        });
        writer.accept_partition(receipt)?;
    }
    Ok(reports)
}
