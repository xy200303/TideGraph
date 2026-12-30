//! Output staging, tile writing, and atomic GraphAr snapshot publication for streaming Top-K builds.

use std::sync::Arc;

use tg_core::{CancellationToken, StreamingGraphArWriter};

use super::io::write_names;
use super::{
    Admission, BuildOpts, Error, Graph, Inputs, Result, TopKExecution, TopKHeapWorkspace,
    TopKPartition, TopKSource, produce, shared,
};
use crate::DistributedFeatureBuilder;

/// Owns the only output stage and its reservation until commit or rollback.
pub(super) struct OutputJob<'a> {
    pub(super) projection: Option<super::rules::Projection<'a>>,
    pub(super) embeddings: Option<&'a crate::TrainingSnapshot>,
    pub(super) cluster: Option<Arc<dyn DistributedFeatureBuilder>>,
    pub(super) output: StreamingGraphArWriter,
    pub(super) admission: Admission,
    pub(super) opts: &'a BuildOpts,
    pub(super) cancel: &'a CancellationToken,
}

impl OutputJob<'_> {
    pub(super) fn publish(
        mut self,
        partitions: Vec<TopKPartition>,
        pairs: Option<tg_core::PairBuckets>,
    ) -> Result<TopKExecution> {
        let cancel = self.cancel;
        cancel.check()?;
        if let Some(snapshot) = self.embeddings {
            snapshot.verify_embeddings(cancel)?;
        }
        let pair_bucket_peak_entries = pairs
            .as_ref()
            .map_or(0, tg_core::PairBuckets::largest_bucket_entries);
        if let Some(projection) = self.projection {
            projection.write(&self.output, cancel)?;
        }
        let output = if let Some(pairs) = pairs {
            self.admission.admit_pairs(
                pair_bucket_peak_entries,
                pairs.sort_scratch_bytes()?,
                self.opts,
            )?;
            self.output.finish_pairs(pairs, cancel)?
        } else {
            self.output.finish_cancellable(true, cancel)?
        };
        let (catalog, plan) = self.admission.mount(output, self.opts)?;
        Ok(TopKExecution {
            graph: Graph::from_catalog(catalog),
            local_tile_peak_bytes: None,
            local_input_peak_bytes: None,
            local_heap_peak_bytes: None,
            local_kernel_peak_bytes: None,
            rule_pages: None,
            written_tiles: partitions.iter().map(|p| p.tiles).sum(),
            pair_bucket_peak_entries,
            largest_tile_edges: partitions
                .iter()
                .map(|p| p.largest_tile_edges)
                .max()
                .unwrap_or(0),
            checkpoint_hits: partitions.iter().map(|p| p.checkpoint_hits).sum(),
            partitions,
            plan,
        })
    }

    pub(super) fn remote(mut self, source: TopKSource<'_>) -> Result<TopKExecution> {
        let builder = self
            .cluster
            .as_ref()
            .ok_or_else(|| Error::Internal("missing cluster".into()))?;
        let receipts = if matches!(
            source,
            TopKSource::Rule { .. } | TopKSource::RuleBlocks { .. }
        ) {
            super::remote_rules::write(
                source,
                builder.as_ref(),
                self.opts,
                &mut self.output,
                self.cancel,
            )?
        } else {
            let (request, labels) = source.request(builder.name(), self.opts)?;
            write_names(&self.output, labels)?;
            builder.write_top_k(request, &mut self.output, self.cancel)?
        };
        let partitions = shared::accept(
            &self.admission.plan,
            &mut self.output,
            self.cancel,
            receipts,
        )?;
        self.publish(partitions, None)
    }

    pub(super) fn write(
        self,
        inputs: &Inputs,
        mut fill: impl FnMut(usize, &mut TopKHeapWorkspace) -> Result<()>,
    ) -> Result<TopKExecution> {
        let mut job = self;
        let (opts, cancel) = (job.opts, job.cancel);
        let mut pairs = job.output.pair_buckets(opts.neighbors)?;
        let mut written_tiles = 0;
        let mut largest_tile_edges = 0;
        let mut tile_peak_bytes = 0;
        let mut heap_peak_bytes = 0;
        let mut kernel_peak_bytes = None;
        let checkpoint_hits = produce(
            0..job.admission.plan.tiles,
            job.admission.plan.num_nodes,
            inputs,
            opts,
            cancel,
            |index, ws| {
                fill(index, ws)?;
                heap_peak_bytes = heap_peak_bytes.max(ws.capacity_bytes());
                kernel_peak_bytes = kernel_peak_bytes.max(ws.kernel_peak_bytes());
                Ok(())
            },
            |index, tile| {
                if let Some(buckets) = &mut pairs {
                    buckets.push(&job.output, index, &tile, cancel)?;
                } else {
                    job.output.write_tile(index, &tile)?;
                }
                largest_tile_edges = largest_tile_edges.max(tile.num_edges());
                tile_peak_bytes = tile_peak_bytes.max(
                    tile.indptr.capacity() * size_of::<i64>()
                        + tile.indices.capacity() * size_of::<u32>()
                        + tile.weights.capacity() * size_of::<f32>(),
                );
                written_tiles += 1;
                Ok(())
            },
        )?;
        // The scorer owns prepared rules, page buffers and the staging
        // file. Drop them before publication can return quota to other jobs.
        drop(fill);
        let mut result = job.publish(Vec::new(), pairs)?;
        result.local_tile_peak_bytes = Some(tile_peak_bytes);
        result.local_heap_peak_bytes = Some(heap_peak_bytes);
        result.local_kernel_peak_bytes = kernel_peak_bytes;
        result.written_tiles = written_tiles;
        result.checkpoint_hits = checkpoint_hits;
        result.largest_tile_edges = largest_tile_edges;
        Ok(result)
    }
}
