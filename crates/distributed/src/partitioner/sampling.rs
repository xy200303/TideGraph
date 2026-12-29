//! Explicit local partitioning for repeated sampling on a static snapshot.
//! No worker connections or transport. Partition storage is shared across pulls.
use super::{GraphPartitionShard, PartitionShardView, RangePartitioner, range};
use std::sync::Arc;
use tg_core::{Error, Result};
use tg_runtime::{Graph, NeighborPartitions, NeighborSampler, SampleOptions};

struct RangeShards(Vec<GraphPartitionShard>);

impl NeighborPartitions for RangeShards {
    fn owner(&self, global_id: u32) -> Result<PartitionShardView<'_>> {
        let rank =
            GraphPartitionShard::owner_of(global_id, self.0[0].global_num_nodes, self.0.len());
        Ok(self.0[rank].as_view())
    }
}

impl RangePartitioner {
    /// Explicitly build resident range shards once, sharing the graph's host
    /// budget. The per-batch cap applies independently to sampling scratch.
    pub fn neighbor_sampler(
        &self,
        graph: &Graph,
        partitions: usize,
        options: SampleOptions,
    ) -> Result<NeighborSampler> {
        if partitions == 0 || partitions > graph.num_nodes() {
            return Err(Error::InvalidArgument(
                "partition count must be between one and the node count".into(),
            ));
        }
        graph.neighbor_sampler(options)?.partition_static(|csr| {
            let shards = range::build(csr, partitions, csr.resource_budget())?;
            Ok(Arc::new(RangeShards(shards)))
        })
    }
}
