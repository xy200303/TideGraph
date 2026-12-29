//! Select one partition installation path per job. Successful installations
//! return a guard to the algorithm driver. Partial installations release here.
mod cleanup;
pub(super) use cleanup::{RemoteJobGuard, controls};

use super::{DistributedClusterPlugin, fanout_items, fanout_peers, next_job_id};
use crate::partitioner::{
    GraphPartitionShard, Partitioner, RangePartitioner, disk, load_partition_shard_from_catalog,
};
use crate::protocol::{OP_MOUNT, PeerConnectionPool, ShardMeta, mount};
use rayon::prelude::*;
use tg_core::Result;
use tg_model::{GraphStorageView, GraphView};

impl DistributedClusterPlugin {
    /// Build `world_size` local partition shards without materializing full `DiskScanned` graphs.
    pub(super) fn build_inproc_shards(
        &self,
        g: &GraphView<'_>,
    ) -> Result<Vec<GraphPartitionShard>> {
        let world_size = self.world_size();
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                RangePartitioner.partition_csr(&frag.csr, world_size)
            }
            GraphStorageView::DiskScanned(cat) => disk::consistent(
                (0..world_size)
                    .into_par_iter()
                    .map(|r| load_partition_shard_from_catalog(cat, r, world_size))
                    .collect::<Result<Vec<_>>>()?,
            ),
        }
    }

    /// One bounded control request and receipt per worker. Direct reads
    /// are verified as a group before the first algorithm command.
    pub(super) fn mount_all(
        &self,
        pool: &PeerConnectionPool,
        job: u64,
        source: mount::Source,
    ) -> Result<Vec<ShardMeta>> {
        let world = pool.len();
        let metas = fanout_peers(world, |rank| {
            let reply = pool.call(
                rank,
                OP_MOUNT,
                job,
                source.encode(job, rank, world)?.into(),
                &self.tx_bytes,
                &self.rx_bytes,
                &self.messages_sent,
            )?;
            ShardMeta::decode(&reply, job, rank, world)
        })?;
        source.verify(&metas)?;
        Ok(metas)
    }

    /// Select a single installation path before any worker receives data.
    pub(super) fn install_tcp_shards<'a>(
        &'a self,
        pool: &'a PeerConnectionPool,
        g: &GraphView<'_>,
    ) -> Result<(u64, RemoteJobGuard<'a>, Vec<ShardMeta>)> {
        let world_size = pool.len();
        let job_id = next_job_id();
        let guard = RemoteJobGuard::new(self, pool, job_id);

        match g.storage {
            GraphStorageView::InMemory(frag) => {
                let shards = RangePartitioner.partition_csr(&frag.csr, world_size)?;
                let metas: Vec<ShardMeta> = shards
                    .iter()
                    .map(|sh| ShardMeta::from_shard(sh, job_id))
                    .collect();
                fanout_items(shards.into_iter().enumerate(), |(rank, shard)| {
                    pool.install_shard(
                        rank,
                        job_id,
                        shard,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )
                })?;
                Ok((job_id, guard, metas))
            }
            GraphStorageView::DiskScanned(cat) => {
                if let Some(root) = &self.shared_root {
                    let metas = self.mount_all(pool, job_id, mount::Source::shared(root, cat)?)?;
                    return Ok((job_id, guard, metas));
                }
                // Without a mount send one owned partition at a time. No
                // controller filename or access credentials cross the wire.
                let mut metas: Vec<ShardMeta> = Vec::with_capacity(world_size);
                for r in 0..world_size {
                    let key = metas.first().and_then(|m| m.snapshot.as_deref());
                    let shard = disk::Input::Disk(cat).build(r, world_size, key)?;
                    let meta = ShardMeta::from_shard(&shard, job_id);
                    pool.install_shard(
                        r,
                        job_id,
                        shard,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    metas.push(meta);
                }
                Ok((job_id, guard, metas))
            }
        }
    }
}
