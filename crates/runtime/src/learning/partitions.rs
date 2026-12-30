//! Local access to immutable range partitions. Resolve the owner once per
//! group of roots. Draws still use the same global IDs and row order.
use super::{Access, NeighborSampler, SampleDirection, SampleOptions, access::Edge};
use std::sync::Arc;
use tg_backend::PartitionShardView;
use tg_core::{CsrGraph, Error, Result};

/// Internal handoff from the partitioner. The view must cover the requested
/// root, preserve source order within each CSC row and remain immutable.
pub trait NeighborPartitions: Send + Sync {
    fn owner(&self, global_id: u32) -> Result<PartitionShardView<'_>>;
}

/// An immutable worker installation. Pages preserve row order and global
/// orientation. Sampling, exclusions and random draws remain in one place.
#[doc(hidden)]
pub trait RemoteNeighborRows: Send + Sync {
    fn visit(
        &self,
        roots: &[u32],
        opts: &SampleOptions,
        emit: &mut dyn FnMut(usize, u32, u32, f32) -> Result<()>,
    ) -> Result<()>;
}

impl NeighborSampler {
    #[doc(hidden)]
    pub fn remote_static(
        mut self,
        install: impl FnOnce() -> Result<Arc<dyn RemoteNeighborRows>>,
    ) -> Result<Self> {
        if self.temporal
            || !matches!(
                self.access,
                Access::In(_) | Access::Out(_) | Access::Disk { .. }
            )
        {
            return Err(Error::BackendUnsupported {
                backend: "flight".into(),
                algorithm: "neighbor_sample".into(),
                reason: "requires an unpartitioned static snapshot without timestamps".into(),
            });
        }
        self.options.cancellation.check()?;
        self.access.verify()?;
        let rows = install()?;
        self.options.cancellation.check()?;
        self.access.verify()?;
        let disk_version = match self.access {
            Access::Disk { version, .. } => Some(version),
            _ => None,
        };
        self.access = Access::Remote {
            source: rows,
            disk_version,
        };
        Ok(self)
    }

    /// Restore a source for a new Flight installation before any network I/O.
    /// Keep exclusions and sampling options pinned. No partial batch is replayed.
    #[doc(hidden)]
    pub fn remote_retry_source(&self, graph: &crate::Graph) -> Result<Self> {
        self.options.cancellation.check()?;
        let Access::Remote { disk_version, .. } = &self.access else {
            return Err(invalid());
        };
        if !self.snapshot.matches(&super::Snapshot::of(graph)?) {
            return Err(Error::InvalidArgument("sampling snapshot changed".into()));
        }
        let access = Access::bind(graph, self.options.direction)?;
        match (&access, disk_version) {
            (Access::Disk { version, .. }, Some(expected)) if version == expected => {}
            (Access::In(_) | Access::Out(_), None) => {}
            _ => return Err(Error::InvalidArgument("sampling source changed".into())),
        }
        let mut next = self.clone();
        next.access = access;
        Ok(next)
    }

    /// Build from this exact snapshot. The partitioner owns the replacement
    /// buffers and their reservations. No caller-supplied partition ID joins.
    #[doc(hidden)]
    pub fn partition_static(
        mut self,
        build: impl FnOnce(&CsrGraph) -> Result<Arc<dyn NeighborPartitions>>,
    ) -> Result<Self> {
        let csr = match &self.access {
            Access::In(csr) | Access::Out(csr) if !self.temporal => csr,
            _ => {
                return Err(Error::BackendUnsupported {
                    algorithm: "neighbor_sample".into(),
                    backend: "inproc_range".into(),
                    reason: "range shards require a resident snapshot without timestamps".into(),
                });
            }
        };
        self.options.cancellation.check()?;
        self.access = Access::Partitions(build(csr)?);
        self.options.cancellation.check()?;
        Ok(self)
    }
}

fn invalid() -> Error {
    Error::InvalidArgument("sample partition does not cover the requested row".into())
}

fn row_range(indptr: &[i64], row: usize) -> Result<std::ops::Range<usize>> {
    let pair = indptr.get(row..=row + 1).ok_or_else(invalid)?;
    Ok(pair[0] as usize..pair[1] as usize)
}

pub(super) fn visit(
    parts: &dyn NeighborPartitions,
    roots: &[u32],
    opts: &SampleOptions,
    emit: &mut impl FnMut(usize, Edge) -> Result<()>,
) -> Result<()> {
    let mut first = 0;
    while first < roots.len() {
        opts.cancellation.check()?;
        let shard = parts.owner(roots[first])?;
        let end_node = shard
            .start_node
            .checked_add(shard.num_local_nodes)
            .ok_or_else(invalid)?;
        if !(shard.start_node..end_node).contains(&(roots[first] as usize))
            || end_node > shard.global_num_nodes
            || shard.global_num_nodes > u32::MAX as usize
        {
            return Err(invalid());
        }
        let count = roots[first..].partition_point(|&root| (root as usize) < end_node);
        for (index, &root) in roots[first..first + count].iter().enumerate() {
            let row = root as usize - shard.start_node;
            match opts.direction {
                SampleDirection::Outgoing => {
                    let range = row_range(shard.out_indptr, row)?;
                    let ids = shard.out_indices.get(range.clone()).ok_or_else(invalid)?;
                    let weights = shard.out_weights.get(range).ok_or_else(invalid)?;
                    for (&dst, &weight) in ids.iter().zip(weights) {
                        emit(
                            first + index,
                            Edge {
                                src: root,
                                dst,
                                weight,
                                time_ms: 0,
                            },
                        )?;
                    }
                }
                SampleDirection::Incoming => {
                    let range = row_range(shard.in_indptr, row)?;
                    let ids = shard
                        .in_local_or_mirror_srcs
                        .get(range.clone())
                        .ok_or_else(invalid)?;
                    let weights = shard.in_raw_weights.get(range).ok_or_else(invalid)?;
                    for (&id, &weight) in ids.iter().zip(weights) {
                        let local = id as usize;
                        let src = if local < shard.num_local_nodes {
                            (shard.start_node + local) as u32
                        } else {
                            *shard
                                .mirror_gids
                                .get(local - shard.num_local_nodes)
                                .ok_or_else(invalid)?
                        };
                        if src as usize >= shard.global_num_nodes {
                            return Err(invalid());
                        }
                        emit(
                            first + index,
                            Edge {
                                src,
                                dst: root,
                                weight,
                                time_ms: 0,
                            },
                        )?;
                    }
                }
            }
        }
        first += count;
    }
    Ok(())
}
