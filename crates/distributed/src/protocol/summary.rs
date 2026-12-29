//! Versioned installation receipt. Worker-local mirror and dangling node
//! IDs stay local. Only distinct source ranks are needed for peer routing.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ShardMeta {
    version: u16,
    pub snapshot: Option<String>,
    job: u64,
    rank: usize,
    world_size: usize,
    pub global_num_nodes: usize,
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub owners: Vec<usize>,
}

pub(super) fn valid_key(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl ShardMeta {
    pub(crate) fn from_shard(sh: &GraphPartitionShard, job: u64) -> Self {
        let width = sh.global_num_nodes.div_ceil(sh.world_size).max(1);
        let mut owners = BTreeSet::new();
        for &gid in &sh.mirror_gids {
            owners.insert(gid as usize / width);
        }
        Self {
            version: 2,
            snapshot: sh.snapshot.clone(),
            job,
            rank: sh.rank,
            world_size: sh.world_size,
            global_num_nodes: sh.global_num_nodes,
            start_node: sh.start_node,
            num_local_nodes: sh.num_local_nodes,
            owners: owners.into_iter().collect(),
        }
    }

    pub(crate) fn decode(bytes: &[u8], job: u64, rank: usize, world: usize) -> Result<Self> {
        if rank >= world || bytes.len() > world.saturating_mul(21).saturating_add(512) {
            return Err(Error::InvalidArgument("invalid receipt envelope".into()));
        }
        let meta: Self = serde_json::from_slice(bytes)?;
        meta.check(job, rank, world, meta.global_num_nodes)?;
        Ok(meta)
    }

    pub(crate) fn check(&self, job: u64, rank: usize, world: usize, n: usize) -> Result<()> {
        if rank >= world
            || self.version != 2
            || self.snapshot.as_ref().is_some_and(|s| !valid_key(s))
            || self.job != job
            || rank != self.rank
            || world != self.world_size
            || n != self.global_num_nodes
            || n > u32::MAX as usize
        {
            return Err(Error::InvalidArgument(
                "partition receipt identity mismatch".into(),
            ));
        }
        let width = n.div_ceil(world).max(1);
        let start = rank.saturating_mul(width).min(n);
        if self.start_node != start
            || self.num_local_nodes != width.min(n - start)
            || !self.owners.windows(2).all(|p| p[0] < p[1])
            || self.owners.iter().any(|&source| {
                source == rank || source >= world || source.saturating_mul(width) >= n
            })
            || (self.num_local_nodes == 0 && !self.owners.is_empty())
        {
            return Err(Error::InvalidArgument(
                "invalid partition receipt routes".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Partitioner, RangePartitioner};
    use tg_core::CsrGraph;

    #[test]
    fn wcc_rejects_retired_global_column_and_requests_after_release() -> Result<()> {
        let worker = WorkerState::new(Engine::Cpu, None);
        let graph = CsrGraph::new(2, vec![0, 1, 1], vec![1], vec![1.])?;
        let shard = RangePartitioner.partition_csr(&graph, 2)?.remove(1);
        worker.install_local_job(13, shard)?;
        let req = crate::ops::wcc::Request::new(13, 1).body()?;
        assert_eq!(
            worker.dispatch_frame(5, 13, bytes::Bytes::new())?.0,
            RESP_ERR_INVALID_ARG
        );
        let (code, page) = worker.dispatch_frame(OP_WCC_FOREST, 13, req.clone())?;
        assert_eq!(code, RESP_OK);
        assert!(!page.is_empty());
        assert_eq!(
            worker
                .dispatch_frame(OP_RELEASE_JOB, 13, bytes::Bytes::new())?
                .0,
            RESP_OK
        );
        assert_ne!(worker.dispatch_frame(OP_WCC_FOREST, 13, req)?.0, RESP_OK);
        Ok(())
    }

    #[test]
    fn releasing_one_path_job_preserves_the_other_source() -> Result<()> {
        use crate::ops::paths::{Action, Algorithm, Report, Request, Spec};
        let worker = WorkerState::new(Engine::Cpu, None);
        let graph = CsrGraph::new(
            8,
            vec![0, 2, 4, 6, 7, 8, 9, 10, 10],
            vec![1, 2, 3, 4, 3, 4, 5, 5, 5, 0],
            vec![1.; 10],
        )?;
        let request = |job, round, action| {
            Request::new(
                &Spec {
                    job,
                    source: if job == 7 { 0 } else { 6 },
                    algorithm: Algorithm::Bfs,
                    snapshot: None,
                    nodes: 8,
                    world: 1,
                },
                0,
                round,
                action,
            )
        };
        let call = |job, req: &Request| -> Result<bytes::Bytes> {
            let (code, data) = worker.dispatch_frame(OP_PATHS, job, req.body()?)?;
            assert_eq!(code, RESP_OK);
            Ok(data)
        };
        for job in [7, 8] {
            worker.install_local_job(job, RangePartitioner.partition_csr(&graph, 1)?.remove(0))?;
            call(job, &request(job, 0, Action::Prepare(Vec::new())))?;
            call(job, &request(job, 1, Action::Produce))?;
        }
        for code in [6, 17, 18] {
            assert_eq!(
                worker.dispatch_frame(code, 8, bytes::Bytes::new())?.0,
                RESP_ERR_INVALID_ARG
            );
        }
        assert_eq!(
            worker
                .dispatch_frame(OP_RELEASE_JOB, 7, bytes::Bytes::new())?
                .0,
            RESP_OK
        );
        assert_ne!(
            worker
                .dispatch_frame(
                    OP_PATHS,
                    7,
                    request(7, 1, Action::Consume(Vec::new())).body()?
                )?
                .0,
            RESP_OK
        );
        assert_eq!(worker.installed_partitions()?, 1);
        for round in 1..=5 {
            if round > 1 {
                call(8, &request(8, round, Action::Produce))?;
            }
            let req = request(8, round, Action::Consume(Vec::new()));
            let report: Report = req.report(call(8, &req)?)?;
            assert_eq!(report.active == 0, round == 5);
        }
        let req = request(8, 5, Action::Export(0));
        let mut hops = [0; 8];
        req.decode(call(8, &req)?, 8)?
            .copy_into(&mut hops, |x| x, 8)?;
        assert_eq!(hops, [1, 2, 2, 3, 3, 4, 0, u32::MAX]);
        worker.dispatch_frame(OP_RELEASE_JOB, 8, bytes::Bytes::new())?;
        assert_eq!(worker.installed_partitions()?, 0);
        Ok(())
    }

    #[test]
    fn retry_keeps_local_partition_and_rejects_changed_weights() -> Result<()> {
        let worker = WorkerState::new(Engine::Cpu, None);
        let part = |weight| -> Result<GraphPartitionShard> {
            let graph = CsrGraph::new(2, vec![0, 1, 1], vec![1], vec![weight])?;
            Ok(RangePartitioner.partition_csr(&graph, 2)?.remove(0))
        };
        let receipt = worker.install_local_job(7, part(0.5)?)?;
        let first = get_shard(&worker, 7)?;
        assert_eq!(worker.install_local_job(7, part(0.5)?)?, receipt);
        assert!(worker.install_local_job(7, part(0.75)?).is_err());
        assert!(Arc::ptr_eq(&first, &get_shard(&worker, 7)?));
        Ok(())
    }

    #[test]
    fn receipt_size_depends_on_owner_count_and_checks_identity() -> Result<()> {
        let graph = CsrGraph::new(6, vec![0, 1, 2, 2, 2, 3, 4], vec![2, 2, 3, 3], vec![1.; 4])?;
        let mut shard = RangePartitioner.partition_csr(&graph, 3)?.remove(1);
        assert_eq!(shard.mirror_gids, [0, 1, 4, 5]);
        let mut meta = ShardMeta::from_shard(&shard, 99);
        let bytes = serde_json::to_vec(&meta)?;
        assert_eq!(ShardMeta::decode(&bytes, 99, 1, 3)?.owners, [0, 2]);
        shard.mirror_gids = vec![1, 5];
        assert_eq!(
            bytes,
            serde_json::to_vec(&ShardMeta::from_shard(&shard, 99))?
        );
        assert!(ShardMeta::decode(&bytes, 98, 1, 3).is_err());
        assert!(ShardMeta::decode(&bytes, 99, 2, 3).is_err());
        assert!(ShardMeta::decode(&bytes, 99, 1, 4).is_err());
        for owners in [vec![1], vec![2, 0], vec![2, 2], vec![3]] {
            meta.owners = owners;
            assert!(ShardMeta::decode(&serde_json::to_vec(&meta)?, 99, 1, 3).is_err());
        }
        Ok(())
    }
}
