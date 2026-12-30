//! Distributed Pull-SpMV centralities (`PageRank`, `PPR`, `Eigenvector`, `Katz`, `HITS`, `DegreeCentrality`)
//! and 2-stage hash-shuffled / direct object-store GraphAr `PageRank`.

use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::{RemoteJobGuard, fanout_peers, next_job_id};
use crate::ops::rank::PullStepMode;
use crate::partitioner::{
    GraphPartitionShard, build_shard_stage1_from_shuffled_edges, disk, finalize_shuffled_shard,
    load_partition_shard_from_uri,
};
use crate::protocol::{
    OP_DEGREE_SHARD, OP_SHUFFLE_FINALIZE, OP_SHUFFLE_STAGE1, PeerConnectionPool, ShardMeta,
    execute_degree_shard, mount,
};
use crate::transport::TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE;
use crate::wire::{
    decode_f32_vec_payload, decode_shuffle_stage1_resp, encode_degree_req,
    encode_f32_slice_payload, encode_shuffle_stage1_req,
};
use bytes::Bytes;
use rayon::prelude::*;
use tg_backend::{HitsResult, PageRankResult};
use tg_core::{Error, Result};
use tg_model::GraphView;

impl DistributedClusterPlugin {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_distributed_pull(
        &self,
        g: &GraphView<'_>,
        mode: PullStepMode,
        seeds: Option<&[u32]>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }

        let teleport = seeds
            .map(|ids| crate::ops::rank::Seeds::new(ids, n))
            .transpose()?;

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = match (self.pull_partitioning, &g.storage) {
                    (
                        crate::PullPartitioning::IncomingWork,
                        tg_model::GraphStorageView::InMemory(frag),
                    ) => crate::partitioner::pull_shards(&frag.csr, self.world_size())?,
                    _ => self.build_inproc_shards(g)?,
                };
                crate::ops::rank::inproc(
                    &self.pull_stats,
                    &shards,
                    local_engine,
                    mode,
                    teleport.as_ref(),
                    alpha,
                    beta_param,
                    max_iters,
                    tol,
                )
            }
            ClusterMode::TcpPeers { pool } => self.run_tcp_pull(
                pool,
                g,
                mode,
                teleport.as_ref(),
                alpha,
                beta_param,
                max_iters,
                tol,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tcp_pull(
        &self,
        pool: &PeerConnectionPool,
        g: &GraphView<'_>,
        mode: PullStepMode,
        teleport: Option<&crate::ops::rank::Seeds>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let n = g.num_nodes();
        let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;
        self.run_tcp_pull_installed(
            pool, job_id, &metas, n, mode, teleport, alpha, beta_param, max_iters, tol,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tcp_pull_installed(
        &self,
        pool: &PeerConnectionPool,
        job_id: u64,
        metas: &[ShardMeta],
        n: usize,
        mode: PullStepMode,
        teleport: Option<&crate::ops::rank::Seeds>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        self.rank_job(pool, job_id, metas, n, max_iters, tol)
            .execute_pull(crate::ops::rank::PullSpec {
                mode,
                teleport,
                alpha,
                beta_param,
                checkpoint_dir: self.checkpoint_dir.as_deref(),
                checkpoint_interval: self.checkpoint_interval,
            })
    }

    fn rank_job<'a>(
        &'a self,
        pool: &'a PeerConnectionPool,
        job_id: u64,
        metas: &'a [ShardMeta],
        n: usize,
        max_iters: u32,
        tol: f32,
    ) -> crate::ops::rank::Job<'a> {
        crate::ops::rank::Job {
            pool,
            job_id,
            metas,
            n,
            max_iters,
            tol,
            tx: &self.tx_bytes,
            rx: &self.rx_bytes,
            messages: &self.messages_sent,
            stats: &self.pull_stats,
        }
    }

    pub(crate) fn pagerank_on_shuffled_edges(
        &self,
        num_nodes: usize,
        edges: &[(u32, u32, f32)],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let _ = TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE;
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        if num_nodes == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let world_size = self.world_size();
        let mut out_buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); world_size];
        let mut in_buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); world_size];
        for &(u, v, w) in edges {
            if (u as usize) >= num_nodes || (v as usize) >= num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "shuffled edge ({}, {}) exceeds num_nodes {}",
                    u, v, num_nodes
                )));
            }
            let src_owner = GraphPartitionShard::owner_of(u, num_nodes, world_size);
            let dst_owner = GraphPartitionShard::owner_of(v, num_nodes, world_size);
            out_buckets[src_owner].push((u, v, w));
            in_buckets[dst_owner].push((u, v, w));
        }

        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let stage1s: Vec<_> = (0..*world_size)
                    .into_par_iter()
                    .map(|r| {
                        build_shard_stage1_from_shuffled_edges(
                            r,
                            *world_size,
                            num_nodes,
                            &out_buckets[r],
                            &in_buckets[r],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut global_out_sums = vec![0.0_f32; num_nodes];
                for st in &stage1s {
                    global_out_sums[st.start_node..(st.start_node + st.num_local_nodes)]
                        .copy_from_slice(&st.local_out_weight_sums);
                }
                let shards: Vec<GraphPartitionShard> = stage1s
                    .into_iter()
                    .map(|st| {
                        let mirror_sums: Vec<f32> = st
                            .mirror_gids
                            .iter()
                            .map(|&gid| global_out_sums[gid as usize])
                            .collect();
                        finalize_shuffled_shard(st, &mirror_sums)
                    })
                    .collect::<Result<Vec<_>>>()?;
                crate::ops::rank::inproc(
                    &self.pull_stats,
                    &shards,
                    local_engine,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = next_job_id();
                let _guard = RemoteJobGuard::new(self, pool, job_id);
                // Stage 1: Route per-owner edge buckets to workers
                let stage1_resps: Vec<(usize, Vec<f32>, Vec<u32>)> =
                    fanout_peers(world_size, |r| {
                        let req = encode_shuffle_stage1_req(
                            num_nodes,
                            r,
                            world_size,
                            &out_buckets[r],
                            &in_buckets[r],
                        );
                        let resp = pool.call(
                            r,
                            OP_SHUFFLE_STAGE1,
                            job_id,
                            Bytes::from(req),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_shuffle_stage1_resp(&resp)
                    })?;

                let mut global_out_sums = vec![0.0_f32; num_nodes];
                let mut mirror_lists: Vec<Vec<u32>> = Vec::with_capacity(world_size);
                for (start_node, sums, mirrors) in stage1_resps {
                    global_out_sums[start_node..(start_node + sums.len())].copy_from_slice(&sums);
                    mirror_lists.push(mirrors);
                }

                // Stage 2: Send sparse boundary `mirror_out_sums` ONLY (`O(|V_boundary|)`)
                let metas: Vec<ShardMeta> = fanout_peers(world_size, |r| {
                    let mirror_sums: Vec<f32> = mirror_lists[r]
                        .iter()
                        .map(|&gid| global_out_sums[gid as usize])
                        .collect();
                    let req = encode_f32_slice_payload(&mirror_sums);
                    let resp = pool.call(
                        r,
                        OP_SHUFFLE_FINALIZE,
                        job_id,
                        Bytes::from(req),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    ShardMeta::decode(&resp, job_id, r, world_size)
                })?;

                self.run_tcp_pull_installed(
                    pool,
                    job_id,
                    &metas,
                    num_nodes,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
        }
    }

    pub(crate) fn pagerank_on_graphar_uri(
        &self,
        uri: &str,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let shards = disk::consistent(
                    (0..*world_size)
                        .into_par_iter()
                        .map(|r| load_partition_shard_from_uri(uri, r, *world_size))
                        .collect::<Result<Vec<_>>>()?,
                )?;
                if shards.is_empty() || shards[0].global_num_nodes == 0 {
                    return Ok(PageRankResult {
                        scores: Default::default(),
                        iterations: 0,
                        residual_l1: 0.0,
                    });
                }
                crate::ops::rank::inproc(
                    &self.pull_stats,
                    &shards,
                    local_engine,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = next_job_id();
                let _guard = RemoteJobGuard::new(self, pool, job_id);
                let metas = self.mount_all(
                    pool,
                    job_id,
                    mount::Source::Object {
                        uri: uri.to_owned(),
                    },
                )?;
                let n = metas.first().map_or(0, |m| m.global_num_nodes);
                if n == 0 {
                    return Ok(PageRankResult {
                        scores: Default::default(),
                        iterations: 0,
                        residual_l1: 0.0,
                    });
                }
                self.run_tcp_pull_installed(
                    pool,
                    job_id,
                    &metas,
                    n,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
        }
    }

    pub(crate) fn run_degree_centrality(
        &self,
        g: &GraphView<'_>,
        weighted: bool,
    ) -> Result<tg_core::ResultBuffer<f32>> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(Default::default());
        }
        let mut out = g.resource_budget().allocate_output::<f32>(n)?;

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                let parts: Vec<(usize, Vec<f32>)> = shards
                    .par_iter()
                    .map(|sh| -> Result<(usize, Vec<f32>)> {
                        Ok((
                            sh.start_node,
                            execute_degree_shard(local_engine, sh, weighted, n)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (start, vec_part) in parts {
                    out[start..(start + vec_part.len())].copy_from_slice(&vec_part);
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;
                let arg_bytes = Bytes::from(encode_degree_req(weighted, n));
                let parts: Vec<(usize, Vec<f32>)> = fanout_peers(pool.len(), |r| {
                    let resp = pool.call(
                        r,
                        OP_DEGREE_SHARD,
                        job_id,
                        arg_bytes.clone(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    Ok((metas[r].start_node, decode_f32_vec_payload(&resp)?))
                })?;
                for (start, vec_part) in parts {
                    out[start..(start + vec_part.len())].copy_from_slice(&vec_part);
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn run_hits(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<HitsResult> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(HitsResult {
                hubs: Default::default(),
                authorities: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let rounds = crate::ops::rank::hits_rounds(max_iters)?;
        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                crate::ops::rank::inproc_hits(&self.pull_stats, &shards, local_engine, rounds, tol)
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, metas) = self.install_tcp_shards(pool, g)?;
                self.rank_job(pool, job_id, &metas, n, rounds, tol)
                    .execute_hits()
            }
        }
    }
}
