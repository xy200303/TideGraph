//! Active-owner distributed $k$-hop neighborhood and GraphRAG context subgraph fan-out.

use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::fanout_peers;
use crate::ops::execute_shard_neighbors;
use crate::partitioner::GraphPartitionShard;
use crate::protocol::{OP_SHARD_NEIGHBORS, PeerConnectionPool};
use crate::transport::TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT;
use crate::wire::{
    ShardVertexNeighborhood, decode_shard_neighbors_resp, encode_shard_neighbors_req,
};
use bytes::Bytes;
use rayon::prelude::*;
use std::sync::atomic::Ordering;
use tg_core::{
    ContextSubgraphOpts, ContextSubgraphResult, CsrGraph, Error, Result, context_subgraph_csr,
};
use tg_model::GraphView;

use tg_core::{Workspace, WorkspaceBuffer, workspace::SearchMap};

type OwnerGroups = (
    WorkspaceBuffer<WorkspaceBuffer<u32>>,
    WorkspaceBuffer<usize>,
);
fn group_frontier(
    ws: &Workspace,
    frontier: &[u32],
    n: usize,
    world_size: usize,
) -> Result<OwnerGroups> {
    let mut groups = ws.with_capacity(world_size)?;
    for _ in 0..world_size {
        groups.push(ws.buffer()?)?;
    }
    for &id in frontier {
        groups[GraphPartitionShard::owner_of(id, n, world_size)].push(id)?;
    }
    let active = ws.collect((0..world_size).filter(|&r| !groups[r].is_empty()))?;
    Ok((groups, active))
}

fn local_ids(ws: &Workspace, ids: &[u32]) -> Result<SearchMap<u32, u32>> {
    let mut map = SearchMap::new(ws);
    for (i, &gid) in ids.iter().enumerate() {
        map.insert(gid, i as u32)?;
    }
    Ok(map)
}

impl DistributedClusterPlugin {
    pub(crate) fn distributed_subgraph(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        hops: usize,
    ) -> Result<CsrGraph> {
        let _ = TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT;
        let n = g.num_nodes();
        let ws = Workspace::new(g.resource_budget());
        let directed = g.is_directed();
        if seeds.is_empty() || n == 0 {
            return CsrGraph::new_with_direction(
                0,
                tg_core::workspace::staging::filled(1, 0)?,
                Default::default(),
                Default::default(),
                directed,
            );
        }
        let mut visited_set = ws.set(seeds.len())?;
        let mut frontier = ws.buffer::<u32>()?;
        for &s in seeds {
            if (s as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "subgraph seed {} >= num_nodes {}",
                    s, n
                )));
            }
            if visited_set.mark(s)? {
                frontier.push(s)?;
            }
        }

        let world_size = self.world_size();
        let mut row_cache = SearchMap::new(&ws);

        match &self.mode {
            ClusterMode::InProc { .. } => {
                let shards = self.build_inproc_shards(g)?;
                for round in 0..=hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let (per_worker, active_ranks) = group_frontier(&ws, &frontier, n, world_size)?;
                    self.messages_sent
                        .fetch_add(active_ranks.len() as u64, Ordering::Relaxed);
                    let batches: Vec<Vec<ShardVertexNeighborhood>> = active_ranks
                        .par_iter()
                        .map(|&r| execute_shard_neighbors(&shards[r], false, &per_worker[r]))
                        .collect::<Result<_>>()?;
                    let mut next_frontier = ws.buffer()?;
                    for rows in batches {
                        for row in rows {
                            if round < hops {
                                for &(v, _) in &row.out_edges {
                                    if visited_set.mark(v)? {
                                        next_frontier.push(v)?;
                                    }
                                }
                            }
                            row_cache.insert(row.vid, row.out_edges)?;
                        }
                    }
                    frontier = next_frontier;
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;
                for round in 0..=hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let (per_worker, active_ranks) = group_frontier(&ws, &frontier, n, world_size)?;
                    let batches: Vec<Vec<ShardVertexNeighborhood>> =
                        fanout_peers(active_ranks.len(), |idx| {
                            let r = active_ranks[idx];
                            let req = encode_shard_neighbors_req(false, &per_worker[r]);
                            let resp = pool.call(
                                r,
                                OP_SHARD_NEIGHBORS,
                                job_id,
                                Bytes::from(req),
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            decode_shard_neighbors_resp(&resp)
                        })?;
                    let mut next_frontier = ws.buffer()?;
                    for rows in batches {
                        for row in rows {
                            if round < hops {
                                for &(v, _) in &row.out_edges {
                                    if visited_set.mark(v)? {
                                        next_frontier.push(v)?;
                                    }
                                }
                            }
                            row_cache.insert(row.vid, row.out_edges)?;
                        }
                    }
                    frontier = next_frontier;
                }
            }
        }

        let mut sorted_vids = ws.collect(visited_set.keys().copied())?;
        drop(visited_set);
        sorted_vids.sort_unstable();
        let g2l = local_ids(&ws, &sorted_vids)?;
        let sub_n = sorted_vids.len();
        let mut indptr = ws.with_capacity(sub_n + 1)?;
        indptr.push(0_i64)?;
        let mut indices = ws.buffer()?;
        let mut weights = ws.buffer()?;
        let mut local_row = ws.buffer()?;
        for &gid in &sorted_vids {
            if let Some(edges) = row_cache.get(&gid) {
                local_row.clear();
                local_row.try_reserve(edges.len())?;
                for &(dst, w) in edges {
                    if let Some(&ld) = g2l.get(&dst) {
                        local_row.push((ld, w))?;
                    }
                }
                local_row.sort_unstable_by_key(|&(ld, _)| ld);
                for &(ld, w) in &local_row {
                    indices.push(ld)?;
                    weights.push(w)?;
                }
            }
            indptr.push(indices.len() as i64)?;
        }
        let names = ws
            .collect(sorted_vids.iter().map(|&id| id.to_string()))?
            .into_column();
        CsrGraph::new_with_direction(
            sub_n,
            indptr.into_column(),
            indices.into_column(),
            weights.into_column(),
            directed,
        )?
        .with_node_names(Some(names))
    }

    pub(crate) fn distributed_context_subgraph(
        &self,
        g: &GraphView<'_>,
        opts: &ContextSubgraphOpts,
    ) -> Result<ContextSubgraphResult> {
        let _ = TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT;
        let n = g.num_nodes();
        let ws = Workspace::new(g.resource_budget());
        let directed = g.is_directed();
        opts.cancellation.check()?;
        if n == 0 || opts.anchors.is_empty() || opts.max_nodes == 0 {
            return Ok(ContextSubgraphResult {
                nodes: Default::default(),
                edges: Default::default(),
                subgraph: CsrGraph::new_with_direction(
                    0,
                    tg_core::workspace::staging::filled(1, 0)?,
                    Default::default(),
                    Default::default(),
                    directed,
                )?,
            });
        }
        for &(aid, w) in &opts.anchors {
            if !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "non-finite or negative anchor weight {} on {}",
                    w, aid
                )));
            }
            if (aid as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "anchor {} >= num_nodes {}",
                    aid, n
                )));
            }
        }

        // Expand `max_hops + 1` neighborhood around anchors across active shard owners only,
        // remapping into a compact active CSR so exact bidirectional hub-damped local push +
        // Steiner bridge retention runs without touching unvisited shards!
        let world_size = self.world_size();
        let expand_hops = opts.max_hops.saturating_add(1).min(6);
        let bidir = opts.reverse_weight_scale > 0.0 && directed;
        let mut fetched = SearchMap::new(&ws);
        let mut frontier = ws.collect(opts.anchors.iter().map(|&(u, _)| u))?;
        frontier.sort_unstable();
        frontier.dedup();

        let fetch_batch = |batch: &[u32],
                           shards_opt: Option<&[GraphPartitionShard]>,
                           pool_job: Option<(&PeerConnectionPool, u64)>|
         -> Result<Vec<ShardVertexNeighborhood>> {
            let (per_worker, active_ranks) = group_frontier(&ws, batch, n, world_size)?;
            if let Some(shards) = shards_opt {
                self.messages_sent
                    .fetch_add(active_ranks.len() as u64, Ordering::Relaxed);
                let nested: Vec<Vec<ShardVertexNeighborhood>> = active_ranks
                    .par_iter()
                    .map(|&r| execute_shard_neighbors(&shards[r], bidir, &per_worker[r]))
                    .collect::<Result<_>>()?;
                Ok(ws.collect(nested.into_iter().flatten())?.into_column())
            } else if let Some((pool, job_id)) = pool_job {
                let nested: Vec<Vec<ShardVertexNeighborhood>> =
                    fanout_peers(active_ranks.len(), |idx| {
                        let r = active_ranks[idx];
                        let req = encode_shard_neighbors_req(bidir, &per_worker[r]);
                        let resp = pool.call(
                            r,
                            OP_SHARD_NEIGHBORS,
                            job_id,
                            Bytes::from(req),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_shard_neighbors_resp(&resp)
                    })?;
                Ok(ws.collect(nested.into_iter().flatten())?.into_column())
            } else {
                Ok(Default::default())
            }
        };

        let mut expand = |shards: Option<&[GraphPartitionShard]>,
                          connection: Option<(&PeerConnectionPool, u64)>|
         -> Result<()> {
            for round in 0..=expand_hops {
                opts.cancellation.check()?;
                if frontier.is_empty() {
                    break;
                }
                let rows = fetch_batch(&frontier, shards, connection)?;
                opts.cancellation.check()?;
                let mut next = ws.buffer()?;
                for row in rows {
                    if round < expand_hops {
                        for &(v, _) in &row.out_edges {
                            if !fetched.contains_key(&v) {
                                next.push(v)?;
                            }
                        }
                        if bidir {
                            for &(u, _) in &row.in_edges {
                                if !fetched.contains_key(&u) {
                                    next.push(u)?;
                                }
                            }
                        }
                    }
                    fetched.insert(row.vid, row)?;
                }
                next.sort_unstable();
                next.dedup();
                next.retain(|v| !fetched.contains_key(v));
                frontier = next;
            }

            Ok(())
        };
        match &self.mode {
            ClusterMode::InProc { .. } => {
                let shards = self.build_inproc_shards(g)?;
                expand(Some(&shards), None)?;
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;
                expand(None, Some((pool, job_id)))?;
            }
        }
        opts.cancellation.check()?;

        let mut gids = ws.collect(fetched.keys().copied())?;
        gids.sort_unstable();
        let g2l = local_ids(&ws, &gids)?;
        let mut edge_set = SearchMap::new(&ws);
        for (&gid, row) in fetched.iter() {
            let lu = g2l[&gid];
            for &(dst, w) in &row.out_edges {
                if let Some(&lv) = g2l.get(&dst) {
                    edge_set.insert((lu, lv), w)?;
                }
            }
            for &(src, w) in &row.in_edges {
                if let Some(&ls) = g2l.get(&src) {
                    edge_set.entry((ls, lu))?.or_insert(w);
                }
            }
        }
        let tri_edges = ws.collect(edge_set.iter().map(|(&(u, v), &w)| (u, v, w)))?;
        drop((fetched, edge_set));
        let local_csr = CsrGraph::from_edges(Some(gids.len()), &tri_edges, directed)?;

        let mut local_opts = opts.clone();
        local_opts.anchors = ws
            .collect(
                opts.anchors
                    .iter()
                    .filter_map(|&(gid, w)| g2l.get(&gid).map(|&lid| (lid, w))),
            )?
            .into_column();
        if let Some(ref raw_mask) = opts.roaring_mask {
            let allowed_global = tg_core::decode_roaring_bitmap(raw_mask)?;
            let mapped_allowed = ws.collect(
                gids.iter()
                    .enumerate()
                    .filter_map(|(lid, &gid)| allowed_global.contains(gid).then_some(lid as u32)),
            )?;
            local_opts.roaring_mask = Some(tg_core::encode_roaring_bitmap(&mapped_allowed)?);
        }

        let mut res = context_subgraph_csr(&local_csr, &local_opts)?;
        for node in &mut res.nodes {
            node.node_id = gids[node.node_id as usize];
        }
        for edge in &mut res.edges {
            edge.src = gids[edge.src as usize];
            edge.dst = gids[edge.dst as usize];
        }
        Ok(res)
    }
}
