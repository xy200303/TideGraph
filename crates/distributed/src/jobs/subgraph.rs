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

impl DistributedClusterPlugin {
    pub(crate) fn distributed_subgraph(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        hops: usize,
    ) -> Result<CsrGraph> {
        let _ = TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT;
        let n = g.num_nodes();
        let directed = g.is_directed();
        if seeds.is_empty() || n == 0 {
            return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed);
        }
        let mut visited_set = ahash::AHashSet::<u32>::with_capacity(seeds.len() * 8);
        let mut frontier = Vec::<u32>::new();
        for &s in seeds {
            if (s as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "subgraph seed {} >= num_nodes {}",
                    s, n
                )));
            }
            if visited_set.insert(s) {
                frontier.push(s);
            }
        }

        let world_size = self.world_size();
        let mut row_cache: ahash::AHashMap<u32, Vec<(u32, f32)>> = ahash::AHashMap::new();

        match &self.mode {
            ClusterMode::InProc { .. } => {
                let shards = self.build_inproc_shards(g)?;
                for round in 0..=hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let mut per_worker = vec![Vec::new(); world_size];
                    for &u in &frontier {
                        per_worker[GraphPartitionShard::owner_of(u, n, world_size)].push(u);
                    }
                    let active_ranks: Vec<usize> = (0..world_size)
                        .filter(|&r| !per_worker[r].is_empty())
                        .collect();
                    self.messages_sent
                        .fetch_add(active_ranks.len() as u64, Ordering::Relaxed);
                    let batches: Vec<Vec<ShardVertexNeighborhood>> = active_ranks
                        .par_iter()
                        .map(|&r| execute_shard_neighbors(&shards[r], false, &per_worker[r]))
                        .collect();
                    let mut next_frontier = Vec::new();
                    for rows in batches {
                        for row in rows {
                            if round < hops {
                                for &(v, _) in &row.out_edges {
                                    if visited_set.insert(v) {
                                        next_frontier.push(v);
                                    }
                                }
                            }
                            row_cache.insert(row.vid, row.out_edges);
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
                    let mut per_worker = vec![Vec::new(); world_size];
                    for &u in &frontier {
                        per_worker[GraphPartitionShard::owner_of(u, n, world_size)].push(u);
                    }
                    let active_ranks: Vec<usize> = (0..world_size)
                        .filter(|&r| !per_worker[r].is_empty())
                        .collect();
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
                    let mut next_frontier = Vec::new();
                    for rows in batches {
                        for row in rows {
                            if round < hops {
                                for &(v, _) in &row.out_edges {
                                    if visited_set.insert(v) {
                                        next_frontier.push(v);
                                    }
                                }
                            }
                            row_cache.insert(row.vid, row.out_edges);
                        }
                    }
                    frontier = next_frontier;
                }
            }
        }

        let mut sorted_vids: Vec<u32> = visited_set.into_iter().collect();
        sorted_vids.sort_unstable();
        let g2l: ahash::AHashMap<u32, u32> = sorted_vids
            .iter()
            .enumerate()
            .map(|(idx, &gid)| (gid, idx as u32))
            .collect();
        let sub_n = sorted_vids.len();
        let mut indptr = Vec::with_capacity(sub_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for &gid in &sorted_vids {
            if let Some(edges) = row_cache.get(&gid) {
                let mut local_row: Vec<(u32, f32)> = edges
                    .iter()
                    .filter_map(|&(dst, w)| g2l.get(&dst).map(|&ld| (ld, w)))
                    .collect();
                local_row.sort_unstable_by_key(|&(ld, _)| ld);
                for (ld, w) in local_row {
                    indices.push(ld);
                    weights.push(w);
                }
            }
            indptr.push(indices.len() as i64);
        }
        let names = sorted_vids.iter().map(|&id| id.to_string()).collect();
        CsrGraph::new_with_direction(sub_n, indptr, indices, weights, directed)?
            .with_node_names(Some(names))
    }

    pub(crate) fn distributed_context_subgraph(
        &self,
        g: &GraphView<'_>,
        opts: &ContextSubgraphOpts,
    ) -> Result<ContextSubgraphResult> {
        let _ = TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT;
        let n = g.num_nodes();
        let directed = g.is_directed();
        if n == 0 || opts.anchors.is_empty() || opts.max_nodes == 0 {
            return Ok(ContextSubgraphResult {
                nodes: Default::default(),
                edges: Default::default(),
                subgraph: CsrGraph::new_with_direction(
                    0,
                    vec![0],
                    Vec::new(),
                    Vec::new(),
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
        let mut fetched: ahash::AHashMap<u32, ShardVertexNeighborhood> = ahash::AHashMap::new();
        let mut frontier: Vec<u32> = opts.anchors.iter().map(|&(u, _)| u).collect();
        frontier.sort_unstable();
        frontier.dedup();

        let fetch_batch = |batch: &[u32],
                           shards_opt: Option<&[GraphPartitionShard]>,
                           pool_job: Option<(&PeerConnectionPool, u64)>|
         -> Result<Vec<ShardVertexNeighborhood>> {
            let mut per_worker = vec![Vec::new(); world_size];
            for &u in batch {
                per_worker[GraphPartitionShard::owner_of(u, n, world_size)].push(u);
            }
            let active_ranks: Vec<usize> = (0..world_size)
                .filter(|&r| !per_worker[r].is_empty())
                .collect();
            if let Some(shards) = shards_opt {
                self.messages_sent
                    .fetch_add(active_ranks.len() as u64, Ordering::Relaxed);
                let nested: Vec<Vec<ShardVertexNeighborhood>> = active_ranks
                    .par_iter()
                    .map(|&r| execute_shard_neighbors(&shards[r], bidir, &per_worker[r]))
                    .collect();
                Ok(nested.into_iter().flatten().collect())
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
                Ok(nested.into_iter().flatten().collect())
            } else {
                Ok(Vec::new())
            }
        };

        match &self.mode {
            ClusterMode::InProc { .. } => {
                let shards = self.build_inproc_shards(g)?;
                for round in 0..=expand_hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let rows = fetch_batch(&frontier, Some(&shards), None)?;
                    let mut next = Vec::new();
                    for row in rows {
                        if round < expand_hops {
                            for &(v, _) in &row.out_edges {
                                if !fetched.contains_key(&v) {
                                    next.push(v);
                                }
                            }
                            if bidir {
                                for &(u, _) in &row.in_edges {
                                    if !fetched.contains_key(&u) {
                                        next.push(u);
                                    }
                                }
                            }
                        }
                        fetched.insert(row.vid, row);
                    }
                    next.sort_unstable();
                    next.dedup();
                    next.retain(|v| !fetched.contains_key(v));
                    frontier = next;
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;
                for round in 0..=expand_hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let rows = fetch_batch(&frontier, None, Some((pool, job_id)))?;
                    let mut next = Vec::new();
                    for row in rows {
                        if round < expand_hops {
                            for &(v, _) in &row.out_edges {
                                if !fetched.contains_key(&v) {
                                    next.push(v);
                                }
                            }
                            if bidir {
                                for &(u, _) in &row.in_edges {
                                    if !fetched.contains_key(&u) {
                                        next.push(u);
                                    }
                                }
                            }
                        }
                        fetched.insert(row.vid, row);
                    }
                    next.sort_unstable();
                    next.dedup();
                    next.retain(|v| !fetched.contains_key(v));
                    frontier = next;
                }
            }
        }

        let mut gids: Vec<u32> = fetched.keys().copied().collect();
        gids.sort_unstable();
        let g2l: ahash::AHashMap<u32, u32> = gids
            .iter()
            .enumerate()
            .map(|(i, &gid)| (gid, i as u32))
            .collect();
        let mut edge_set: ahash::AHashMap<(u32, u32), f32> = ahash::AHashMap::new();
        for (&gid, row) in &fetched {
            let lu = g2l[&gid];
            for &(dst, w) in &row.out_edges {
                if let Some(&lv) = g2l.get(&dst) {
                    edge_set.insert((lu, lv), w);
                }
            }
            for &(src, w) in &row.in_edges {
                if let Some(&ls) = g2l.get(&src) {
                    edge_set.entry((ls, lu)).or_insert(w);
                }
            }
        }
        let tri_edges: Vec<(u32, u32, f32)> =
            edge_set.into_iter().map(|((u, v), w)| (u, v, w)).collect();
        let local_csr = CsrGraph::from_edges(Some(gids.len()), &tri_edges, directed)?;

        let mut local_opts = opts.clone();
        local_opts.anchors = opts
            .anchors
            .iter()
            .filter_map(|&(gid, w)| g2l.get(&gid).map(|&lid| (lid, w)))
            .collect();
        if let Some(ref raw_mask) = opts.roaring_mask {
            let allowed_global = tg_core::decode_roaring_bitmap(raw_mask)?;
            let mapped_allowed: Vec<u32> = gids
                .iter()
                .enumerate()
                .filter_map(|(lid, &gid)| allowed_global.contains(gid).then_some(lid as u32))
                .collect();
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
