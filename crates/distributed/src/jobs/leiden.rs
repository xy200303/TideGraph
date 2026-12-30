//! Distributed multilevel coarsening Leiden community detection.

use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::fanout_peers;
use crate::ops::{
    LocalSymShard, build_coarsened_leiden_shards, execute_leiden_coarsen_shard,
    execute_leiden_intra_wcc_shard, execute_leiden_move_shard, execute_leiden_quality_shard,
};
use crate::protocol::{
    OP_INSTALL_LEIDEN_LEVEL, OP_LEIDEN_COARSEN_SHARD, OP_LEIDEN_INTRA_WCC, OP_LEIDEN_MOVE_SHARD,
    OP_LEIDEN_QUALITY_SHARD,
};
use crate::transport::TRAFFIC_MODEL_MULTILEVEL_LEIDEN;
use crate::wire::{
    CoarsenedShardPart, LeidenLevelShard, LeidenQualityPart, WireReader,
    decode_leiden_coarsen_resp, decode_leiden_quality_resp, decode_u32_pairs_payload,
    decode_u32_vec_and_u64, encode_leiden_intra_wcc_req, encode_leiden_labels,
    encode_leiden_level_shard, encode_leiden_move_req,
};
use bytes::Bytes;
use rayon::prelude::*;
use std::sync::atomic::Ordering;
use tg_backend::{CommunityResult, QualityObjective, compact_labels_inplace};
use tg_core::{Error, Result, ResultBuffer};
use tg_model::GraphView;

impl DistributedClusterPlugin {
    pub(crate) fn run_distributed_leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        let _ = TRAFFIC_MODEL_MULTILEVEL_LEIDEN;
        if resolution <= 0.0 || !resolution.is_finite() {
            return Err(Error::InvalidArgument(
                "resolution must be finite and > 0.0".into(),
            ));
        }
        let n = g.num_nodes();
        if n == 0 {
            return Ok(CommunityResult {
                labels: ResultBuffer::default(),
                num_communities: 0,
                modularity: 0.0,
            });
        }

        let gamma = resolution as f64;
        let is_cpm = matches!(objective, QualityObjective::Cpm);
        let output = g.resource_budget().reserve_output::<u32>(n)?;
        let mut fine_to_cur = output.into_buffer(crate::memory::id_column(n)?)?;

        let ws = tg_core::Workspace::new(g.resource_budget());
        let compute_final_score = |parts: Vec<LeidenQualityPart>, num_comm: usize| -> Result<f64> {
            let mut internal_w = ws.alloc_filled(num_comm, 0.0_f64)?;
            let mut tot_strength = ws.alloc_filled(num_comm, 0.0_f64)?;
            let mut tot_size = ws.alloc_filled(num_comm, 0.0_f64)?;
            let mut total_2m = 0.0_f64;
            for (iw, ts, sz, lw) in parts {
                total_2m += lw;
                for c in 0..num_comm {
                    internal_w[c] += iw[c];
                    tot_strength[c] += ts[c];
                    tot_size[c] += sz[c];
                }
            }
            if total_2m <= 0.0 {
                return Ok(0.0);
            }
            let inv_2m = 1.0 / total_2m;
            let mut score = 0.0_f64;
            for c in 0..num_comm {
                if is_cpm {
                    let n_c = tot_size[c];
                    score += 0.5 * internal_w[c] - 0.5 * gamma * n_c * (n_c - 1.0);
                } else {
                    let e_c = internal_w[c] * inv_2m;
                    let a_c = tot_strength[c] * inv_2m;
                    score += e_c - gamma * a_c * a_c;
                }
            }
            Ok(score)
        };

        let decode_init_stats = |bytes: &[u8]| -> Result<(usize, f64, Vec<f64>, Vec<f64>)> {
            let mut r = WireReader::new(bytes);
            let start = r.read_usize()?;
            let lw = r.read_f64()?;
            let n1 = r.read_usize()?;
            let mut st = tg_core::workspace::staging::column(n1)?;
            for _ in 0..n1 {
                st.push(r.read_f64()?);
            }
            let n2 = r.read_usize()?;
            let mut sz = tg_core::workspace::staging::column(n2)?;
            for _ in 0..n2 {
                sz.push(r.read_f64()?);
            }
            Ok((start, lw, st, sz))
        };

        match &self.mode {
            ClusterMode::InProc { world_size, .. } => {
                let shards = self.build_inproc_shards(g)?;
                let base_syms: Vec<LocalSymShard> = shards
                    .par_iter()
                    .map(LocalSymShard::from_partition_shard)
                    .collect::<Result<_>>()?;
                let base_levels: Vec<LeidenLevelShard> = base_syms
                    .iter()
                    .map(LeidenLevelShard::from_local_sym)
                    .collect::<Result<_>>()?;
                let total_2m: f64 = base_levels.iter().map(|s| s.local_total_weight).sum();
                if total_2m <= 0.0 {
                    return Ok(CommunityResult {
                        labels: fine_to_cur,
                        num_communities: n,
                        modularity: 0.0,
                    });
                }

                let mut cur_shards = std::borrow::Cow::Borrowed(base_levels.as_slice());
                let mut cur_n = n;
                let color_mod = if *world_size <= 1 { 1_u32 } else { 4_u32 };

                for _level in 0..8 {
                    let mut strengths = ws.alloc_filled(cur_n, 0.0_f64)?;
                    let mut sizes = ws.alloc_filled(cur_n, 0.0_f64)?;
                    for sh in cur_shards.iter() {
                        strengths[sh.start_node..(sh.start_node + sh.num_local_nodes)]
                            .copy_from_slice(&sh.mod_node_strengths);
                        sizes[sh.start_node..(sh.start_node + sh.num_local_nodes)]
                            .copy_from_slice(&sh.node_sizes);
                    }
                    let penalty_scale = if is_cpm { gamma } else { gamma / total_2m };
                    let mut labels = ws.collect(0..cur_n as u32)?;
                    let mut comm_mass = ws.alloc_filled(cur_n, 0.0_f64)?;
                    let mut ever_moved = false;

                    for _sweep in 0..12 {
                        let mut sweep_moved = 0_u64;
                        for bucket in 0..color_mod {
                            comm_mass.fill(0.0);
                            for u in 0..cur_n {
                                let m = if is_cpm { sizes[u] } else { strengths[u] };
                                comm_mass[labels[u] as usize] += m;
                            }
                            let outs: Vec<(usize, Vec<u32>, u64)> = cur_shards
                                .par_iter()
                                .map(|sh| {
                                    let (nl, mv) = execute_leiden_move_shard(
                                        sh,
                                        &labels,
                                        &comm_mass,
                                        penalty_scale,
                                        is_cpm,
                                        bucket,
                                        color_mod,
                                    )?;
                                    Ok((sh.start_node, nl, mv))
                                })
                                .collect::<Result<_>>()?;
                            for (s, nl, mv) in outs {
                                if !nl.is_empty() {
                                    labels[s..(s + nl.len())].copy_from_slice(&nl);
                                }
                                sweep_moved += mv;
                            }
                            self.messages_sent
                                .fetch_add(cur_shards.len() as u64, Ordering::Relaxed);
                        }
                        if sweep_moved > 0 {
                            ever_moved = true;
                        } else {
                            break;
                        }
                    }

                    let _ = compact_labels_inplace(&ws, &mut labels)?;
                    // Connected subcommunity refinement:
                    let mut comp = ws.collect(0..cur_n as u32)?;
                    loop {
                        let props: Vec<Vec<(u32, u32)>> = cur_shards
                            .par_iter()
                            .map(|sh| execute_leiden_intra_wcc_shard(sh, &labels, &comp))
                            .collect::<Result<_>>()?;
                        let mut changed = 0_u64;
                        for list in props {
                            for (v, cand) in list {
                                if cand < comp[v as usize] {
                                    comp[v as usize] = cand;
                                    changed += 1;
                                }
                            }
                        }
                        if changed == 0 {
                            break;
                        }
                        for u in 0..cur_n {
                            let p = comp[u] as usize;
                            comp[u] = comp[p];
                        }
                    }
                    let num_next = compact_labels_inplace(&ws, &mut comp)?;
                    for c in &mut fine_to_cur {
                        *c = comp[*c as usize];
                    }
                    if !ever_moved || num_next >= cur_n || num_next <= 1 {
                        break;
                    }
                    let parts: Vec<CoarsenedShardPart> = cur_shards
                        .par_iter()
                        .map(|sh| execute_leiden_coarsen_shard(sh, num_next, &comp))
                        .collect::<Result<_>>()?;
                    cur_shards = std::borrow::Cow::Owned(build_coarsened_leiden_shards(
                        num_next,
                        *world_size,
                        parts,
                    )?);
                    cur_n = num_next;
                }

                let num_communities = compact_labels_inplace(&ws, &mut fine_to_cur)?;
                let q_parts: Vec<LeidenQualityPart> = base_levels
                    .par_iter()
                    .map(|sh| execute_leiden_quality_shard(sh, num_communities, &fine_to_cur))
                    .collect::<Result<_>>()?;
                let modularity = compute_final_score(q_parts, num_communities)?;
                Ok(CommunityResult {
                    labels: fine_to_cur,
                    num_communities,
                    modularity,
                })
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;

                // Initialize level-0 Leiden symmetric shards on workers:
                let init_raws: Vec<Bytes> = fanout_peers(world_size, |r| {
                    pool.call(
                        r,
                        OP_INSTALL_LEIDEN_LEVEL,
                        job_id,
                        Bytes::new(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )
                })?;

                let mut cur_n = n;
                let mut strengths = ws.alloc_filled(cur_n, 0.0_f64)?;
                let mut sizes = ws.alloc_filled(cur_n, 0.0_f64)?;
                let mut start_nodes = ws.alloc_filled(world_size, 0_usize)?;
                let mut total_2m = 0.0_f64;
                for (r, bytes) in init_raws.into_iter().enumerate() {
                    let (s, lw, st, sz) = decode_init_stats(&bytes)?;
                    start_nodes[r] = s;
                    total_2m += lw;
                    if !st.is_empty() {
                        strengths[s..(s + st.len())].copy_from_slice(&st);
                        sizes[s..(s + sz.len())].copy_from_slice(&sz);
                    }
                }
                if total_2m <= 0.0 {
                    return Ok(CommunityResult {
                        labels: fine_to_cur,
                        num_communities: n,
                        modularity: 0.0,
                    });
                }

                let color_mod = if world_size <= 1 { 1_u32 } else { 4_u32 };

                for _level in 0..8 {
                    let penalty_scale = if is_cpm { gamma } else { gamma / total_2m };
                    let mut labels = ws.collect(0..cur_n as u32)?;
                    let mut comm_mass = ws.alloc_filled(cur_n, 0.0_f64)?;
                    let mut ever_moved = false;

                    for _sweep in 0..12 {
                        let mut sweep_moved = 0_u64;
                        for bucket in 0..color_mod {
                            comm_mass.fill(0.0);
                            for u in 0..cur_n {
                                let m = if is_cpm { sizes[u] } else { strengths[u] };
                                comm_mass[labels[u] as usize] += m;
                            }
                            let req_bytes = Bytes::from(encode_leiden_move_req(
                                penalty_scale,
                                is_cpm,
                                bucket,
                                color_mod,
                                &labels,
                                &comm_mass,
                            ));
                            let steps: Vec<(Vec<u32>, u64)> = fanout_peers(world_size, |r| {
                                let resp = pool.call(
                                    r,
                                    OP_LEIDEN_MOVE_SHARD,
                                    job_id,
                                    req_bytes.clone(),
                                    &self.tx_bytes,
                                    &self.rx_bytes,
                                    &self.messages_sent,
                                )?;
                                decode_u32_vec_and_u64(&resp)
                            })?;
                            for (r, (nl, mv)) in steps.into_iter().enumerate() {
                                let s = start_nodes[r];
                                if !nl.is_empty() {
                                    labels[s..(s + nl.len())].copy_from_slice(&nl);
                                }
                                sweep_moved += mv;
                            }
                        }
                        if sweep_moved > 0 {
                            ever_moved = true;
                        } else {
                            break;
                        }
                    }

                    let _ = compact_labels_inplace(&ws, &mut labels)?;
                    // Connected subcommunity refinement across workers:
                    let mut comp = ws.collect(0..cur_n as u32)?;
                    loop {
                        let req_bytes = Bytes::from(encode_leiden_intra_wcc_req(&labels, &comp));
                        let props: Vec<Vec<(u32, u32)>> = fanout_peers(world_size, |r| {
                            let resp = pool.call(
                                r,
                                OP_LEIDEN_INTRA_WCC,
                                job_id,
                                req_bytes.clone(),
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            decode_u32_pairs_payload(&resp)
                        })?;
                        let mut changed = 0_u64;
                        for list in props {
                            for (v, cand) in list {
                                if cand < comp[v as usize] {
                                    comp[v as usize] = cand;
                                    changed += 1;
                                }
                            }
                        }
                        if changed == 0 {
                            break;
                        }
                        for u in 0..cur_n {
                            let p = comp[u] as usize;
                            comp[u] = comp[p];
                        }
                    }

                    let num_next = compact_labels_inplace(&ws, &mut comp)?;
                    for c in &mut fine_to_cur {
                        *c = comp[*c as usize];
                    }
                    if !ever_moved || num_next >= cur_n || num_next <= 1 {
                        break;
                    }

                    let c_req = Bytes::from(encode_leiden_labels(num_next as u32, &comp));
                    let parts: Vec<CoarsenedShardPart> = fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_LEIDEN_COARSEN_SHARD,
                            job_id,
                            c_req.clone(),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_leiden_coarsen_resp(&resp)
                    })?;

                    let next_shards = build_coarsened_leiden_shards(num_next, world_size, parts)?;
                    cur_n = num_next;
                    strengths.truncate(cur_n);
                    strengths.fill(0.);
                    sizes.truncate(cur_n);
                    sizes.fill(0.);
                    let next_stats: Vec<Bytes> = fanout_peers(world_size, |r| {
                        let payload = encode_leiden_level_shard(&next_shards[r]);
                        pool.call(
                            r,
                            OP_INSTALL_LEIDEN_LEVEL,
                            job_id,
                            Bytes::from(payload),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )
                    })?;
                    for (r, bytes) in next_stats.into_iter().enumerate() {
                        let (s, _lw, st, sz) = decode_init_stats(&bytes)?;
                        start_nodes[r] = s;
                        if !st.is_empty() {
                            strengths[s..(s + st.len())].copy_from_slice(&st);
                            sizes[s..(s + sz.len())].copy_from_slice(&sz);
                        }
                    }
                }

                let num_communities = compact_labels_inplace(&ws, &mut fine_to_cur)?;
                let q_req = Bytes::from(encode_leiden_labels(num_communities as u32, &fine_to_cur));
                let q_parts: Vec<LeidenQualityPart> = fanout_peers(world_size, |r| {
                    let resp = pool.call(
                        r,
                        OP_LEIDEN_QUALITY_SHARD,
                        job_id,
                        q_req.clone(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_leiden_quality_resp(&resp)
                })?;
                let modularity = compute_final_score(q_parts, num_communities)?;
                Ok(CommunityResult {
                    labels: fine_to_cur,
                    num_communities,
                    modularity,
                })
            }
        }
    }
}
