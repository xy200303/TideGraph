//! Distributed programmable rule candidate evaluation (`run_build_rule_choices`).

use crate::cluster::{ClusterMode, DistributedClusterPlugin};
use crate::coordinator::{fanout_peers, next_job_id};
use crate::ops::execute_build_custom_kernel_tile;
use crate::protocol::OP_BUILD_KERNEL_TILE;
use crate::transport::TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL;
use crate::wire::{decode_csr_tile_wire, encode_build_kernel_tile_req};
use rayon::prelude::*;
use std::sync::atomic::Ordering;
use tg_backend::{EdgeKernelSpec, NodeFeatureTable};
use tg_core::{CsrGraph, Result};

impl DistributedClusterPlugin {
    pub(crate) fn run_build_rule_choices(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
    ) -> Result<CsrGraph> {
        let _ = TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL;
        let total_nodes = nodes.num_nodes;
        if total_nodes == 0 {
            return CsrGraph::new(0, vec![0], Vec::new(), Vec::new());
        }

        let world_size = self.world_size();
        let part_nodes = total_nodes.div_ceil(world_size).max(1);
        let slices: Vec<(usize, usize)> = (0..world_size)
            .filter_map(|r| {
                let start = r * part_nodes;
                (start < total_nodes)
                    .then(|| (start, (start + part_nodes).min(total_nodes) - start))
            })
            .collect();

        // Traffic model (`TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL`):
        // - 1 tile dispatch + 1 Top-K CSR tile response per worker (P messages total, O(P * projected input bytes + N * top_k) bytes).
        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let tiles: Vec<CsrGraph> = slices
                    .par_iter()
                    .map(|&(a_start, a_cnt)| -> Result<CsrGraph> {
                        let wire = execute_build_custom_kernel_tile(
                            local_engine,
                            a_start,
                            a_cnt,
                            nodes,
                            spec,
                        )?;
                        CsrGraph::new_tile(wire.num_nodes, wire.indptr, wire.indices, wire.weights)
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.messages_sent
                    .fetch_add(slices.len() as u64, Ordering::Relaxed);
                CsrGraph::concat_tiles(&tiles)
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = next_job_id();
                let tiles: Vec<CsrGraph> = fanout_peers(slices.len(), |idx| {
                    let (a_start, a_cnt) = slices[idx];
                    let payload = encode_build_kernel_tile_req(a_start, a_cnt, nodes, spec)?;
                    let resp = pool.call_prepared(
                        idx % pool.len(),
                        OP_BUILD_KERNEL_TILE,
                        job_id,
                        payload,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    let wire = decode_csr_tile_wire(&resp)?;
                    CsrGraph::new_tile(wire.num_nodes, wire.indptr, wire.indices, wire.weights)
                })?;
                CsrGraph::concat_tiles(&tiles)
            }
        }
    }
}

#[cfg(test)]
#[test]
fn projection_keeps_only_bound_rule_columns() -> Result<()> {
    use crate::wire::decode_build_kernel_tile_req;
    use tg_backend::{KernelExpr, NodeSide};
    let nodes = NodeFeatureTable::new(3)
        .with_i64_col("tick", vec![1, 2, 3])?
        .with_node_names(vec!["a".into(), "b".into(), "c".into()])?
        .with_f32_col("unused", vec![1., 2., 3.])?;
    let spec = EdgeKernelSpec::new(KernelExpr::node_attr(NodeSide::U, "tick"));
    let bytes = encode_build_kernel_tile_req(0, 3, &nodes, &spec)?.into_bytes();
    let decoded = decode_build_kernel_tile_req(&bytes)?;
    assert!(decoded.nodes.node_names.is_none());
    assert!(decoded.nodes.f32_cols.is_empty());
    assert_eq!(decoded.nodes.i64_cols, nodes.i64_cols);
    Ok(())
}
