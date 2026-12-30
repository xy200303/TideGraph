//! Budgeted GraphRAG `ContextSubgraph` and temporal `CausalSubgraph` gRPC handlers.
#![allow(clippy::result_large_err, unused_imports)]

use super::pb;
use super::service::{TideGraphGrpcService, to_space_proto};
use crate::auth::ApiPermissions;
use crate::error::tg_err_to_status;
use crate::query::resolve::resolve_snapshot_key;
use futures_core::Stream;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use tg_core::{
    CatalogSource, CausalSubgraphOpts, CausalTimeOrder, ContextEdge, ContextSubgraphOpts, CsrGraph,
    CsvEdgeOpts, DeltaEdgeRecord, Error, GraphSnapshot, ManagedSpaceInfo, PgEdgeOpts,
    StoredApiToken, causal_subgraph_catalog, causal_subgraph_snapshot, context_subgraph_catalog,
    context_subgraph_snapshot, import_graphar_uri,
};
use tg_runtime::{
    BuildOpts, Engine, ExecutionPlanner, Graph, GraphSource, ImportedGraph, LoadMode,
    PreflightOpts, QualityObjective, export_node_labels_pg, export_node_scores_pg, export_pg,
    load_vectors_pg,
};
use tokio::sync::mpsc;
use tonic::{Request, Response, Status};

fn map_context_edge_proto(snap: &GraphSnapshot, e: ContextEdge) -> pb::ContextEdgeProto {
    pb::ContextEdgeProto {
        src: e.src,
        dst: e.dst,
        weight: e.weight,
        edge_type: u32::from(e.edge_type),
        edge_seq_id: e.edge_seq_id,
        has_timestamp: e.timestamp_ms.is_some(),
        timestamp_ms: e.timestamp_ms.unwrap_or(0),
        is_bridge: e.is_bridge,
        src_external_id: snap
            .node_name(e.src as usize)
            .unwrap_or_default()
            .to_string(),
        dst_external_id: snap
            .node_name(e.dst as usize)
            .unwrap_or_default()
            .to_string(),
    }
}

const MAX_ONLINE_SUBGRAPH_NODES: usize = 50_000;
const MAX_ONLINE_SUBGRAPH_EDGES: usize = 250_000;
const MAX_ONLINE_SUBGRAPH_HOPS: usize = 32;

impl TideGraphGrpcService {
    pub async fn handle_query_context_subgraph(
        &self,
        req: Request<pb::ContextSubgraphRequest>,
    ) -> Result<Response<pb::ContextSubgraphResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let mgr = Arc::clone(&self.space_mgr);
        let resp =
            tokio::task::spawn_blocking(move || -> Result<pb::ContextSubgraphResponse, Status> {
                let causal_order = match inner.causal_order {
                    1 => CausalTimeOrder::NonDecreasing,
                    2 => CausalTimeOrder::StrictlyIncreasing,
                    _ => CausalTimeOrder::None,
                };

                if let Some((catalog, applied_seq)) = mgr
                    .get_disk_catalog(&inner.space_id)
                    .map_err(tg_err_to_status)?
                {
                    if inner.min_required_seq > 0 && applied_seq < inner.min_required_seq {
                        return Err(Status::failed_precondition(format!(
                            "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                            inner.space_id, applied_seq, inner.min_required_seq
                        )));
                    }
                    let cat_names = catalog.load_node_names().map_err(tg_err_to_status)?;
                    let name_map: Option<HashMap<&str, u32>> = cat_names.as_ref().map(|ns| {
                        ns.iter()
                            .enumerate()
                            .map(|(i, s)| (s.as_str(), i as u32))
                            .collect()
                    });
                    let mut anchors = Vec::with_capacity(inner.anchors.len());
                    for a in &inner.anchors {
                        let score = if a.score > 0.0 { a.score } else { 1.0 };
                        if !a.external_id.is_empty() {
                            let resolved = mgr
                                .meta_store()
                                .and_then(|st| {
                                    st.lookup_space_id(&inner.space_id, &a.external_id)
                                        .ok()
                                        .flatten()
                                })
                                .or_else(|| {
                                    name_map
                                        .as_ref()
                                        .and_then(|m| m.get(a.external_id.as_str()).copied())
                                })
                                .or_else(|| a.external_id.parse::<u32>().ok());
                            if let Some(uid) = resolved {
                                anchors.push((uid, score));
                            }
                        } else {
                            anchors.push((a.node_id, score));
                        }
                    }
                    let opts = ContextSubgraphOpts {
                        cancellation: Default::default(),
                        anchors,
                        alpha: if inner.alpha > 0.0 { inner.alpha } else { 0.85 },
                        eps: if inner.eps > 0.0 { inner.eps } else { 1e-4 },
                        degree_penalty: if inner.degree_penalty > 0.0 {
                            inner.degree_penalty
                        } else {
                            0.5
                        },
                        reverse_weight_scale: if inner.reverse_weight_scale > 0.0 {
                            inner.reverse_weight_scale
                        } else {
                            0.7
                        },
                        max_nodes: if inner.max_nodes > 0 {
                            (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                        } else {
                            48
                        },
                        max_edges: if inner.max_edges > 0 {
                            (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                        } else {
                            128
                        },
                        max_hops: if inner.max_hops > 0 {
                            (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                        } else {
                            3
                        },
                        bridge_anchors: !inner.disable_bridge_anchors,
                        node_type_mask: inner.node_type_mask,
                        edge_type_mask: inner.edge_type_mask,
                        roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                        time_half_life_ms: (inner.time_half_life_ms > 0)
                            .then_some(inner.time_half_life_ms),
                        reference_ts_ms: inner.has_reference_ts.then_some(inner.reference_ts_ms),
                        time_window_ms: inner
                            .has_time_window
                            .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                        causal_order,
                        max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                    };
                    let res = context_subgraph_catalog(&catalog, &opts)
                        .map_err(tg_err_to_status)?;
                    let nodes = res
                        .nodes
                        .into_iter()
                        .map(|n| pb::ContextNodeProto {
                            node_id: n.node_id,
                            external_id: n.external_id.unwrap_or_default(),
                            node_type: u32::from(n.node_type),
                            anchor_score: n.anchor_score,
                            ppr_score: n.ppr_score,
                            fused_score: n.fused_score,
                            hop: n.hop,
                            is_anchor: n.is_anchor,
                            is_bridge: n.is_bridge,
                        })
                        .collect();
                    let edges = res
                        .edges
                        .into_iter()
                        .map(|e| pb::ContextEdgeProto {
                            src: e.src,
                            dst: e.dst,
                            weight: e.weight,
                            edge_type: u32::from(e.edge_type),
                            edge_seq_id: e.edge_seq_id,
                            has_timestamp: e.timestamp_ms.is_some(),
                            timestamp_ms: e.timestamp_ms.unwrap_or(0),
                            is_bridge: e.is_bridge,
                            src_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.src as usize).cloned())
                                .unwrap_or_default(),
                            dst_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.dst as usize).cloned())
                                .unwrap_or_default(),
                        })
                        .collect();
                    return Ok(pb::ContextSubgraphResponse {
                        applied_seq,
                        nodes,
                        edges,
                    });
                }

                // Enforce Read-Your-Writes watermark before reading snapshot:
                let snap = mgr
                    .load_snapshot_at_least(&inner.space_id, inner.min_required_seq)
                    .map_err(tg_err_to_status)?;

                let mut anchors = Vec::with_capacity(inner.anchors.len());
                for a in &inner.anchors {
                    let score = if a.score > 0.0 { a.score } else { 1.0 };
                    if !a.external_id.is_empty() {
                        if let Some(uid) =
                            resolve_snapshot_key(&snap, &mgr, &inner.space_id, &a.external_id)
                        {
                            anchors.push((uid, score));
                        }
                    } else {
                        anchors.push((a.node_id, score));
                    }
                }

                let opts = ContextSubgraphOpts {
                    cancellation: Default::default(),
                    anchors,
                    alpha: if inner.alpha > 0.0 { inner.alpha } else { 0.85 },
                    eps: if inner.eps > 0.0 { inner.eps } else { 1e-4 },
                    degree_penalty: if inner.degree_penalty > 0.0 {
                        inner.degree_penalty
                    } else {
                        0.5
                    },
                    reverse_weight_scale: if inner.reverse_weight_scale > 0.0 {
                        inner.reverse_weight_scale
                    } else {
                        0.7
                    },
                    max_nodes: if inner.max_nodes > 0 {
                        (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                    } else {
                        48
                    },
                    max_edges: if inner.max_edges > 0 {
                        (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                    } else {
                        128
                    },
                    max_hops: if inner.max_hops > 0 {
                        (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                    } else {
                        3
                    },
                    bridge_anchors: !inner.disable_bridge_anchors,
                    node_type_mask: inner.node_type_mask,
                    edge_type_mask: inner.edge_type_mask,
                    roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                    time_half_life_ms: (inner.time_half_life_ms > 0)
                        .then_some(inner.time_half_life_ms),
                    reference_ts_ms: inner.has_reference_ts.then_some(inner.reference_ts_ms),
                    time_window_ms: inner
                        .has_time_window
                        .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                    causal_order,
                    max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                };

                let res = context_subgraph_snapshot(&snap, &opts).map_err(tg_err_to_status)?;
                let nodes = res
                    .nodes
                    .into_iter()
                    .map(|n| pb::ContextNodeProto {
                        node_id: n.node_id,
                        external_id: n.external_id.unwrap_or_default(),
                        node_type: u32::from(n.node_type),
                        anchor_score: n.anchor_score,
                        ppr_score: n.ppr_score,
                        fused_score: n.fused_score,
                        hop: n.hop,
                        is_anchor: n.is_anchor,
                        is_bridge: n.is_bridge,
                    })
                    .collect();
                let edges = res
                    .edges
                    .into_iter()
                    .map(|e| map_context_edge_proto(&snap, e))
                    .collect();

                Ok(pb::ContextSubgraphResponse {
                    applied_seq: snap.applied_seq,
                    nodes,
                    edges,
                })
            })
            .await
            .map_err(|e| Status::internal(format!("QueryContextSubgraph panicked: {}", e)))??;

        Ok(Response::new(resp))
    }

    pub async fn handle_query_causal_subgraph(
        &self,
        req: Request<pb::CausalSubgraphRequest>,
    ) -> Result<Response<pb::CausalSubgraphResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let mgr = Arc::clone(&self.space_mgr);
        let resp =
            tokio::task::spawn_blocking(move || -> Result<pb::CausalSubgraphResponse, Status> {
                let order = match inner.order {
                    2 => CausalTimeOrder::StrictlyIncreasing,
                    _ => CausalTimeOrder::NonDecreasing,
                };

                if let Some((catalog, applied_seq)) = mgr
                    .get_disk_catalog(&inner.space_id)
                    .map_err(tg_err_to_status)?
                {
                    if inner.min_required_seq > 0 && applied_seq < inner.min_required_seq {
                        return Err(Status::failed_precondition(format!(
                            "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                            inner.space_id, applied_seq, inner.min_required_seq
                        )));
                    }
                    let cat_names = catalog.load_node_names().map_err(tg_err_to_status)?;
                    let name_map: Option<HashMap<&str, u32>> = cat_names.as_ref().map(|ns| {
                        ns.iter()
                            .enumerate()
                            .map(|(i, s)| (s.as_str(), i as u32))
                            .collect()
                    });
                    let mut seeds = Vec::with_capacity(inner.seeds.len());
                    for s in &inner.seeds {
                        let init_ts = s.has_initial_ts.then_some(s.initial_ts_ms);
                        if !s.external_id.is_empty() {
                            let resolved = mgr
                                .meta_store()
                                .and_then(|st| {
                                    st.lookup_space_id(&inner.space_id, &s.external_id)
                                        .ok()
                                        .flatten()
                                })
                                .or_else(|| {
                                    name_map
                                        .as_ref()
                                        .and_then(|m| m.get(s.external_id.as_str()).copied())
                                })
                                .or_else(|| s.external_id.parse::<u32>().ok());
                            if let Some(uid) = resolved {
                                seeds.push((uid, init_ts));
                            }
                        } else {
                            seeds.push((s.node_id, init_ts));
                        }
                    }
                    let opts = CausalSubgraphOpts {
                        cancellation: Default::default(),
                        seeds,
                        max_hops: if inner.max_hops > 0 {
                            (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                        } else {
                            4
                        },
                        max_nodes: if inner.max_nodes > 0 {
                            (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                        } else {
                            64
                        },
                        max_edges: if inner.max_edges > 0 {
                            (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                        } else {
                            192
                        },
                        order,
                        time_window_ms: inner
                            .has_time_window
                            .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                        max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                        node_type_mask: inner.node_type_mask,
                        edge_type_mask: inner.edge_type_mask,
                        roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                    };
                    let res =
                        causal_subgraph_catalog(&catalog, &opts).map_err(tg_err_to_status)?;
                    let nodes = res
                        .nodes
                        .into_iter()
                        .map(|n| pb::CausalNodeProto {
                            node_id: n.node_id,
                            external_id: n.external_id.unwrap_or_default(),
                            node_type: u32::from(n.node_type),
                            hop: n.hop,
                            has_earliest_arrival_ts: n.earliest_arrival_ts_ms.is_some(),
                            earliest_arrival_ts_ms: n.earliest_arrival_ts_ms.unwrap_or(0),
                            path_score: 1.0 / ((n.hop + 1) as f32),
                        })
                        .collect();
                    let edges = res
                        .edges
                        .into_iter()
                        .map(|e| pb::ContextEdgeProto {
                            src: e.src,
                            dst: e.dst,
                            weight: e.weight,
                            edge_type: u32::from(e.edge_type),
                            edge_seq_id: e.edge_seq_id,
                            has_timestamp: e.timestamp_ms.is_some(),
                            timestamp_ms: e.timestamp_ms.unwrap_or(0),
                            is_bridge: e.is_bridge,
                            src_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.src as usize).cloned())
                                .unwrap_or_default(),
                            dst_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.dst as usize).cloned())
                                .unwrap_or_default(),
                        })
                        .collect();
                    return Ok(pb::CausalSubgraphResponse {
                        applied_seq,
                        nodes,
                        edges,
                    });
                }

                // Enforce Read-Your-Writes watermark before reading snapshot:
                let snap = mgr
                    .load_snapshot_at_least(&inner.space_id, inner.min_required_seq)
                    .map_err(tg_err_to_status)?;

                let mut seeds = Vec::with_capacity(inner.seeds.len());
                for s in &inner.seeds {
                    let init_ts = s.has_initial_ts.then_some(s.initial_ts_ms);
                    if !s.external_id.is_empty() {
                        if let Some(uid) =
                            resolve_snapshot_key(&snap, &mgr, &inner.space_id, &s.external_id)
                        {
                            seeds.push((uid, init_ts));
                        }
                    } else {
                        seeds.push((s.node_id, init_ts));
                    }
                }
                let opts = CausalSubgraphOpts {
                    cancellation: Default::default(),
                    seeds,
                    max_hops: if inner.max_hops > 0 {
                        (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                    } else {
                        4
                    },
                    max_nodes: if inner.max_nodes > 0 {
                        (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                    } else {
                        64
                    },
                    max_edges: if inner.max_edges > 0 {
                        (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                    } else {
                        192
                    },
                    order,
                    time_window_ms: inner
                        .has_time_window
                        .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                    max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                    node_type_mask: inner.node_type_mask,
                    edge_type_mask: inner.edge_type_mask,
                    roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                };

                let res = causal_subgraph_snapshot(&snap, &opts).map_err(tg_err_to_status)?;
                let nodes = res
                    .nodes
                    .into_iter()
                    .map(|n| pb::CausalNodeProto {
                        node_id: n.node_id,
                        external_id: n.external_id.unwrap_or_default(),
                        node_type: u32::from(n.node_type),
                        hop: n.hop,
                        has_earliest_arrival_ts: n.earliest_arrival_ts_ms.is_some(),
                        earliest_arrival_ts_ms: n.earliest_arrival_ts_ms.unwrap_or(0),
                        path_score: 1.0 / ((n.hop + 1) as f32),
                    })
                    .collect();
                let edges = res
                    .edges
                    .into_iter()
                    .map(|e| map_context_edge_proto(&snap, e))
                    .collect();

                Ok(pb::CausalSubgraphResponse {
                    applied_seq: snap.applied_seq,
                    nodes,
                    edges,
                })
            })
            .await
            .map_err(|e| Status::internal(format!("QueryCausalSubgraph panicked: {}", e)))??;

        Ok(Response::new(resp))
    }
}
