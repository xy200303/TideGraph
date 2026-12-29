//! Incremental delta append, PostgreSQL watermark catch-up, and space compaction handlers.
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

impl TideGraphGrpcService {
    pub async fn handle_apply_delta(
        &self,
        req: Request<pb::ApplyDeltaRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::WRITE, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let svc = self.clone();
        let cancel = tg_core::CancellationToken::default();
        let _guard = crate::CancelOnDrop(cancel.clone());
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            cancel.check().map_err(tg_err_to_status)?;
            let space = svc
                .space_mgr
                .get_or_wake_space(&inner.space_id)
                .map_err(tg_err_to_status)?;
            let cur = space.load();
            let mut keys = tg_core::DeltaKeys::new(&cur);
            let mut resolve_id = |raw_id: u32, key: &str| -> Result<u32, Status> {
                if key.is_empty() {
                    Ok(raw_id)
                } else {
                    keys.resolve(key).map_err(tg_err_to_status)
                }
            };

            let mut upserts = Vec::with_capacity(inner.upserts.len());
            for e in &inner.upserts {
                let u = resolve_id(e.src, &e.src_key)?;
                let v = resolve_id(e.dst, &e.dst_key)?;
                upserts.push(DeltaEdgeRecord {
                    src: u,
                    dst: v,
                    weight: e.weight,
                    timestamp_ms: e.has_timestamp.then_some(e.timestamp_ms),
                    edge_type: u16::try_from(e.edge_type)
                        .map_err(|_| Status::invalid_argument("edge type exceeds u16"))?,
                    edge_seq_id: if e.edge_seq_id != 0 {
                        e.edge_seq_id
                    } else {
                        inner.seq_id
                    },
                });
            }

            let mut removals = Vec::with_capacity(inner.removals.len());
            for r in &inner.removals {
                let u = resolve_id(r.src, &r.src_key)?;
                let v = resolve_id(r.dst, &r.dst_key)?;
                removals.push((u, v));
            }

            let mut nt_updates = Vec::with_capacity(inner.node_types.len());
            for nt in &inner.node_types {
                let u = resolve_id(nt.node_id, &nt.node_key)?;
                nt_updates.push((
                    u,
                    u16::try_from(nt.node_type)
                        .map_err(|_| Status::invalid_argument("node type exceeds u16"))?,
                ));
            }

            let segment = tg_core::MicroDeltaSegment::build(
                inner.seq_id,
                &upserts,
                &removals,
                &nt_updates,
                cur.base.directed,
            )
            .map_err(tg_err_to_status)?;
            let info = svc
                .space_mgr
                .commit_delta(&space, &cur, segment, keys, inner.compact, &cancel)
                .map_err(tg_err_to_status)?;
            let _ = svc.space_mgr.enforce_memory_budget(Some(&inner.space_id));
            Ok(info)
        })
        .await
        .map_err(|e| Status::internal(format!("ApplyDelta worker panicked: {}", e)))??;

        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_sync_space_delta(
        &self,
        req: Request<pb::SyncSpaceDeltaRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::WRITE, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        if !inner.override_dsn.trim().is_empty() {
            self.auth.validate_remote_target(&inner.override_dsn)?;
        }
        let mgr = Arc::clone(&self.space_mgr);
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            let dsn_opt =
                (!inner.override_dsn.trim().is_empty()).then_some(inner.override_dsn.as_str());
            let qry_opt =
                (!inner.override_query.trim().is_empty()).then_some(inner.override_query.as_str());
            let info = mgr
                .sync_space_from_pg(&inner.space_id, dsn_opt, qry_opt)
                .map_err(tg_err_to_status)?;
            let _ = mgr.enforce_memory_budget(Some(&inner.space_id));
            if inner.min_required_seq > 0 && info.applied_seq < inner.min_required_seq {
                return Err(Status::failed_precondition(format!(
                    "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                    inner.space_id, info.applied_seq, inner.min_required_seq
                )));
            }
            Ok(info)
        })
        .await
        .map_err(|e| Status::internal(format!("SyncSpaceDelta worker panicked: {}", e)))??;

        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_compact_space(
        &self,
        req: Request<pb::CompactSpaceRequest>,
    ) -> Result<Response<pb::CompactSpaceResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let validated_ipc_out = if !inner.ipc_output_path.trim().is_empty() {
            Some(
                self.auth
                    .validate_local_path(&inner.ipc_output_path, true)?,
            )
        } else {
            None
        };
        let mgr = Arc::clone(&self.space_mgr);
        let (info, reindexed) =
            tokio::task::spawn_blocking(move || -> Result<(ManagedSpaceInfo, bool), Status> {
                let space = mgr
                    .get_or_wake_space(&inner.space_id)
                    .map_err(tg_err_to_status)?;
                let thresh = if inner.hole_ratio_threshold > 0.0 {
                    inner.hole_ratio_threshold
                } else {
                    0.5
                };
                let min_nodes = if inner.min_nodes_for_reindex > 0 {
                    inner.min_nodes_for_reindex as usize
                } else {
                    16
                };
                let ipc_path = validated_ipc_out.as_deref();
                let (_, did_reindex) = space
                    .compact(
                        inner.reclaim_holes,
                        thresh,
                        min_nodes,
                        mgr.meta_store(),
                        ipc_path,
                    )
                    .map_err(tg_err_to_status)?;
                let info = mgr.space_info(&inner.space_id).map_err(tg_err_to_status)?;
                Ok((info, did_reindex))
            })
            .await
            .map_err(|e| Status::internal(format!("CompactSpace worker panicked: {}", e)))??;

        Ok(Response::new(pb::CompactSpaceResponse {
            space: Some(to_space_proto(info)),
            reindexed_holes: reindexed,
        }))
    }
}
