//! Space node dictionary interning and reverse ID resolution gRPC handlers.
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
    pub async fn handle_intern_space_nodes(
        &self,
        req: Request<pb::InternSpaceNodesRequest>,
    ) -> Result<Response<pb::InternSpaceNodesResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::WRITE, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        if let Some(store) = self.space_mgr.meta_store() {
            let refs: Vec<&str> = inner.keys.iter().map(String::as_str).collect();
            let ids = store
                .intern_space_nodes(&inner.space_id, &refs)
                .map_err(tg_err_to_status)?;
            return Ok(Response::new(pb::InternSpaceNodesResponse { ids }));
        }
        // Ephemeral in-memory fallback when started without `--meta-db` and `space_id` is mounted:
        if let Ok(space) = self.space_mgr.get_or_wake_space(&inner.space_id) {
            let snap = space.load();
            if let Some(names) = snap
                .node_names_override
                .as_deref()
                .map(Vec::as_slice)
                .or(snap.base.node_names.as_deref())
            {
                let map: HashMap<&str, u32> = names
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.as_str(), idx as u32))
                    .collect();
                let mut next = names.len() as u32;
                let mut ids = Vec::with_capacity(inner.keys.len());
                for k in &inner.keys {
                    if let Some(&id) = map.get(k.as_str()) {
                        ids.push(id);
                    } else {
                        ids.push(next);
                        next = next.saturating_add(1);
                    }
                }
                return Ok(Response::new(pb::InternSpaceNodesResponse { ids }));
            }
        }
        Err(Status::failed_precondition(
            "tidegraphd was started without --meta-db <redb_path>",
        ))
    }

    pub async fn handle_resolve_space_nodes(
        &self,
        req: Request<pb::ResolveSpaceNodesRequest>,
    ) -> Result<Response<pb::ResolveSpaceNodesResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let mgr = Arc::clone(&self.space_mgr);
        let keys = tokio::task::spawn_blocking(move || {
            mgr.resolve_space_nodes(&inner.space_id, &inner.ids)
        })
        .await
        .map_err(|e| Status::internal(format!("ResolveSpaceNodes worker panicked: {}", e)))?
        .map_err(tg_err_to_status)?;
        Ok(Response::new(pb::ResolveSpaceNodesResponse { keys }))
    }
}
