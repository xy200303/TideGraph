//! Admin-scoped API token creation, listing, and revocation gRPC handlers.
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

fn to_token_info_proto(rec: StoredApiToken) -> pb::TokenInfoProto {
    pb::TokenInfoProto {
        id: rec.id,
        name: rec.name,
        token_preview: rec.token_preview,
        role: rec.role,
        space_patterns: rec.space_patterns,
        created_at_ms: rec.created_at_ms,
        has_expiry: rec.expires_at_ms.is_some(),
        expires_at_ms: rec.expires_at_ms.unwrap_or(0),
    }
}

impl TideGraphGrpcService {
    pub async fn handle_create_token(
        &self,
        req: Request<pb::CreateTokenRequest>,
    ) -> Result<Response<pb::CreateTokenResponse>, Status> {
        self.auth
            .authenticate_business(&req, ApiPermissions::TOKEN_MANAGE)?;
        let inner = req.into_inner();
        let ttl = (inner.ttl_sec > 0).then_some(inner.ttl_sec);
        let issued = self
            .auth
            .create_scoped_token(&inner.name, &inner.role, &inner.space_patterns, ttl)
            .map_err(tg_err_to_status)?;
        Ok(Response::new(pb::CreateTokenResponse {
            token: issued.raw_token,
            info: Some(to_token_info_proto(issued.record)),
        }))
    }

    pub async fn handle_list_tokens(
        &self,
        req: Request<pb::ListTokensRequest>,
    ) -> Result<Response<pb::ListTokensResponse>, Status> {
        self.auth
            .authenticate_business(&req, ApiPermissions::TOKEN_MANAGE)?;
        let tokens = self
            .auth
            .list_scoped_tokens()
            .into_iter()
            .map(to_token_info_proto)
            .collect();
        Ok(Response::new(pb::ListTokensResponse { tokens }))
    }

    pub async fn handle_revoke_token(
        &self,
        req: Request<pb::RevokeTokenRequest>,
    ) -> Result<Response<pb::RevokeTokenResponse>, Status> {
        self.auth
            .authenticate_business(&req, ApiPermissions::TOKEN_MANAGE)?;
        let tid = req.into_inner().token_id;
        let revoked = self
            .auth
            .revoke_scoped_token(&tid)
            .map_err(tg_err_to_status)?;
        Ok(Response::new(pb::RevokeTokenResponse {
            token_id: tid,
            revoked,
        }))
    }
}
