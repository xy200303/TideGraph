//! `TideGraphGrpcService` shared context facade and `Ping` handler.
#![allow(clippy::result_large_err)]

use super::pb;
use crate::auth::{ApiPermissions, AuthManager};
use crate::context::ServerContext;
use crate::error::tg_err_to_status;
use std::ops::Deref;
use std::sync::Arc;
use tg_core::{ManagedSpaceInfo, SpaceManager};
use tg_runtime::{Engine, has_object_store_backend, has_postgres_backend, has_redb_backend};
use tonic::{Request, Response, Status};

pub(super) fn to_space_proto(info: ManagedSpaceInfo) -> pb::SpaceInfo {
    pb::SpaceInfo {
        space_id: info.space_id,
        num_nodes: info.num_nodes as u64,
        num_edges: info.num_edges as u64,
        logical_num_edges: info.logical_num_edges as u64,
        num_self_loops: info.num_self_loops as u64,
        pending_segments: info.pending_segments as u64,
        pending_delta_entries: info.pending_delta_entries as u64,
        applied_seq: info.applied_seq,
        directed: info.directed,
        hibernated: info.hibernated,
        has_pg_sync: info.has_pg_sync,
        resident_bytes: info.resident_bytes as u64,
        disk_scanned: info.disk_scanned,
    }
}

#[derive(Clone)]
pub struct TideGraphGrpcService {
    pub(crate) ctx: ServerContext,
}

impl Deref for TideGraphGrpcService {
    type Target = ServerContext;
    fn deref(&self) -> &Self::Target {
        &self.ctx
    }
}

impl TideGraphGrpcService {
    pub fn new(
        space_mgr: Arc<SpaceManager>,
        default_engine: Engine,
        auth_token: Option<String>,
    ) -> Self {
        let meta = space_mgr.meta_store().cloned();
        let auth = AuthManager::from_optional_token(auth_token, meta);
        Self::with_auth(space_mgr, default_engine, auth)
    }

    pub fn with_auth(
        space_mgr: Arc<SpaceManager>,
        default_engine: Engine,
        auth: Arc<AuthManager>,
    ) -> Self {
        let meta = space_mgr.meta_store().cloned();
        Self {
            ctx: ServerContext::from_space_manager(space_mgr, default_engine, meta, auth, None),
        }
    }

    pub(crate) fn from_context(ctx: ServerContext) -> Self {
        Self { ctx }
    }

    pub fn space_manager(&self) -> &Arc<SpaceManager> {
        self.ctx.space_manager()
    }

    pub fn auth_manager(&self) -> &Arc<AuthManager> {
        self.ctx.auth_manager()
    }

    pub async fn handle_ping(
        &self,
        req: Request<pb::PingRequest>,
    ) -> Result<Response<pb::PingResponse>, Status> {
        let principal = self
            .auth
            .authenticate_business(&req, ApiPermissions::READ)?;
        let spaces: Vec<String> = self
            .space_mgr
            .list_spaces()
            .map_err(tg_err_to_status)?
            .into_iter()
            .filter(|s| principal.allows_space(&s.space_id))
            .map(|s| s.space_id)
            .collect();
        Ok(Response::new(pb::PingResponse {
            status: "ok".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            engine: self.default_engine.as_str().into(),
            spaces,
            has_postgres: has_postgres_backend(),
            has_redb: has_redb_backend(),
            has_object_store: has_object_store_backend(),
            has_meta_store: self.space_mgr.meta_store().is_some(),
        }))
    }
}
