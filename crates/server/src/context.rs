//! Shared multi-tenant state (`ServerContext`) and RPC drop-cancellation guard (`CancelOnDrop`).
#![allow(clippy::result_large_err)]

use crate::auth::AuthManager;
use crate::error::tg_err_to_status;
use crate::flight::worker_metrics::FlightCounters;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tg_core::{CancellationToken, Error, LocalMetaStore, Result, SpaceManager};
use tg_distributed::{WorkerState, WorkerStorage};
use tg_runtime::{Engine, Graph};
use tokio::sync::Mutex as AsyncMutex;
use tonic::Status;

/// Dropping an RPC future must also signal any detached blocking worker.
pub(crate) struct CancelOnDrop(pub(crate) CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Shared state co-hosted across [`crate::flight::TideGraphFlightService`],
/// [`crate::grpc::TideGraphGrpcService`], and HTTP readiness/metrics probes.
#[derive(Clone)]
pub struct ServerContext {
    pub(crate) space_mgr: Arc<SpaceManager>,
    pub(crate) worker_state: Arc<WorkerState>,
    pub(crate) flight_counters: Arc<FlightCounters>,
    pub(crate) meta_store: Option<LocalMetaStore>,
    pub(crate) default_engine: Engine,
    pub(crate) auth: Arc<AuthManager>,
    pub(crate) pipeline_locks: Arc<Mutex<BTreeMap<String, Arc<AsyncMutex<()>>>>>,
}

impl ServerContext {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth: Arc<AuthManager>,
        worker_join_token: Option<String>,
        cache_dir: PathBuf,
        max_resident_spaces: usize,
        max_resident_bytes: Option<usize>,
        idle_ttl_ms: i64,
    ) -> Self {
        tg_runtime::global_registry();
        let space_mgr = Arc::new(SpaceManager::with_memory_budget(
            cache_dir,
            meta_store.clone(),
            max_resident_spaces,
            max_resident_bytes,
            idle_ttl_ms,
        ));
        Self::from_space_manager(
            space_mgr,
            default_engine,
            meta_store,
            auth,
            worker_join_token,
        )
    }

    pub(crate) fn from_space_manager(
        space_mgr: Arc<SpaceManager>,
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth: Arc<AuthManager>,
        worker_join_token: Option<String>,
    ) -> Self {
        tg_runtime::global_registry();
        let worker_state = Arc::new(WorkerState::new(
            default_engine.clone(),
            worker_join_token.filter(|s| !s.is_empty()),
        ));
        Self {
            space_mgr,
            worker_state,
            flight_counters: Arc::default(),
            meta_store,
            default_engine,
            auth,
            pipeline_locks: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    pub(crate) fn set_worker_storage(&mut self, storage: WorkerStorage) -> Result<()> {
        Arc::get_mut(&mut self.worker_state)
            .ok_or_else(|| Error::Internal("worker already shared".into()))?
            .set_storage(storage);
        Ok(())
    }

    pub fn space_manager(&self) -> &Arc<SpaceManager> {
        &self.space_mgr
    }

    pub fn auth_manager(&self) -> &Arc<AuthManager> {
        &self.auth
    }

    pub fn worker_state(&self) -> &Arc<WorkerState> {
        &self.worker_state
    }

    /// Pre-register an in-memory or disk-scanned [`Graph`] directly in [`SpaceManager`].
    pub fn insert_graph(&self, name: impl Into<String>, graph: Graph) -> Result<()> {
        let key = name.into();
        if let Some(catalog) = graph.as_disk_catalog_arc() {
            let _ = self.space_mgr.mount_disk_catalog(&key, catalog, 0)?;
        } else {
            let csr = graph.as_csr()?;
            let _ = self
                .space_mgr
                .mount_space(&key, csr.clone(), 0, None, None)?;
        }
        Ok(())
    }

    pub(crate) fn resolve_ticket_engine(
        &self,
        raw: Option<&str>,
    ) -> std::result::Result<Engine, Status> {
        match raw {
            Some(s) if !s.trim().is_empty() => Engine::parse_str(s).map_err(tg_err_to_status),
            _ => Ok(self.default_engine.clone()),
        }
    }

    pub(crate) fn query_snapshot(
        &self,
        space: &str,
        min_required_seq: i64,
        require_compacted: bool,
    ) -> std::result::Result<(Graph, i64), Status> {
        if self.space_mgr.space_info(space).is_err() {
            return Err(Status::not_found(format!(
                "space '{}' is not mounted",
                space
            )));
        }

        let (graph, applied_seq) = if let Some((catalog, applied_seq)) = self
            .space_mgr
            .get_disk_catalog(space)
            .map_err(tg_err_to_status)?
        {
            if min_required_seq > 0 && applied_seq < min_required_seq {
                return Err(Status::failed_precondition(format!(
                    "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                    space, applied_seq, min_required_seq
                )));
            }
            (Graph::from_catalog_arc(catalog), applied_seq)
        } else {
            let snap = self
                .space_mgr
                .load_snapshot_at_least(space, min_required_seq)
                .map_err(tg_err_to_status)?;
            if require_compacted
                && (!snap.segments.is_empty()
                    || snap.node_names_override.is_some()
                    || snap.base.num_nodes != snap.effective_num_nodes)
            {
                return Err(Status::failed_precondition(
                    "compact pending updates before binding statistics inputs",
                ));
            }
            let csr_arc = snap.materialize_csr_arc().map_err(tg_err_to_status)?;
            (Graph::from_csr_arc(csr_arc), snap.applied_seq)
        };
        Ok((graph, applied_seq))
    }

    pub(crate) fn space_pipeline_mutex(
        &self,
        space_id: &str,
    ) -> std::result::Result<Arc<AsyncMutex<()>>, Status> {
        let mut guard = self
            .pipeline_locks
            .lock()
            .map_err(|_| Status::internal("pipeline lock table poisoned"))?;
        Ok(Arc::clone(
            guard
                .entry(space_id.trim().to_string())
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        ))
    }
}
