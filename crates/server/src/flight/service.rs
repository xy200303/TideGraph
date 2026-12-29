//! `TideGraphFlightService` facade over `ServerContext` and `FlightService` trait implementation.
#![allow(clippy::result_large_err)]

use crate::auth::AuthManager;
use crate::context::ServerContext;
use crate::grpc::TideGraphGrpcService;
use arrow_flight::flight_service_server::FlightService;
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo,
    HandshakeRequest, HandshakeResponse, PollInfo, PutResult, Result as FlightActionResult,
    SchemaResult, Ticket,
};
use futures_core::Stream;
use std::ops::Deref;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use tg_core::{LocalMetaStore, Result, SpaceManager};
use tg_distributed::{WorkerState, WorkerStorage};
use tg_runtime::{Engine, Graph};
use tonic::{Request, Response, Status, Streaming};

/// One business Flight exchange for N labels and R=K*(K+1)/2 group pairs.
/// One snapshot lookup precedes fitting. No partition boundary traffic.
pub const TRAFFIC_MODEL_SBM: tg_distributed::TrafficModel = tg_distributed::TrafficModel {
    topology: "flight-client-server-sbm",
    messages_per_round: "one DoGet and one DoExchange, O(1 + input pages + output pages) frames",
    bytes_complexity: "8*N input + 40*R result bytes plus validity bits, padding, IPC and command headers",
};

/// One direct client-to-server upload. Mirrors are built on the server.
/// The client sends logical edge identities only. No worker broadcast.
pub const TRAFFIC_MODEL_EDGE_EDITS: tg_distributed::TrafficModel = tg_distributed::TrafficModel {
    topology: "flight-client-server-edge-edits",
    messages_per_round: "one DoAction, one DoPut, O(1 + input pages) Flight messages",
    bytes_complexity: "16*N logical edge identity bytes plus validity bits, IPC framing, command and two constant-size receipts",
};

pub(crate) type BoxFlightStream<T> =
    Pin<Box<dyn Stream<Item = std::result::Result<T, Status>> + Send>>;

#[derive(Clone)]
pub struct TideGraphFlightService {
    pub(crate) ctx: ServerContext,
}

impl Deref for TideGraphFlightService {
    type Target = ServerContext;
    fn deref(&self) -> &Self::Target {
        &self.ctx
    }
}

impl TideGraphFlightService {
    pub fn new(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth_token: Option<String>,
    ) -> Self {
        let default_cache = std::env::temp_dir().join("tidegraphd_spaces");
        Self::with_space_config(
            default_engine,
            meta_store,
            auth_token,
            default_cache,
            128,
            1_800_000,
        )
    }

    /// Create a unified service instance with explicit [`SpaceManager`] hibernation configuration.
    pub fn with_space_config(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth_token: Option<String>,
        cache_dir: PathBuf,
        max_resident_spaces: usize,
        idle_ttl_ms: i64,
    ) -> Self {
        let clean_token = auth_token.filter(|s| !s.is_empty());
        let auth = AuthManager::from_optional_token(clean_token.clone(), meta_store.clone());
        Self::with_production_config(
            default_engine,
            meta_store,
            auth,
            clean_token,
            cache_dir,
            max_resident_spaces,
            None,
            idle_ttl_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_production_config(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth: Arc<AuthManager>,
        worker_join_token: Option<String>,
        cache_dir: PathBuf,
        max_resident_spaces: usize,
        max_resident_bytes: Option<usize>,
        idle_ttl_ms: i64,
    ) -> Self {
        Self {
            ctx: ServerContext::new(
                default_engine,
                meta_store,
                auth,
                worker_join_token,
                cache_dir,
                max_resident_spaces,
                max_resident_bytes,
                idle_ttl_ms,
            ),
        }
    }

    pub fn with_worker_storage(mut self, storage: WorkerStorage) -> Result<Self> {
        self.ctx.set_worker_storage(storage)?;
        Ok(self)
    }

    pub fn space_manager(&self) -> &Arc<SpaceManager> {
        self.ctx.space_manager()
    }

    pub fn auth_manager(&self) -> &Arc<AuthManager> {
        self.ctx.auth_manager()
    }

    pub fn worker_state(&self) -> &Arc<WorkerState> {
        self.ctx.worker_state()
    }

    pub fn grpc_service(&self) -> TideGraphGrpcService {
        TideGraphGrpcService::from_context(self.ctx.clone())
    }

    pub fn insert_graph(&self, name: impl Into<String>, graph: Graph) -> Result<()> {
        self.ctx.insert_graph(name, graph)
    }
}

#[tonic::async_trait]
impl FlightService for TideGraphFlightService {
    type HandshakeStream = BoxFlightStream<HandshakeResponse>;
    type ListFlightsStream = BoxFlightStream<FlightInfo>;
    type DoGetStream = BoxFlightStream<FlightData>;
    type DoPutStream = BoxFlightStream<PutResult>;
    type DoActionStream = BoxFlightStream<FlightActionResult>;
    type ListActionsStream = BoxFlightStream<ActionType>;
    type DoExchangeStream = BoxFlightStream<FlightData>;

    async fn handshake(
        &self,
        request: Request<Streaming<HandshakeRequest>>,
    ) -> std::result::Result<Response<Self::HandshakeStream>, Status> {
        self.handle_handshake(request).await
    }

    async fn list_flights(
        &self,
        request: Request<Criteria>,
    ) -> std::result::Result<Response<Self::ListFlightsStream>, Status> {
        self.list_flights_impl(request).await
    }

    async fn get_flight_info(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<FlightInfo>, Status> {
        self.get_flight_info_impl(request).await
    }

    async fn poll_flight_info(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<PollInfo>, Status> {
        self.poll_flight_info_impl(request).await
    }

    async fn get_schema(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<SchemaResult>, Status> {
        self.get_schema_impl(request).await
    }

    async fn do_get(
        &self,
        request: Request<Ticket>,
    ) -> std::result::Result<Response<Self::DoGetStream>, Status> {
        self.do_get_impl(request).await
    }

    async fn do_put(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoPutStream>, Status> {
        self.upload(request).await
    }

    async fn do_exchange(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoExchangeStream>, Status> {
        self.handle_do_exchange(request).await
    }

    async fn do_action(
        &self,
        request: Request<Action>,
    ) -> std::result::Result<Response<Self::DoActionStream>, Status> {
        self.handle_do_action(request).await
    }

    async fn list_actions(
        &self,
        request: Request<Empty>,
    ) -> std::result::Result<Response<Self::ListActionsStream>, Status> {
        self.handle_list_actions(request).await
    }
}
