//! Embedded worker service. Both service front ends authenticate the
//! request before passing the stream to the same exchange implementation.
use super::*;

#[cfg(feature = "flight")]
mod client;
#[cfg(not(feature = "flight"))]
mod disabled;
#[cfg(feature = "flight")]
mod exchange;
#[cfg(feature = "flight")]
mod partition;

#[cfg(feature = "flight")]
pub(crate) use client::PeerConnectionPool;
#[cfg(not(feature = "flight"))]
pub(crate) use disabled::PeerConnectionPool;
#[cfg(not(feature = "flight"))]
pub use disabled::WorkerServer;
#[cfg(feature = "flight")]
pub use exchange::worker_exchange;

#[cfg(feature = "flight")]
use std::pin::Pin;
#[cfg(feature = "flight")]
use std::sync::mpsc as std_mpsc;

#[cfg(feature = "flight")]
use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
#[cfg(feature = "flight")]
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo,
    HandshakeRequest, HandshakeResponse, PollInfo, PutResult, Result as FlightActionResult,
    SchemaResult, Ticket,
};
#[cfg(feature = "flight")]
use bytes::Bytes;
#[cfg(feature = "flight")]
use futures_core::Stream;
#[cfg(feature = "flight")]
use tokio::net::TcpListener;
#[cfg(feature = "flight")]
use tokio::sync::oneshot;
#[cfg(feature = "flight")]
use tonic::transport::Server;
#[cfg(feature = "flight")]
use tonic::{Request, Response, Status, Streaming};

#[cfg(feature = "flight")]
type BoxFlightStream<T> = Pin<Box<dyn Stream<Item = std::result::Result<T, Status>> + Send>>;

#[cfg(feature = "flight")]
#[derive(Clone)]
struct WorkerFlightService {
    state: Arc<WorkerState>,
}

#[cfg(feature = "flight")]
impl WorkerFlightService {
    fn check_auth<T>(&self, req: &Request<T>) -> std::result::Result<(), Status> {
        let tok = req
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok());
        if self.state.verify_token(tok) {
            Ok(())
        } else {
            Err(Status::unauthenticated(
                "missing or invalid TideGraph worker join token",
            ))
        }
    }
}

#[cfg(feature = "flight")]
#[tonic::async_trait]
impl FlightService for WorkerFlightService {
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
        self.check_auth(&request)?;
        let mut s = request.into_inner();
        let payload = if let Some(first) = s.message().await? {
            first.payload
        } else {
            Bytes::new()
        };
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(HandshakeResponse {
                protocol_version: 0,
                payload,
            })
        }))))
    }

    async fn list_flights(
        &self,
        request: Request<Criteria>,
    ) -> std::result::Result<Response<Self::ListFlightsStream>, Status> {
        self.check_auth(&request)?;
        Ok(Response::new(Box::pin(futures_util::stream::empty())))
    }

    async fn get_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<FlightInfo>, Status> {
        Err(Status::unimplemented(
            "standalone worker handles DoExchange",
        ))
    }

    async fn poll_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<PollInfo>, Status> {
        Err(Status::unimplemented("poll_flight_info is not used"))
    }

    async fn get_schema(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<SchemaResult>, Status> {
        Err(Status::unimplemented("get_schema is not used"))
    }

    async fn do_get(
        &self,
        _request: Request<Ticket>,
    ) -> std::result::Result<Response<Self::DoGetStream>, Status> {
        Err(Status::unimplemented(
            "standalone worker handles DoExchange",
        ))
    }

    async fn do_put(
        &self,
        _request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoPutStream>, Status> {
        Err(Status::unimplemented(
            "standalone worker handles DoExchange",
        ))
    }

    async fn do_exchange(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoExchangeStream>, Status> {
        self.check_auth(&request)?;
        Ok(Response::new(worker_exchange(
            Arc::clone(&self.state),
            request.into_inner(),
        )))
    }

    async fn do_action(
        &self,
        request: Request<Action>,
    ) -> std::result::Result<Response<Self::DoActionStream>, Status> {
        self.check_auth(&request)?;
        let action = request.into_inner();
        match action.r#type.as_str() {
            "ping" => {
                let body = format!(
                    "{{\"status\":\"ok\",\"version\":\"{}\",\"engine\":\"{}\"}}",
                    env!("CARGO_PKG_VERSION"),
                    self.state.local_engine().as_str()
                );
                let res = FlightActionResult {
                    body: Bytes::from(body.into_bytes()),
                };
                Ok(Response::new(Box::pin(futures_util::stream::once(async {
                    Ok(res)
                }))))
            }
            other => Err(Status::unimplemented(format!(
                "unknown worker Flight action '{}'",
                other
            ))),
        }
    }

    async fn list_actions(
        &self,
        request: Request<Empty>,
    ) -> std::result::Result<Response<Self::ListActionsStream>, Status> {
        self.check_auth(&request)?;
        let actions = vec![Ok(ActionType {
            r#type: "ping".into(),
            description: "Return worker status and active local engine".into(),
        })];
        Ok(Response::new(Box::pin(futures_util::stream::iter(actions))))
    }
}

/// Lightweight single-process Arrow Flight distributed worker server.
#[cfg(feature = "flight")]
pub struct WorkerServer {
    local_addr: SocketAddr,
    state: Arc<WorkerState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "flight")]
impl WorkerServer {
    /// Start a background Arrow Flight worker listening on `bind_addr` (pass `"127.0.0.1:0"` for ephemeral port)
    /// and dispatching node-local computations onto `local_engine`.
    pub fn spawn(bind_addr: &str, local_engine: Engine) -> Result<Self> {
        let env_token = std::env::var("TIDEGRAPH_JOIN_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self::spawn_with_token(bind_addr, local_engine, env_token)
    }

    /// Start a background Arrow Flight worker with an explicit optional shared-secret token.
    pub fn spawn_with_token(
        bind_addr: &str,
        local_engine: Engine,
        auth_token: Option<String>,
    ) -> Result<Self> {
        Self::spawn_with_storage(
            bind_addr,
            local_engine,
            auth_token,
            WorkerStorage::from_env(None)?,
        )
    }

    /// Mounting requires an explicit capability even when the same host
    /// happens to have an identical absolute directory.
    pub fn spawn_with_storage(
        bind_addr: &str,
        local_engine: Engine,
        auth_token: Option<String>,
        storage: WorkerStorage,
    ) -> Result<Self> {
        let std_listener = std::net::TcpListener::bind(normalize_peer_addr(bind_addr)?)?;
        std_listener.set_nonblocking(true)?;
        let local_addr = std_listener.local_addr()?;
        let state = Arc::new(WorkerState::new(local_engine, auth_token).with_storage(storage));
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let state_clone = Arc::clone(&state);
        let handle = std::thread::spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
            else {
                return;
            };
            rt.block_on(async move {
                let Ok(listener) = TcpListener::from_std(std_listener) else {
                    return;
                };
                let incoming = futures_util::stream::unfold(listener, |l| async move {
                    let res = l.accept().await.map(|(stream, _)| {
                        let _ = stream.set_nodelay(true);
                        stream
                    });
                    Some((res, l))
                });
                let svc = FlightServiceServer::new(WorkerFlightService { state: state_clone })
                    .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                    .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
                let server_fut = Server::builder()
                    .tcp_nodelay(true)
                    .add_service(svc)
                    .serve_with_incoming(incoming);
                tokio::select! {
                    _ = server_fut => {}
                    _ = shutdown_rx => {}
                }
            });
        });

        crate::ops::rank::PeerSet::listen(local_addr, true);
        Ok(Self {
            local_addr,
            state,
            shutdown_tx: Some(shutdown_tx),
            accept_thread: Some(handle),
        })
    }

    /// Run a foreground blocking Arrow Flight worker daemon until interrupted.
    pub fn serve_blocking(bind_addr: &str, local_engine: Engine) -> Result<()> {
        let env_token = std::env::var("TIDEGRAPH_JOIN_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self::serve_blocking_with_token(bind_addr, local_engine, env_token)
    }

    /// Run a foreground blocking Arrow Flight worker daemon with an explicit optional token.
    pub fn serve_blocking_with_token(
        bind_addr: &str,
        local_engine: Engine,
        auth_token: Option<String>,
    ) -> Result<()> {
        let mut srv = Self::spawn_with_token(bind_addr, local_engine, auth_token)?;
        println!(
            "tidegraphd Flight worker listening on {} (local_engine={}, auth={})",
            srv.local_addr,
            srv.state.local_engine().as_str(),
            if srv.state.has_auth_token() {
                "token"
            } else {
                "open"
            }
        );
        if let Some(handle) = srv.accept_thread.take() {
            let _ = handle.join();
        }
        Ok(())
    }

    /// Bound TCP [`SocketAddr`] of this Arrow Flight worker.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Snapshot cumulative bytes and messages handled by this worker process.
    pub fn stats(&self) -> TransportStats {
        self.state.stats()
    }

    /// Worker-local candidate reads and spills, independent of Flight traffic.
    pub fn top_k_io(&self) -> tg_core::workspace::BlockIo {
        self.state.top_k_io()
    }

    pub fn mount_stats(&self) -> super::MountStats {
        self.state.mount_stats()
    }

    pub fn installed_partitions(&self) -> Result<usize> {
        self.state.installed_partitions()
    }

    /// Gracefully stop the Arrow Flight listener loop.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            crate::ops::rank::PeerSet::listen(self.local_addr, false);
            let _ = tx.send(());
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(feature = "flight")]
impl Drop for WorkerServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}
