//! Single-port listener co-hosting `TideGraphService` gRPC, `FlightService`, and `/readyz`.

use crate::flight::TideGraphFlightService;
use crate::grpc::TideGraphServiceServer;
use crate::health::HealthProbeLayer;
use arrow_flight::flight_service_server::FlightServiceServer;
use std::net::SocketAddr;
use std::sync::Arc;
use tg_core::{Error, Result};
use tg_distributed::MAX_FLIGHT_WORKER_MSG_BYTES;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tonic::transport::Server;

/// Handle to a background Arrow Flight server spawned for embedding or integration tests.
pub struct FlightServerHandle {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl FlightServerHandle {
    /// Bound `host:port` socket address (useful when binding `127.0.0.1:0`).
    #[inline]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Gracefully stop the background Flight server thread.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }
}

impl Drop for FlightServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Spawn a non-blocking single-port server co-hosting `TideGraphService` gRPC,
/// `Apache Arrow Flight` (`FlightService` + distributed worker `DoExchange`),
/// and HTTP `/readyz` & `/healthz` readiness probes on `listen_addr` (supports `"127.0.0.1:0"`).
pub fn start_flight_server(
    listen_addr: &str,
    service: TideGraphFlightService,
) -> Result<FlightServerHandle> {
    let std_listener = std::net::TcpListener::bind(listen_addr)?;
    std_listener.set_nonblocking(true)?;
    let local_addr = std_listener.local_addr()?;
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let join_handle = std::thread::spawn(move || {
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
            let engine_name = service.default_engine.as_str().to_string();
            let probe_layer = HealthProbeLayer {
                engine_name,
                space_mgr: Arc::clone(service.space_manager()),
                auth: Arc::clone(service.auth_manager()),
                worker_state: Arc::clone(service.worker_state()),
                flight_counters: Arc::clone(&service.flight_counters),
            };
            let space_mgr_idle = Arc::clone(service.space_manager());
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(std::time::Duration::from_secs(30));
                ticker.tick().await;
                loop {
                    ticker.tick().await;
                    let _ = space_mgr_idle.evict_idle_spaces();
                }
            });

            let grpc_svc = TideGraphServiceServer::new(service.grpc_service())
                .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
            let flight_svc = FlightServiceServer::new(service)
                .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
            let server_fut = Server::builder()
                .tcp_nodelay(true)
                .accept_http1(true)
                .layer(probe_layer)
                .add_service(grpc_svc)
                .add_service(flight_svc)
                .serve_with_incoming(incoming);
            tokio::select! {
                _ = server_fut => {}
                _ = shutdown_rx => {}
            }
        });
    });

    Ok(FlightServerHandle {
        addr: local_addr,
        shutdown_tx: Some(shutdown_tx),
        join_handle: Some(join_handle),
    })
}

/// Serve co-hosted `TideGraphService` gRPC + `Apache Arrow Flight` + `/readyz` blocking until terminated.
pub fn serve_flight_blocking(listen_addr: &str, service: TideGraphFlightService) -> Result<()> {
    let std_listener = std::net::TcpListener::bind(listen_addr)?;
    std_listener.set_nonblocking(true)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| Error::Io(std::io::Error::other(format!("tokio runtime error: {}", e))))?;

    rt.block_on(async move {
        let listener = TcpListener::from_std(std_listener)?;
        let incoming = futures_util::stream::unfold(listener, |l| async move {
            let res = l.accept().await.map(|(stream, _)| {
                let _ = stream.set_nodelay(true);
                stream
            });
            Some((res, l))
        });
        let engine_name = service.default_engine.as_str().to_string();
        let probe_layer = HealthProbeLayer {
            engine_name,
            space_mgr: Arc::clone(service.space_manager()),
            auth: Arc::clone(service.auth_manager()),
            worker_state: Arc::clone(service.worker_state()),
            flight_counters: Arc::clone(&service.flight_counters),
        };
        let space_mgr_idle = Arc::clone(service.space_manager());
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_secs(30));
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let _ = space_mgr_idle.evict_idle_spaces();
            }
        });

        let grpc_svc = TideGraphServiceServer::new(service.grpc_service())
            .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
            .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
        let flight_svc = FlightServiceServer::new(service)
            .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
            .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
        Server::builder()
            .tcp_nodelay(true)
            .accept_http1(true)
            .layer(probe_layer)
            .add_service(grpc_svc)
            .add_service(flight_svc)
            .serve_with_incoming_shutdown(incoming, shutdown_signal())
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("Flight gRPC error: {}", e))))
    })
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        match sigterm.as_mut() {
            Some(term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            None => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
