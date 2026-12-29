//! End-to-end verification of `tidegraphd` multi-tier scoped API tokens, independent cluster
//! `Join Token` plane separation, filesystem path sandbox & SSRF guards, byte-budgeted LRU `mmap`
//! hibernation, collision-free snapshot recovery across restarts, string-key Flight queries, and
//! Prometheus `/metrics` exposition.

#![cfg(feature = "flight")]
#![allow(clippy::result_large_err, unused_imports)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use arrow_array::{Float32Array, UInt32Array};
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{Criteria, Ticket};
use futures_util::TryStreamExt;
use tonic::client::Grpc;
use tonic::codec::ProstCodec;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Status};

use tg_core::{CsrGraph, LocalMetaStore, SpaceManager};
use tg_distributed::{ClusterOptions, connect_cluster_with_options};
use tg_runtime::{Engine, has_redb_backend};
use tg_server::auth::{
    AuthConfig, AuthManager, generate_join_token, is_loopback_listen_addr, parse_byte_budget,
};
use tg_server::flight_service::{TideGraphFlightService, start_flight_server};
use tg_server::grpc_service::pb::{
    ApplyDeltaRequest, CompactSpaceRequest, CompactSpaceResponse, CreateTokenRequest,
    CreateTokenResponse, DeltaEdge, GetSpaceRequest, ListSpacesRequest, ListSpacesResponse,
    MountSpaceRequest, PingRequest, PingResponse, RevokeTokenRequest, RevokeTokenResponse,
    SpaceInfo, UnmountSpaceRequest, UnmountSpaceResponse,
};

mod auth;
mod retry;
mod worker;

pub(crate) type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TempTestDir {
    pub(crate) path: PathBuf,
}

impl TempTestDir {
    pub(crate) fn new(prefix: &str) -> std::result::Result<Self, std::io::Error> {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tidegraph_sec_test_{}_{}_{}",
            prefix,
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub(crate) fn authed_req<T>(
    msg: T,
    token: Option<&str>,
) -> std::result::Result<Request<T>, Status> {
    let mut req = Request::new(msg);
    if let Some(tok) = token {
        let val = MetadataValue::try_from(format!("Bearer {}", tok))
            .map_err(|_| Status::invalid_argument("invalid bearer header"))?;
        req.metadata_mut().insert("authorization", val);
    }
    Ok(req)
}

pub(crate) async fn unary_rpc<Req, Resp>(
    channel: &Channel,
    method: &'static str,
    msg: Req,
    token: Option<&str>,
) -> std::result::Result<Resp, Status>
where
    Req: prost::Message + 'static,
    Resp: prost::Message + Default + 'static,
{
    let mut grpc = Grpc::new(channel.clone());
    grpc.ready()
        .await
        .map_err(|e| Status::unavailable(format!("channel not ready: {}", e)))?;
    let req = authed_req(msg, token)?;
    let path_str = format!("/tidegraph.v1.TideGraphService/{}", method);
    let path: http::uri::PathAndQuery = path_str
        .parse()
        .map_err(|_| Status::internal("invalid RPC path"))?;
    let resp = grpc.unary(req, path, ProstCodec::default()).await?;
    Ok(resp.into_inner())
}

pub(crate) fn http_get_raw(
    addr: std::net::SocketAddr,
    path: &str,
) -> std::result::Result<String, String> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
        .map_err(|e| format!("connect failed: {}", e))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .map_err(|e| e.to_string())?;
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        path, addr
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut out = String::new();
    stream.read_to_string(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

/// The harness owns the loopback database and supplies a short-lived DSN.
#[cfg(feature = "postgres")]
#[test]
#[ignore = "run scripts/test_pg_import.py --server with local PostgreSQL binaries"]
fn postgres_mount_modes() -> TestResult {
    let dsn = std::env::var("TG_EPHEMERAL_PG_DSN")?;
    let tmp = TempTestDir::new("pg_mount")?;
    let master = "local-test-token";
    let auth = AuthManager::new(
        AuthConfig {
            master_token: Some(master.to_owned()),
            ..Default::default()
        },
        None,
    )?;
    let svc = TideGraphFlightService::with_production_config(
        Engine::Cpu,
        None,
        auth,
        None,
        tmp.path.clone(),
        16,
        None,
        1_800_000,
    );
    let mut server = start_flight_server("127.0.0.1:0", svc)?;
    let addr = server.addr();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = rt.block_on(async {
        let channel = Endpoint::from_shared(format!("http://{addr}"))?
            .connect()
            .await?;
        for (mode, disk) in [("", false), ("full", false), ("lazy", true)] {
            let info: SpaceInfo = unary_rpc(
                &channel,
                "MountSpace",
                MountSpaceRequest {
                    space_id: format!("pg_{mode}"),
                    format: "pg".into(),
                    dsn: dsn.clone(),
                    query: "SELECT 0::int, 1::int, 2::real, 3::bigint".into(),
                    directed: true,
                    direct_node_ids: true,
                    num_nodes_hint: 3,
                    chunk_nodes: 2,
                    mode: mode.into(),
                    ..Default::default()
                },
                Some(master),
            )
            .await?;
            assert_eq!(
                (
                    info.num_nodes,
                    info.num_edges,
                    info.disk_scanned,
                    info.has_pg_sync
                ),
                (3, 1, disk, false)
            );
        }
        Ok::<(), Box<dyn std::error::Error>>(())
    });
    server.shutdown();
    result
}
