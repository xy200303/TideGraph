//! End-to-end verification of `tidegraphd` multi-tier scoped API tokens, independent cluster
//! `Join Token` plane separation, filesystem path sandbox & SSRF guards, byte-budgeted LRU `mmap`
//! hibernation, collision-free snapshot recovery across restarts, string-key Flight queries, and
//! Prometheus `/metrics` exposition.

#![cfg(feature = "flight")]
#![allow(clippy::result_large_err)]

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

#[path = "security_and_stability/worker.rs"]
mod worker;

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> std::result::Result<Self, std::io::Error> {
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

fn authed_req<T>(msg: T, token: Option<&str>) -> std::result::Result<Request<T>, Status> {
    let mut req = Request::new(msg);
    if let Some(tok) = token {
        let val = MetadataValue::try_from(format!("Bearer {}", tok))
            .map_err(|_| Status::invalid_argument("invalid bearer header"))?;
        req.metadata_mut().insert("authorization", val);
    }
    Ok(req)
}

async fn unary_rpc<Req, Resp>(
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

fn http_get_raw(addr: std::net::SocketAddr, path: &str) -> std::result::Result<String, String> {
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

#[test]
fn test_auth_scoped_tokens_tenant_isolation_and_join_token_separation() -> TestResult {
    let tmp = TempTestDir::new("auth_isolation")?;
    let cache_dir = tmp.path.join("cache");
    let sandbox_dir = tmp.path.join("sandbox");
    std::fs::create_dir_all(&cache_dir)?;
    std::fs::create_dir_all(&sandbox_dir)?;

    let meta_path = tmp.path.join("meta.redb");
    let meta_store = if has_redb_backend() {
        Some(LocalMetaStore::open(&meta_path)?)
    } else {
        None
    };

    let master_token = "tg_master_root_secret_2026".to_string();
    let readonly_token = "tg_static_readonly_2026".to_string();
    let join_token = generate_join_token()?;
    assert!(join_token.starts_with("tgj_"));
    assert_eq!(join_token.len(), 52);

    let auth = AuthManager::new(
        AuthConfig {
            master_token: Some(master_token.clone()),
            readonly_token: Some(readonly_token.clone()),
            join_token: Some(join_token.clone()),
            data_sandbox_dir: Some(sandbox_dir.clone()),
            block_ssrf_metadata: true,
        },
        meta_store.clone(),
    )?;

    let svc = TideGraphFlightService::with_production_config(
        Engine::Cpu,
        meta_store.clone(),
        Arc::clone(&auth),
        Some(join_token.clone()),
        cache_dir,
        32,
        None,
        1_800_000,
    );
    let mut server = start_flight_server("127.0.0.1:0", svc)?;
    let addr = server.addr();

    // 1. Distributed worker plane (`DoExchange`):
    //    - Succeeds with `TIDEGRAPH_JOIN_TOKEN` (`tgj_...`)
    //    - Rejects Master Token (`TIDEGRAPH_TOKEN`) so stolen API credentials cannot inject superstep frames
    let ok_cluster = connect_cluster_with_options(ClusterOptions {
        peers: vec![addr.to_string()],
        name: Some("test_join_ok".into()),
        auth_token: Some(join_token.clone()),
        checkpoint_dir: None,
        shared_root: None,
        checkpoint_interval: 10,
    })?;
    ok_cluster.ping_all()?;

    let master_on_worker = connect_cluster_with_options(ClusterOptions {
        peers: vec![addr.to_string()],
        name: Some("test_master_rejected_on_worker".into()),
        auth_token: Some(master_token.clone()),
        checkpoint_dir: None,
        shared_root: None,
        checkpoint_interval: 10,
    })
    .and_then(|c| c.ping_all());
    assert!(
        master_on_worker.is_err(),
        "Master business token must not authenticate on internal worker DoExchange"
    );

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    let issued_writer_token: String = rt.block_on(async {
        let channel = Endpoint::from_shared(format!("http://{}", addr))?
            .connect()
            .await?;

        // 2. Unauthenticated call must fail with `Unauthenticated`:
        let unauth_ping =
            unary_rpc::<_, PingResponse>(&channel, "Ping", PingRequest {}, None).await;
        assert_eq!(
            unauth_ping.err().map(|s| s.code()),
            Some(Code::Unauthenticated)
        );

        // 3. `Join Token` (`tgj_...`) must be rejected with `PermissionDenied` on business/admin RPCs:
        let join_on_biz = unary_rpc::<_, PingResponse>(
            &channel,
            "Ping",
            PingRequest {},
            Some(join_token.as_str()),
        )
        .await;
        assert_eq!(
            join_on_biz.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        // 4. Master token mounts spaces for two distinct tenants (`tenant_a:cmdb` and `tenant_b:billing`):
        let sp_a: SpaceInfo = unary_rpc(
            &channel,
            "MountSpace",
            MountSpaceRequest {
                space_id: "tenant_a:cmdb".into(),
                format: "edges".into(),
                directed: true,
                applied_seq: 10,
                inline_edges: vec![
                    DeltaEdge {
                        src_key: "svc:gateway".into(),
                        dst_key: "svc:payment".into(),
                        weight: 2.0,
                        edge_seq_id: 10,
                        ..Default::default()
                    },
                    DeltaEdge {
                        src_key: "svc:payment".into(),
                        dst_key: "db:ledger".into(),
                        weight: 3.0,
                        edge_seq_id: 10,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await?;
        assert_eq!(sp_a.num_nodes, 3);
        assert!(sp_a.resident_bytes > 0);

        let sp_b: SpaceInfo = unary_rpc(
            &channel,
            "MountSpace",
            MountSpaceRequest {
                space_id: "tenant_b:billing".into(),
                format: "edges".into(),
                directed: true,
                applied_seq: 5,
                inline_edges: vec![DeltaEdge {
                    src_key: "acct:1".into(),
                    dst_key: "acct:2".into(),
                    weight: 1.0,
                    edge_seq_id: 5,
                    ..Default::default()
                }],
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await?;
        assert_eq!(sp_b.num_nodes, 2);

        // 5. Mint scoped `read` and `write` sub-tokens for `tenant_a`:
        let read_tok: CreateTokenResponse = unary_rpc(
            &channel,
            "CreateToken",
            CreateTokenRequest {
                name: "tenant-a-reader".into(),
                role: "read".into(),
                space_patterns: vec!["tenant_a:*".into()],
                ttl_sec: 0,
            },
            Some(master_token.as_str()),
        )
        .await?;
        assert!(read_tok.token.starts_with("tg_"));
        let read_tok_info = read_tok.info.ok_or("missing TokenInfoProto")?;

        let write_tok: CreateTokenResponse = unary_rpc(
            &channel,
            "CreateToken",
            CreateTokenRequest {
                name: "tenant-a-writer".into(),
                role: "write".into(),
                // Trailing ':' must normalize to 'tenant_a:*' automatically:
                space_patterns: vec!["tenant_a:".into()],
                ttl_sec: 0,
            },
            Some(master_token.as_str()),
        )
        .await?;

        // 6. Multi-tenant isolation checks on `tenant_a` read token:
        //    - `Ping`, `ListSpaces`, and Flight `ListFlights` only expose `tenant_a:cmdb`
        let ping_a: PingResponse = unary_rpc(
            &channel,
            "Ping",
            PingRequest {},
            Some(read_tok.token.as_str()),
        )
        .await?;
        assert_eq!(ping_a.spaces, vec!["tenant_a:cmdb".to_string()]);

        let list_a: ListSpacesResponse = unary_rpc(
            &channel,
            "ListSpaces",
            ListSpacesRequest {},
            Some(read_tok.token.as_str()),
        )
        .await?;
        assert_eq!(list_a.spaces.len(), 1);
        assert_eq!(list_a.spaces[0].space_id, "tenant_a:cmdb");

        let mut flight_cl = FlightServiceClient::new(channel.clone());
        let flights_a: Vec<_> = flight_cl
            .list_flights(authed_req(
                Criteria {
                    expression: Vec::new().into(),
                },
                Some(read_tok.token.as_str()),
            )?)
            .await?
            .into_inner()
            .try_collect()
            .await?;
        assert_eq!(flights_a.len(), 1);

        //    - Cross-tenant `GetSpace("tenant_b:billing")` is `PermissionDenied`:
        let cross_get = unary_rpc::<_, SpaceInfo>(
            &channel,
            "GetSpace",
            GetSpaceRequest {
                space_id: "tenant_b:billing".into(),
                min_required_seq: 0,
            },
            Some(read_tok.token.as_str()),
        )
        .await;
        assert_eq!(
            cross_get.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        //    - Ergonomic string-key Flight `DoGet` (`seed_keys` & `source_key`) works on `tenant_a:cmdb`:
        let ppr_ticket = serde_json::to_vec(&serde_json::json!({
            "graph": "tenant_a:cmdb",
            "op": "ppr",
            "seed_keys": ["svc:gateway"],
            "only_nonzero": true
        }))?;
        let ppr_stream = flight_cl
            .do_get(authed_req(
                Ticket::new(ppr_ticket),
                Some(read_tok.token.as_str()),
            )?)
            .await?
            .into_inner();
        let mut saw_rows = 0_usize;
        let mut reader = arrow_flight::decode::FlightRecordBatchStream::new_from_flight_data(
            futures_util::StreamExt::map(ppr_stream, |r| {
                r.map_err(arrow_flight::error::FlightError::Tonic)
            }),
        );
        while let Some(batch) = reader.try_next().await? {
            let _ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or("expected UInt32 node_id")?;
            let _scores = batch
                .column(1)
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or("expected Float32 score")?;
            saw_rows += batch.num_rows();
        }
        assert_eq!(saw_rows, 3);

        //    - `read` token cannot `ApplyDelta` or `CreateToken`:
        let read_write_attempt = unary_rpc::<_, SpaceInfo>(
            &channel,
            "ApplyDelta",
            ApplyDeltaRequest {
                space_id: "tenant_a:cmdb".into(),
                seq_id: 11,
                ..Default::default()
            },
            Some(read_tok.token.as_str()),
        )
        .await;
        assert_eq!(
            read_write_attempt.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        let escalate_attempt = unary_rpc::<_, CreateTokenResponse>(
            &channel,
            "CreateToken",
            CreateTokenRequest {
                name: "escalate".into(),
                role: "admin".into(),
                ..Default::default()
            },
            Some(read_tok.token.as_str()),
        )
        .await;
        assert_eq!(
            escalate_attempt.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        // 7. `write` token can `ApplyDelta` on `tenant_a:cmdb`, cannot `UnmountSpace` (`admin` required),
        //    and cannot `ApplyDelta` on `tenant_b:billing`:
        let mutated: SpaceInfo = unary_rpc(
            &channel,
            "ApplyDelta",
            ApplyDeltaRequest {
                space_id: "tenant_a:cmdb".into(),
                seq_id: 11,
                upserts: vec![DeltaEdge {
                    src_key: "db:ledger".into(),
                    dst_key: "cache:redis".into(),
                    weight: 1.5,
                    edge_seq_id: 11,
                    ..Default::default()
                }],
                ..Default::default()
            },
            Some(write_tok.token.as_str()),
        )
        .await?;
        assert_eq!(mutated.num_nodes, 4);
        assert_eq!(mutated.applied_seq, 11);

        let writer_unmount = unary_rpc::<_, UnmountSpaceResponse>(
            &channel,
            "UnmountSpace",
            UnmountSpaceRequest {
                space_id: "tenant_a:cmdb".into(),
            },
            Some(write_tok.token.as_str()),
        )
        .await;
        assert_eq!(
            writer_unmount.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        // 8. Static `TIDEGRAPH_READONLY_TOKEN` can read globally, cannot mutate:
        let ro_list: ListSpacesResponse = unary_rpc(
            &channel,
            "ListSpaces",
            ListSpacesRequest {},
            Some(readonly_token.as_str()),
        )
        .await?;
        assert_eq!(ro_list.spaces.len(), 2);

        let ro_mutate = unary_rpc::<_, SpaceInfo>(
            &channel,
            "ApplyDelta",
            ApplyDeltaRequest {
                space_id: "tenant_a:cmdb".into(),
                seq_id: 12,
                ..Default::default()
            },
            Some(readonly_token.as_str()),
        )
        .await;
        assert_eq!(
            ro_mutate.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        // 9. Instant online revocation:
        let rev: RevokeTokenResponse = unary_rpc(
            &channel,
            "RevokeToken",
            RevokeTokenRequest {
                token_id: read_tok_info.id.clone(),
            },
            Some(master_token.as_str()),
        )
        .await?;
        assert!(rev.revoked);

        let after_revoke = unary_rpc::<_, PingResponse>(
            &channel,
            "Ping",
            PingRequest {},
            Some(read_tok.token.as_str()),
        )
        .await;
        assert_eq!(
            after_revoke.err().map(|s| s.code()),
            Some(Code::Unauthenticated)
        );

        Ok::<String, Box<dyn std::error::Error>>(write_tok.token)
    })?;

    // 10. Scoped business token must also be rejected on internal worker `DoExchange`:
    let biz_on_worker = connect_cluster_with_options(ClusterOptions {
        peers: vec![addr.to_string()],
        name: Some("test_biz_rejected_on_worker".into()),
        auth_token: Some(issued_writer_token.clone()),
        checkpoint_dir: None,
        shared_root: None,
        checkpoint_interval: 10,
    })
    .and_then(|c| c.ping_all());
    assert!(
        biz_on_worker.is_err(),
        "Scoped business tg_... token must be rejected on internal worker DoExchange"
    );

    // 11. Check HTTP `/readyz` and Prometheus `/metrics` on the exact same port:
    let ready_http = http_get_raw(addr, "/readyz")?;
    assert!(ready_http.contains("HTTP/1.1 200"));
    assert!(ready_http.contains("\"auth\":\"scoped-bearer+join-token\""));

    let metrics_http = http_get_raw(addr, "/metrics")?;
    assert!(metrics_http.contains("HTTP/1.1 200"));
    assert!(metrics_http.contains("tidegraph_resident_memory_bytes "));
    for name in ["inflight", "peak", "limit"] {
        let prefix = format!("tidegraph_worker_flight_{name}_bytes ");
        assert!(metrics_http.lines().any(|line| {
            line.strip_prefix(&prefix)
                .is_some_and(|value| value.parse::<usize>().is_ok())
        }));
    }
    for resource in ["host", "scratch"] {
        for field in ["reserved", "peak", "limit", "usable_limit"] {
            let prefix = format!("tidegraph_worker_{resource}_{field}_bytes ");
            let mut samples = metrics_http
                .lines()
                .filter_map(|line| line.strip_prefix(&prefix));
            assert!(
                samples
                    .next()
                    .is_some_and(|value| value.parse::<i128>().is_ok())
            );
            assert!(samples.next().is_none());
        }
    }
    for field in [
        "hits",
        "evictions",
        "reads",
        "writes",
        "read_bytes",
        "written_bytes",
    ] {
        let sample = format!("tidegraph_worker_top_k_candidate_{field}_total 0");
        assert!(metrics_http.lines().any(|line| line == sample));
    }
    assert!(metrics_http.contains("tidegraph_worker_installed_partitions 0"));
    assert!(metrics_http.contains("tidegraph_worker_mount_object_gets_total 0"));
    assert!(metrics_http.contains("tidegraph_worker_mount_object_body_bytes_total 0"));
    assert!(metrics_http.contains("tidegraph_worker_mount_chunks_total 0"));
    assert!(metrics_http.contains("tidegraph_worker_mount_decoded_bytes_total 0"));
    assert!(metrics_http.contains("tidegraph_scoped_tokens_active 1"));
    assert!(metrics_http.contains("tidegraph_rpc_auth_denied_total "));

    server.shutdown();

    // 12. When compiled with `redb`, verify SHA-256 hashed tokens survive `AuthManager` reload
    //     without ever storing the raw secret on disk:
    if let Some(ref store) = meta_store {
        let persisted = store.list_api_tokens()?;
        assert_eq!(persisted.len(), 1);
        assert!(!issued_writer_token.contains(&persisted[0].secret_sha256_hex));
        assert!(!persisted[0].secret_sha256_hex.is_empty());

        let reloaded_auth = AuthManager::new(
            AuthConfig {
                master_token: Some(master_token),
                ..Default::default()
            },
            Some(store.clone()),
        )?;
        let probe_req = authed_req((), Some(issued_writer_token.as_str()))?;
        let verified = reloaded_auth.authorize_space(
            &probe_req,
            tg_server::auth::ApiPermissions::WRITE,
            "tenant_a:cmdb",
        )?;
        assert!(verified.allows_space("tenant_a:cmdb"));
        assert!(!verified.allows_space("tenant_b:billing"));
    }

    Ok(())
}

#[test]
fn test_sandbox_path_traversal_ssrf_and_loopback_guards() -> TestResult {
    assert!(is_loopback_listen_addr("127.0.0.1:7687"));
    assert!(is_loopback_listen_addr("[::1]:7687"));
    assert!(is_loopback_listen_addr("localhost:7687"));
    assert!(!is_loopback_listen_addr("0.0.0.0:7687"));
    assert!(!is_loopback_listen_addr("[::]:7687"));
    assert!(!is_loopback_listen_addr("10.0.0.12:7687"));

    assert_eq!(parse_byte_budget("512MiB")?, 512 * 1024 * 1024);
    assert_eq!(parse_byte_budget("2GiB")?, 2 * 1024 * 1024 * 1024);

    let tmp = TempTestDir::new("sandbox_ssrf")?;
    let sandbox_dir = tmp.path.join("data_sandbox");
    let outside_dir = tmp.path.join("outside_secret");
    std::fs::create_dir_all(&sandbox_dir)?;
    std::fs::create_dir_all(&outside_dir)?;
    let outside_csv = outside_dir.join("edges.csv");
    std::fs::write(&outside_csv, "0,1,1.0\n")?;

    let master_token = "sandbox_master_secret".to_string();
    let auth = AuthManager::new(
        AuthConfig {
            master_token: Some(master_token.clone()),
            data_sandbox_dir: Some(sandbox_dir.clone()),
            block_ssrf_metadata: true,
            ..Default::default()
        },
        None,
    )?;

    let svc = TideGraphFlightService::with_production_config(
        Engine::Cpu,
        None,
        auth,
        None,
        sandbox_dir.clone(),
        16,
        None,
        1_800_000,
    );
    let mut server = start_flight_server("127.0.0.1:0", svc)?;
    let addr = server.addr();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    rt.block_on(async {
        let channel = Endpoint::from_shared(format!("http://{}", addr))?
            .connect()
            .await?;

        let input = sandbox_dir.join("events.csv");
        std::fs::write(&input, "src,dst,ts\na,b,-5\nb,c,9\n")?;
        for (mode, disk) in [
            ("", false),
            ("auto", false),
            ("full", false),
            ("lazy", true),
        ] {
            let mounted: SpaceInfo = unary_rpc(
                &channel,
                "MountSpace",
                MountSpaceRequest {
                    space_id: format!("events_{mode}"),
                    format: "csv".into(),
                    mode: mode.into(),
                    timestamp_col: "ts".into(),
                    directed: true,
                    path: "events.csv".into(),
                    ..Default::default()
                },
                Some(master_token.as_str()),
            )
            .await?;
            assert_eq!(
                (mounted.num_nodes, mounted.num_edges, mounted.disk_scanned),
                (3, 2, disk)
            );
        }
        let graph = tg_runtime::import_csv(&input, true, b',', true)?;
        graph.export_graphar(&sandbox_dir.join("graphar"), 1)?;
        graph.export_ipc(&sandbox_dir.join("ipc"))?;
        for (format, chunk_nodes) in [("graphar", 0), ("ipc", 1)] {
            for (mode, disk) in [("auto", false), ("full", false), ("lazy", true)] {
                let mounted: SpaceInfo = unary_rpc(
                    &channel,
                    "MountSpace",
                    MountSpaceRequest {
                        space_id: format!("{format}_{mode}"),
                        format: format.into(),
                        path: format.into(),
                        mode: mode.into(),
                        chunk_nodes,
                        ..Default::default()
                    },
                    Some(master_token.as_str()),
                )
                .await?;
                assert_eq!(
                    (mounted.num_nodes, mounted.num_edges, mounted.disk_scanned),
                    (3, 2, disk)
                );
            }
        }
        for (format, mode, template) in [
            ("scan_pg", "", ""),
            ("scan_ipc", "", ""),
            ("scan_graphar", "", ""),
            ("graphar", "lazy", "delta"),
            ("csv", "scan", ""),
            ("scan_csv", "", ""),
            ("csv", "lazy", "delta"),
            ("edges", "lazy", ""),
        ] {
            let invalid = unary_rpc::<_, SpaceInfo>(
                &channel,
                "MountSpace",
                MountSpaceRequest {
                    space_id: "invalid_mount".into(),
                    format: format.into(),
                    mode: mode.into(),
                    path: "events.csv".into(),
                    pg_delta_query_template: template.into(),
                    ..Default::default()
                },
                Some(master_token.as_str()),
            )
            .await;
            assert_eq!(invalid.err().map(|s| s.code()), Some(Code::InvalidArgument));
        }

        // 1. Parent traversal `../` on MountSpace must be blocked:
        let trav = unary_rpc::<_, SpaceInfo>(
            &channel,
            "MountSpace",
            MountSpaceRequest {
                space_id: "bad_trav".into(),
                format: "csv".into(),
                path: "../outside_secret/edges.csv".into(),
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await;
        assert_eq!(trav.err().map(|s| s.code()), Some(Code::PermissionDenied));

        // 2. Absolute path outside `--data-dir` must be blocked:
        let abs_escape = unary_rpc::<_, SpaceInfo>(
            &channel,
            "MountSpace",
            MountSpaceRequest {
                space_id: "bad_abs".into(),
                format: "csv".into(),
                path: outside_csv.to_string_lossy().into_owned(),
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await;
        assert_eq!(
            abs_escape.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        // 3. Cloud instance metadata SSRF (`169.254.169.254`) must be blocked before network I/O:
        let ssrf = unary_rpc::<_, SpaceInfo>(
            &channel,
            "MountSpace",
            MountSpaceRequest {
                space_id: "bad_ssrf".into(),
                format: "graphar_uri".into(),
                path: "http://169.254.169.254/latest/meta-data/iam/security-credentials/".into(),
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await;
        assert_eq!(ssrf.err().map(|s| s.code()), Some(Code::PermissionDenied));

        // 4. Mount an in-memory space and verify CompactSpace `ipc_output_path` is sandboxed:
        let _: SpaceInfo = unary_rpc(
            &channel,
            "MountSpace",
            MountSpaceRequest {
                space_id: "safe_space".into(),
                format: "edges".into(),
                directed: true,
                inline_edges: vec![DeltaEdge {
                    src: 0,
                    dst: 1,
                    weight: 1.0,
                    ..Default::default()
                }],
                direct_node_ids: true,
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await?;

        let bad_export = unary_rpc::<_, CompactSpaceResponse>(
            &channel,
            "CompactSpace",
            CompactSpaceRequest {
                space_id: "safe_space".into(),
                ipc_output_path: outside_dir
                    .join("escape.ipc")
                    .to_string_lossy()
                    .into_owned(),
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await;
        assert_eq!(
            bad_export.err().map(|s| s.code()),
            Some(Code::PermissionDenied)
        );

        let good_export: CompactSpaceResponse = unary_rpc(
            &channel,
            "CompactSpace",
            CompactSpaceRequest {
                space_id: "safe_space".into(),
                ipc_output_path: "exported_safe.ipc".into(),
                ..Default::default()
            },
            Some(master_token.as_str()),
        )
        .await?;
        assert!(good_export.space.is_some());

        Ok::<(), Box<dyn std::error::Error>>(())
    })?;

    server.shutdown();
    Ok(())
}

#[test]
fn test_collision_free_hibernation_memory_budget_and_restart_recovery() -> TestResult {
    let tmp = TempTestDir::new("hibernate_recovery")?;
    let cache_dir = tmp.path.join("spaces_cache");
    std::fs::create_dir_all(&cache_dir)?;

    let meta_path = tmp.path.join("recovery.redb");
    let use_redb = has_redb_backend();

    // 1. Collision test: `"tenant_a:space_1"` vs `"tenant_a_space:1"` share identical alphanumeric
    //    sanitization (`tenant_a_space_1`) and MUST NOT overwrite each other's hibernated IPC files!
    let csr_two = CsrGraph::from_edges(Some(2), &[(0, 1, 1.0)], true)?;
    let csr_four = CsrGraph::from_edges(Some(4), &[(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0)], true)?;

    {
        let meta_store = if use_redb {
            Some(LocalMetaStore::open(&meta_path)?)
        } else {
            None
        };
        let mgr = SpaceManager::new(cache_dir.clone(), meta_store, 16, 1_800_000);
        mgr.mount_space("tenant_a:space_1", csr_two, 101, None, None)?;
        mgr.mount_space("tenant_a_space:1", csr_four, 202, None, None)?;

        assert!(mgr.hibernate_space("tenant_a:space_1")?);
        assert!(mgr.hibernate_space("tenant_a_space:1")?);

        let woke_a = mgr.get_or_wake_space("tenant_a:space_1")?;
        let woke_b = mgr.get_or_wake_space("tenant_a_space:1")?;
        assert_eq!(woke_a.load().effective_num_nodes, 2);
        assert_eq!(woke_a.applied_seq(), 101);
        assert_eq!(woke_b.load().effective_num_nodes, 4);
        assert_eq!(woke_b.applied_seq(), 202);

        // Re-hibernate `"tenant_a:space_1"` before dropping `mgr` to simulate daemon restart:
        assert!(mgr.hibernate_space("tenant_a:space_1")?);
    }

    // 2. Restart auto-recovery test (when `redb` feature is compiled in):
    if use_redb {
        let reopened_store = Some(LocalMetaStore::open(&meta_path)?);
        let recovered_mgr = SpaceManager::new(cache_dir.clone(), reopened_store, 16, 1_800_000);
        let spaces = recovered_mgr.list_spaces()?;
        let found = spaces
            .iter()
            .find(|s| s.space_id == "tenant_a:space_1")
            .ok_or("hibernated space 'tenant_a:space_1' was not auto-recovered after restart")?;
        assert!(found.hibernated);
        assert_eq!(found.applied_seq, 101);

        let woke_after_restart = recovered_mgr.get_or_wake_space("tenant_a:space_1")?;
        assert_eq!(woke_after_restart.load().effective_num_nodes, 2);
    }

    // 3. Byte-budgeted LRU hibernation (`--max-resident-bytes`) anti-OOM test:
    let edges_big: Vec<(u32, u32, f32)> = (0..2_000_u32)
        .map(|i| (i, (i + 1) % 2_000, 1.0_f32))
        .collect();
    let csr_big = CsrGraph::from_edges(Some(2_000), &edges_big, true)?;
    let single_bytes = csr_big.estimated_heap_bytes();
    assert!(single_bytes >= 2_000 * 8);

    // Budget allows ~1.5x of one graph, so mounting a second graph MUST hibernate the first to mmap!
    let budget_mgr = SpaceManager::with_memory_budget(
        cache_dir,
        None,
        64,
        Some(single_bytes + single_bytes / 2),
        1_800_000,
    );
    budget_mgr.mount_space("mem_s1", csr_big.clone(), 1, None, None)?;
    assert!(!budget_mgr.space_info("mem_s1")?.hibernated);

    budget_mgr.mount_space("mem_s2", csr_big, 2, None, None)?;
    let s1_info = budget_mgr.space_info("mem_s1")?;
    let s2_info = budget_mgr.space_info("mem_s2")?;
    assert!(
        s1_info.hibernated,
        "oldest space 'mem_s1' must automatically hibernate to mmap when resident bytes exceed --max-resident-bytes"
    );
    assert_eq!(s1_info.resident_bytes, 0);
    assert!(!s2_info.hibernated);
    assert!(budget_mgr.resident_memory_bytes() <= single_bytes + single_bytes / 2);

    // Waking `mem_s1` must preserve all 2,000 nodes & edges AND evict `mem_s2` to stay under budget:
    let woke_s1 = budget_mgr.get_or_wake_space("mem_s1")?;
    assert_eq!(woke_s1.load().effective_num_nodes, 2_000);
    budget_mgr.enforce_memory_budget(Some("mem_s1"))?;
    assert!(budget_mgr.space_info("mem_s2")?.hibernated);

    Ok(())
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

#[test]
fn cli_rejects_unsafe_authorities_without_echoing_user_input() -> std::io::Result<()> {
    for (subcommand, address) in [
        ("ping", "https://127.0.0.1:1"),
        ("ping", "http://user:private-sample-429@127.0.0.1:1"),
        ("healthcheck", "127.0.0.1:1?key=private-sample-429"),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_tidegraphd"))
            .env_remove("TIDEGRAPH_LISTEN")
            .env("TIDEGRAPH_TOKEN", "private-credential-618")
            .args([subcommand, "--addr", address])
            .output()?;
        assert!(!output.status.success());
        let logs = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(logs.contains("host:port"));
        assert!(!logs.contains("private-sample-429"));
        assert!(!logs.contains("private-credential-618"));
    }
    Ok(())
}
