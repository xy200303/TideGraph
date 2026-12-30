//! End-to-end Apache Arrow Flight gRPC integration test (`--features flight,redb`).

#![cfg(feature = "flight")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::result_large_err)]

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray, UInt32Array};
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{Action, FlightDescriptor, Ticket};
use arrow_schema::{DataType, Field, Schema};
use futures_util::TryStreamExt;
use tonic::Request;
use tonic::codec::ProstCodec;

use tg_core::{LocalMetaStore, encode_roaring_bitmap};
use tg_runtime::Engine;
use tg_server::flight_service::{TideGraphFlightService, start_flight_server};
use tg_server::grpc_service::pb;

mod edits;
mod sbm;
mod statistics;

fn authed<T>(mut req: Request<T>) -> Request<T> {
    req.metadata_mut()
        .insert("authorization", "Bearer ops-secret".parse().unwrap());
    req
}

async fn query_single_batch(
    flight: &mut FlightServiceClient<tonic::transport::Channel>,
    ticket_val: serde_json::Value,
) -> std::result::Result<RecordBatch, tonic::Status> {
    let raw = serde_json::to_vec(&ticket_val).unwrap();
    let resp = flight
        .do_get(authed(Request::new(Ticket::new(raw))))
        .await?;
    let batches: Vec<RecordBatch> =
        FlightRecordBatchStream::new_from_flight_data(resp.into_inner().map_err(Into::into))
            .try_collect()
            .await
            .map_err(|e| match e {
                FlightError::Tonic(st) => st,
                other => tonic::Status::internal(other.to_string()),
            })?;
    assert_eq!(batches.len(), 1);
    Ok(batches.into_iter().next().unwrap())
}

#[test]
fn arrow_flight_put_edges_roaring_ppr_and_delta_roundtrip() {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("tg_flight_test_{}", tag));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let meta_store = if tg_runtime::has_redb_backend() {
        Some(LocalMetaStore::open(&tmp_dir.join("flight_meta.redb")).unwrap())
    } else {
        None
    };

    let svc = TideGraphFlightService::new(
        Engine::Cpu,
        meta_store,
        Some("flight-secret-token".to_string()),
    );
    let manager = Arc::clone(svc.space_manager());
    let mut handle = start_flight_server("127.0.0.1:0", svc).unwrap();
    let endpoint = format!("http://{}", handle.addr());

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let mut client = FlightServiceClient::connect(endpoint).await.unwrap();

        // 1. Unauthenticated request must fail with Unauthenticated:
        let unauth = client
            .do_action(Request::new(Action {
                r#type: "ping".into(),
                body: Default::default(),
            }))
            .await;
        assert!(unauth.is_err());

        fn authed<T>(mut req: Request<T>) -> Request<T> {
            req.metadata_mut().insert(
                "authorization",
                "Bearer flight-secret-token".parse().unwrap(),
            );
            req
        }

        // 2. Authenticated Ping:
        let mut ping_stream = client
            .do_action(authed(Request::new(Action {
                r#type: "ping".into(),
                body: Default::default(),
            })))
            .await
            .unwrap()
            .into_inner();
        let ping_msg = ping_stream.message().await.unwrap().unwrap();
        let ping_json: serde_json::Value = serde_json::from_slice(&ping_msg.body).unwrap();
        assert_eq!(ping_json["status"], "ok");

        // 3. Stream Arrow RecordBatch edges via DoPut (`0->1, 1->2, 2->0, 2->3`):
        let schema = Arc::new(Schema::new(vec![
            Field::new("src", DataType::UInt32, false),
            Field::new("dst", DataType::UInt32, false),
            Field::new("weight", DataType::Float32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt32Array::from(vec![0, 1, 2, 2])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![1, 2, 0, 3])) as ArrayRef,
                Arc::new(Float32Array::from(vec![1.0, 1.0, 1.0, 1.0])) as ArrayRef,
            ],
        )
        .unwrap();
        let flight_stream = FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .with_flight_descriptor(Some(FlightDescriptor::new_cmd(
                r#"{"name":"g_flight","directed":true}"#,
            )))
            .build(futures_util::stream::once(async { Ok(batch) }))
            .map_ok(|fd| fd)
            .into_stream();

        let put_vec: Vec<_> = flight_stream.try_collect().await.unwrap();
        let mut put_resp = client
            .do_put(authed(Request::new(futures_util::stream::iter(put_vec))))
            .await
            .unwrap()
            .into_inner();
        let put_meta = put_resp.message().await.unwrap().unwrap();
        let summary: serde_json::Value = serde_json::from_slice(&put_meta.app_metadata).unwrap();
        assert_eq!(summary["num_nodes"], 4);
        assert_eq!(summary["num_edges"], 4);

        // 4. Masked PPR via DoGet allowing only {0, 1, 2} (excluding node 3):
        let mask_bytes = encode_roaring_bitmap(&[0, 1, 2]).unwrap();
        let mask_hex: String = mask_bytes.iter().map(|b| format!("{:02x}", b)).collect();
        let ticket_json = serde_json::json!({
            "graph": "g_flight",
            "op": "ppr",
            "seeds": [0],
            "alpha": 0.85,
            "roaring_mask": mask_bytes,
            "roaring_mask_hex": mask_hex,
        });
        let do_get_stream = client
            .do_get(authed(Request::new(Ticket::new(
                serde_json::to_vec(&ticket_json).unwrap(),
            ))))
            .await
            .unwrap()
            .into_inner()
            .map_err(|e| FlightError::ExternalError(Box::new(e)));
        let batches: Vec<RecordBatch> =
            FlightRecordBatchStream::new_from_flight_data(do_get_stream)
                .try_collect()
                .await
                .unwrap();
        assert_eq!(batches.len(), 1);
        let scores = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert_eq!(scores.len(), 4);
        assert!(scores.value(0) > 0.0 && scores.value(1) > 0.0 && scores.value(2) > 0.0);
        assert_eq!(scores.value(3), 0.0, "masked-out node 3 must receive 0.0");

        // 5. Append delta batch via Arrow Flight DoPut (`"append": true`, `3 -> 4, w=2.0`) & verify legacy control DoAction is disabled:
        let legacy_err = client
            .do_action(authed(Request::new(Action {
                r#type: "load_graph".into(),
                body: Default::default(),
            })))
            .await
            .unwrap_err();
        assert_eq!(legacy_err.code(), tonic::Code::Unimplemented);

        let delta_schema = Arc::new(Schema::new(vec![
            Field::new("src", DataType::UInt32, false),
            Field::new("dst", DataType::UInt32, false),
            Field::new("weight", DataType::Float32, false),
        ]));
        let delta_batch = RecordBatch::try_new(
            Arc::clone(&delta_schema),
            vec![
                Arc::new(UInt32Array::from(vec![3])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![4])) as ArrayRef,
                Arc::new(Float32Array::from(vec![2.0])) as ArrayRef,
            ],
        )
        .unwrap();
        let delta_stream = FlightDataEncoderBuilder::new()
            .with_schema(delta_schema)
            .with_flight_descriptor(Some(FlightDescriptor::new_cmd(
                r#"{"name":"g_flight","append":true,"seq_id":1}"#,
            )))
            .build(futures_util::stream::once(async { Ok(delta_batch) }))
            .map_ok(|fd| fd)
            .into_stream();
        let delta_vec: Vec<_> = delta_stream.try_collect().await.unwrap();
        let mut delta_resp = client
            .do_put(authed(Request::new(futures_util::stream::iter(
                delta_vec.clone(),
            ))))
            .await
            .unwrap()
            .into_inner();
        let delta_msg = delta_resp.message().await.unwrap().unwrap();
        let delta_sum: serde_json::Value = serde_json::from_slice(&delta_msg.app_metadata).unwrap();
        assert_eq!(delta_sum["num_nodes"], 5);
        assert_eq!(delta_sum["num_edges"], 5);

        let applied = manager.get_or_wake_space("g_flight").unwrap().load();
        assert_eq!(applied.applied_seq, 1);
        let replay = client
            .do_put(authed(Request::new(futures_util::stream::iter(delta_vec))))
            .await;
        assert!(matches!(replay,Err(status) if status.code()==tonic::Code::InvalidArgument));
        assert!(Arc::ptr_eq(
            &applied,
            &manager.get_or_wake_space("g_flight").unwrap().load()
        ));

        // 6. Verify HTTP/1.1 `/readyz` probe on the EXACT SAME port:
        let addr_str = handle.addr().to_string();
        let mut tcp = tokio::net::TcpStream::connect(&addr_str).await.unwrap();
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        tcp.write_all(
            format!(
                "GET /readyz HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
                addr_str
            )
            .as_bytes(),
        )
        .await
        .unwrap();
        let mut raw_http = Vec::new();
        tcp.read_to_end(&mut raw_http).await.unwrap();
        let http_text = String::from_utf8_lossy(&raw_http);
        assert!(
            http_text.starts_with("HTTP/1.1 200 OK"),
            "unexpected readyz: {}",
            http_text
        );
        assert!(http_text.contains("\"service\":\"tidegraphd\""));

        // 7. Verify strongly-typed `tidegraph.v1.TideGraphService` gRPC on the EXACT SAME channel:
        let channel = tonic::transport::Endpoint::from_shared(format!("http://{}", addr_str))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut grpc = tonic::client::Grpc::new(channel);

        async fn unary_call<Req, Resp>(
            grpc: &mut tonic::client::Grpc<tonic::transport::Channel>,
            path: &'static str,
            req_msg: Req,
        ) -> std::result::Result<Resp, tonic::Status>
        where
            Req: prost::Message + 'static,
            Resp: prost::Message + Default + 'static,
        {
            grpc.ready().await.unwrap();
            let mut req = Request::new(req_msg);
            req.metadata_mut().insert(
                "authorization",
                "Bearer flight-secret-token".parse().unwrap(),
            );
            grpc.unary(
                req,
                http::uri::PathAndQuery::from_static(path),
                ProstCodec::default(),
            )
            .await
            .map(|r| r.into_inner())
        }

        // Edge timestamps follow the observation through sorting and mirroring.
        let parallel: pb::SpaceInfo = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/MountSpace",
            pb::MountSpaceRequest {
                space_id: "parallel".into(),
                format: "edges".into(),
                directed: false,
                applied_seq: 10,
                inline_edges: [9, 7, 8]
                    .into_iter()
                    .map(|seq| pb::DeltaEdge {
                        src: 0,
                        dst: 1,
                        weight: seq as f32,
                        edge_seq_id: seq,
                        has_timestamp: true,
                        timestamp_ms: 100 + seq,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!((parallel.num_edges, parallel.logical_num_edges), (6, 3));
        let space = manager.get_or_wake_space("parallel").unwrap();
        let before = space.load();
        for u in [0, 1] {
            let mut seen = Vec::new();
            before.visit_outgoing_row(u, |_, w, t, _, seq| {
                assert_eq!((w, t), (seq as f32, Some(100 + seq)));
                seen.push(seq);
            });
            seen.sort_unstable();
            assert_eq!(seen, [7, 8, 9]);
        }
        for (seq, ty) in [(10, 1), (11, 65536)] {
            let err = unary_call::<_, pb::SpaceInfo>(
                &mut grpc,
                "/tidegraph.v1.TideGraphService/ApplyDelta",
                pb::ApplyDeltaRequest {
                    space_id: "parallel".into(),
                    seq_id: seq,
                    upserts: vec![pb::DeltaEdge {
                        src_key: "orphan".into(),
                        dst_key: "other".into(),
                        weight: 1.,
                        edge_type: ty,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
            assert_eq!(err.code(), tonic::Code::InvalidArgument);
            assert!(Arc::ptr_eq(&before, &space.load()));
            if let Some(store) = manager.meta_store() {
                assert_eq!(store.lookup_space_id("parallel", "orphan").unwrap(), None);
                assert_eq!(
                    store
                        .get_watermark("parallel")
                        .unwrap()
                        .unwrap()
                        .last_seq_id,
                    10
                );
            }
        }

        // Mount UUIDv7 typed temporal space at seq = 10:
        let mount_info: pb::SpaceInfo = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/MountSpace",
            pb::MountSpaceRequest {
                space_id: "kg_tenant_1".into(),
                format: "edges".into(),
                directed: true,
                applied_seq: 10,
                inline_edges: vec![pb::DeltaEdge {
                    weight: 2.0,
                    has_timestamp: true,
                    timestamp_ms: 100,
                    edge_type: 1,
                    edge_seq_id: 10,
                    src_key: "0193f000-0000-7000-8000-000000000001".into(),
                    dst_key: "0193f000-0000-7000-8000-000000000002".into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(mount_info.applied_seq, 10);
        assert_eq!(mount_info.num_nodes, 2);

        // Apply delta advancing seq to 11 with a second causal hop (t=250) + sink bridge:
        let after_delta: pb::SpaceInfo = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/ApplyDelta",
            pb::ApplyDeltaRequest {
                space_id: "kg_tenant_1".into(),
                seq_id: 11,
                upserts: vec![pb::DeltaEdge {
                    weight: 2.5,
                    has_timestamp: true,
                    timestamp_ms: 250,
                    edge_type: 2,
                    edge_seq_id: 11,
                    src_key: "0193f000-0000-7000-8000-000000000002".into(),
                    dst_key: "0193f000-0000-7000-8000-000000000003".into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(after_delta.applied_seq, 11);

        // QueryContextSubgraph by UUIDv7 anchor with `min_required_seq = 11` -> succeeds:
        let ctx_resp: pb::ContextSubgraphResponse = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/QueryContextSubgraph",
            pb::ContextSubgraphRequest {
                space_id: "kg_tenant_1".into(),
                min_required_seq: 11,
                anchors: vec![pb::ContextAnchor {
                    external_id: "0193f000-0000-7000-8000-000000000001".into(),
                    score: 1.0,
                    ..Default::default()
                }],
                max_nodes: 16,
                max_edges: 16,
                max_hops: 3,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(ctx_resp.applied_seq, 11);
        assert_eq!(ctx_resp.nodes.len(), 3);
        assert!(ctx_resp.edges.iter().any(|e| e.edge_seq_id == 11));

        // Stale watermark `min_required_seq = 99` without PG delta source -> FailedPrecondition!
        let stale_err = unary_call::<_, pb::ContextSubgraphResponse>(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/QueryContextSubgraph",
            pb::ContextSubgraphRequest {
                space_id: "kg_tenant_1".into(),
                min_required_seq: 99,
                anchors: vec![pb::ContextAnchor {
                    external_id: "0193f000-0000-7000-8000-000000000001".into(),
                    score: 1.0,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(stale_err.code(), tonic::Code::FailedPrecondition);

        // QueryCausalSubgraph verifying 2-hop strictly increasing chain:
        let causal_resp: pb::CausalSubgraphResponse = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/QueryCausalSubgraph",
            pb::CausalSubgraphRequest {
                space_id: "kg_tenant_1".into(),
                min_required_seq: 11,
                seeds: vec![pb::CausalSeedProto {
                    external_id: "0193f000-0000-7000-8000-000000000001".into(),
                    ..Default::default()
                }],
                order: 2,
                max_hops: 4,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(causal_resp.nodes.len(), 3);

        // Hibernate space -> transparent `mmap` wakeup on GetSpace:
        let hib: pb::HibernateSpaceResponse = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/HibernateSpace",
            pb::HibernateSpaceRequest {
                space_id: "kg_tenant_1".into(),
            },
        )
        .await
        .unwrap();
        assert!(hib.hibernated);

        let woken_info: pb::SpaceInfo = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/GetSpace",
            pb::GetSpaceRequest {
                space_id: "kg_tenant_1".into(),
                min_required_seq: 11,
            },
        )
        .await
        .unwrap();
        assert_eq!(woken_info.applied_seq, 11);
        assert_eq!(woken_info.num_nodes, 3);
    });
    drop(rt);

    handle.shutdown();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn flight_doget_v051_operators_roaring_mask_and_resolve_space_nodes() {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("tg_flight_ops_{}", tag));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let meta_store = if tg_runtime::has_redb_backend() {
        Some(LocalMetaStore::open(&tmp_dir.join("ops_meta.redb")).unwrap())
    } else {
        None
    };

    let svc = TideGraphFlightService::new(Engine::Cpu, meta_store, Some("ops-secret".to_string()));
    let mut handle = start_flight_server("127.0.0.1:0", svc).unwrap();
    let endpoint = format!("http://{}", handle.addr());

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        async fn unary_call<Req, Resp>(
            grpc: &mut tonic::client::Grpc<tonic::transport::Channel>,
            path: &'static str,
            msg: Req,
        ) -> std::result::Result<Resp, tonic::Status>
        where
            Req: prost::Message + 'static,
            Resp: prost::Message + Default + 'static,
        {
            grpc.ready()
                .await
                .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
            let resp = grpc
                .unary(
                    authed(Request::new(msg)),
                    http::uri::PathAndQuery::from_static(path),
                    ProstCodec::<Req, Resp>::default(),
                )
                .await?;
            Ok(resp.into_inner())
        }

        fn to_hex(bytes: &[u8]) -> String {
            bytes.iter().map(|b| format!("{:02x}", b)).collect()
        }

        let channel = tonic::transport::Channel::from_shared(endpoint.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut grpc = tonic::client::Grpc::new(channel);
        let mut flight = FlightServiceClient::connect(endpoint).await.unwrap();

        // Mount tenant-scoped space `tenant1:cmdb` (`0<->1<->2->0` cycle + bridge `2->3` + isolated `3->4`):
        let space_key = "tenant1:cmdb";
        let keys = [
            "svc:gateway",
            "svc:auth",
            "svc:payment",
            "db:analytics",
            "job:batch",
        ];
        let _: pb::SpaceInfo = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/MountSpace",
            pb::MountSpaceRequest {
                space_id: space_key.into(),
                format: "edges".into(),
                directed: true,
                applied_seq: 10,
                node_keys: keys.iter().map(|s| (*s).to_string()).collect(),
                inline_edges: vec![
                    pb::DeltaEdge {
                        src_key: keys[0].into(),
                        dst_key: keys[1].into(),
                        weight: 1.5,
                        ..Default::default()
                    },
                    pb::DeltaEdge {
                        src_key: keys[1].into(),
                        dst_key: keys[2].into(),
                        weight: 2.0,
                        ..Default::default()
                    },
                    pb::DeltaEdge {
                        src_key: keys[2].into(),
                        dst_key: keys[0].into(),
                        weight: 1.0,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        )
        .await
        .unwrap();

        // ApplyDelta advancing watermark to `12` (`svc:payment -> db:analytics -> job:batch`):
        let after_delta: pb::SpaceInfo = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/ApplyDelta",
            pb::ApplyDeltaRequest {
                space_id: space_key.into(),
                seq_id: 12,
                upserts: vec![
                    pb::DeltaEdge {
                        src_key: keys[2].into(),
                        dst_key: keys[3].into(),
                        weight: 4.0,
                        ..Default::default()
                    },
                    pb::DeltaEdge {
                        src_key: keys[3].into(),
                        dst_key: keys[4].into(),
                        weight: 5.0,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(after_delta.applied_seq, 12);
        assert_eq!(
            (
                after_delta.num_edges,
                after_delta.logical_num_edges,
                after_delta.num_self_loops
            ),
            (5, 5, 0)
        );
        statistics::verify(&mut flight).await;
        for op in ["bfs", "pagerank"] {
            let base = serde_json::json!({"graph": space_key, "op": op, "version": 1, "engine": "cpu"});
            query_single_batch(&mut flight, base.clone()).await.unwrap();
            for (key, value) in [
                ("algorithm", serde_json::json!("kruskal")),
                ("algorithm", serde_json::json!("__unknown_solver__")),
                ("algorithm", serde_json::Value::Null),
                ("version", serde_json::json!(0)),
                ("version", serde_json::json!(2)),
            ] {
                let mut invalid = base.clone();
                invalid[key] = value;
                let desc = FlightDescriptor::new_cmd(serde_json::to_vec(&invalid).unwrap());
                let info = flight.get_flight_info(authed(Request::new(desc))).await.unwrap_err();
                let data = query_single_batch(&mut flight, invalid).await.unwrap_err();
                assert_eq!(info.code(), tonic::Code::InvalidArgument);
                assert_eq!(data.code(), tonic::Code::InvalidArgument);
            }
        }

        // 1. Symmetric `ResolveSpaceNodes` O(K) reverse dictionary lookup (including ID 0 & unmapped 999 -> ""):
        let resolved: pb::ResolveSpaceNodesResponse = unary_call(
            &mut grpc,
            "/tidegraph.v1.TideGraphService/ResolveSpaceNodes",
            pb::ResolveSpaceNodesRequest {
                space_id: space_key.into(),
                ids: vec![0, 2, 999, 4],
            },
        )
        .await
        .unwrap();
        assert_eq!(
            resolved.keys,
            vec!["svc:gateway", "svc:payment", "", "job:batch"]
        );

        // 2. Stale watermark check on Flight DoGet (`min_required_seq = 99` -> `FailedPrecondition`):
        let stale = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "sssp",
                "source": 0,
                "min_required_seq": 99,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(stale.code(), tonic::Code::FailedPrecondition);

        // Core mask `{0, 1, 2}` blocking `db:analytics` (3) and `job:batch` (4):
        let core_mask_hex = to_hex(&encode_roaring_bitmap(&[0, 1, 2]).unwrap());

        // 3. `op = "sssp"` (full & masked):
        let sssp_masked = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "sssp",
                "source": 0,
                "min_required_seq": 12,
                "roaring_mask_hex": core_mask_hex,
            }),
        )
        .await
        .unwrap();
        assert_eq!(sssp_masked.num_columns(), 2);
        let dist_arr = sssp_masked
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert!((dist_arr.value(0) - 0.0).abs() < 1e-6);
        assert!((dist_arr.value(1) - 1.5).abs() < 1e-6);
        assert!((dist_arr.value(2) - 3.5).abs() < 1e-6);
        assert!(dist_arr.value(3).is_infinite());
        assert!(dist_arr.value(4).is_infinite());

        // 4. `op = "kcore"` (with `"max_core"` metadata & `u32::MAX` masked-out sentinels):
        let kcore_batch = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "kcore",
                "min_required_seq": 12,
                "roaring_mask_hex": core_mask_hex,
            }),
        )
        .await
        .unwrap();
        assert_eq!(kcore_batch.schema().field(1).name(), "coreness");
        assert_eq!(
            kcore_batch
                .schema()
                .metadata()
                .get("max_core")
                .map(String::as_str),
            Some("2")
        );
        let core_arr = kcore_batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(core_arr.value(0), 2);
        assert_eq!(core_arr.value(3), u32::MAX);

        // WCC returns node IDs and component labels with the same ownership
        // contract for full graphs and projections into masked vertex slots.
        for masked in [false, true] {
            let mut ticket = serde_json::json!({"graph": space_key, "op":"wcc", "engine":"cpu", "min_required_seq":12});
            if masked {
                ticket["roaring_mask_hex"] = serde_json::json!(core_mask_hex);
            }
            let batch = query_single_batch(&mut flight, ticket).await.unwrap();
            assert_eq!(batch.schema().metadata().get("num_components").map(String::as_str),Some("1"));
            let ids = batch.column(0).as_any().downcast_ref::<UInt32Array>().unwrap();
            let labels = batch.column(1).as_any().downcast_ref::<UInt32Array>().unwrap();
            assert_eq!(ids.values().as_ref(), &[0,1,2,3,4]);
            let tail = if masked {u32::MAX} else {0};
            assert_eq!(labels.values().as_ref(), &[0,0,0,tail,tail]);
        }

        // 5. `op = "scc"` (with `"num_components"` metadata, `u32::MAX` outside mask, & explicit GPU fail-fast):
        let scc_batch = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "scc",
                "min_required_seq": 12,
                "roaring_mask_hex": core_mask_hex,
            }),
        )
        .await
        .unwrap();
        assert_eq!(
            scc_batch
                .schema()
                .metadata()
                .get("num_components")
                .map(String::as_str),
            Some("1")
        );
        let scc_arr = scc_batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(scc_arr.value(0), scc_arr.value(2));
        assert_eq!(scc_arr.value(3), u32::MAX);

        let scc_gpu_err = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "scc",
                "engine": "gpu",
            }),
        )
        .await
        .unwrap_err();
        assert!(matches!(
            scc_gpu_err.code(),
            tonic::Code::Unimplemented | tonic::Code::FailedPrecondition
        ));

        // 6. `op = "betweenness"` (exact Brandes `k_samples = 0` + `"include_external_id": true`):
        let btw_batch = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "betweenness",
                "k_samples": 0,
                "normalized": true,
                "top_k": 2,
                "include_external_id": true,
            }),
        )
        .await
        .unwrap();
        assert_eq!(btw_batch.num_columns(), 3);
        assert_eq!(btw_batch.num_rows(), 2);
        let ext_col = btw_batch
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        // Bridge vertex `svc:payment` has the highest betweenness centrality:
        assert_eq!(ext_col.value(0), "svc:payment");

        // 7. `op = "hits"` (`(node_id, hub, authority)` + `"iterations"` metadata):
        let hits_batch = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "hits",
                "max_iters": 40,
                "tol": 1e-6,
                "roaring_mask_hex": core_mask_hex,
            }),
        )
        .await
        .unwrap();
        assert_eq!(hits_batch.num_columns(), 3);
        assert_eq!(hits_batch.num_rows(), 3);
        assert_eq!(hits_batch.schema().field(1).name(), "hub");
        assert_eq!(hits_batch.schema().field(2).name(), "authority");
        assert!(hits_batch.schema().metadata().contains_key("iterations"));

        // 8. `op = "propagate"` (multi-channel `channels = 2` with `seed_keys` convenience init & `roaring_mask_hex`):
        let prop_batch = query_single_batch(
            &mut flight,
            serde_json::json!({
                "graph": space_key,
                "op": "propagate",
                "min_required_seq": 12,
                "roaring_mask_hex": core_mask_hex,
                "max_iters": 15,
                "tol_l1": 1e-6,
                "spec": {
                    "channels": 2,
                    "seed_keys": ["svc:gateway"],
                    "seed_init": [1.0, 0.5],
                    "default_init": [0.0, 0.0],
                    "reduce_op": "max",
                    "ir_version": 1,
                    "message_expr": {
                        "op": "binary",
                        "bin_op": "mul",
                        "lhs": {"op": "current_state", "side": "u"},
                        "rhs": {"op": "const", "val": 0.5}
                    },
                    "update_expr": {
                        "op": "binary",
                        "bin_op": "max",
                        "lhs": {"op": "current_state", "side": "v"},
                        "rhs": {"op": "agg"}
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(prop_batch.num_columns(), 3); // node_id, ch_0, ch_1
        assert_eq!(prop_batch.num_rows(), 3); // strictly masked to {0, 1, 2}
        assert_eq!(prop_batch.schema().field(1).name(), "ch_0");
        assert_eq!(prop_batch.schema().field(2).name(), "ch_1");
        assert_eq!(
            prop_batch
                .schema()
                .metadata()
                .get("channels")
                .map(String::as_str),
            Some("2")
        );
        let ch0 = prop_batch
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        let ch1 = prop_batch
            .column(2)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert!((ch0.value(0) - 1.0).abs() < 1e-6);
        assert!((ch0.value(1) - 0.5).abs() < 1e-6);
        assert!((ch0.value(2) - 0.25).abs() < 1e-6);
        assert!((ch1.value(0) - 0.5).abs() < 1e-6);
        assert!((ch1.value(1) - 0.25).abs() < 1e-6);
        assert!((ch1.value(2) - 0.125).abs() < 1e-6);
    });
    drop(rt);

    handle.shutdown();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
