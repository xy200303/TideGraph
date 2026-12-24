//! End-to-end Apache Arrow Flight gRPC integration test (`--features flight,redb`).

#![cfg(feature = "flight")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt32Array};
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{Action, FlightDescriptor, Ticket};
use arrow_schema::{DataType, Field, Schema};
use futures_util::TryStreamExt;
use tonic::Request;

use tg_core::{LocalMetaStore, encode_roaring_bitmap};
use tg_runtime::Engine;
use tg_server::flight_service::{TideGraphFlightService, start_flight_server};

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

        // 5. Mutate Delta (`add_edges: [[3, 4, 2.0]]`):
        let mut delta_resp = client
            .do_action(authed(Request::new(Action {
                r#type: "mutate_delta".into(),
                body: serde_json::to_vec(&serde_json::json!({
                    "name": "g_flight",
                    "add_edges": [[3, 4, 2.0]],
                }))
                .unwrap()
                .into(),
            })))
            .await
            .unwrap()
            .into_inner();
        let delta_msg = delta_resp.message().await.unwrap().unwrap();
        let delta_sum: serde_json::Value = serde_json::from_slice(&delta_msg.body).unwrap();
        assert_eq!(delta_sum["num_nodes"], 5);
        assert_eq!(delta_sum["num_edges"], 5);
    });
    drop(rt);

    handle.shutdown();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
