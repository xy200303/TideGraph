//! Real HTTP/2 requests with an independent two-group Bernoulli reference.
use super::*;
use arrow_array::{Array, Float64Array, Int64Array, UInt64Array};
use arrow_flight::FlightData;
use serde_json::{Value, json};
use tg_core::CsrGraph;
use tg_runtime::Graph;
use tonic::{Code, Status};

type Client = FlightServiceClient<tonic::transport::Channel>;

fn graph(swap: bool, rewire: bool) -> Graph {
    let mut names = ["alpha", "beta", "gamma", "delta"].map(str::to_owned);
    if swap {
        names.swap(1, 2)
    }
    let end = if rewire { 3 } else { 2 };
    Graph::from_csr(
        CsrGraph::from_edges(Some(4), &[(0, 1, 1.), (1, end, 1.)], false)
            .unwrap()
            .with_node_names(Some(names.to_vec()))
            .unwrap(),
    )
}

async fn descriptor(client: &mut Client) -> Value {
    let row = query_single_batch(
        client,
        json!({"op":"sbm_snapshot","graph":"groups","version":1}),
    )
    .await
    .unwrap();
    assert_eq!(row.num_rows(), 1);
    let nodes = row
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .value(0);
    let seq = row
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    let id = row
        .column(2)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .value(0);
    assert_eq!((nodes, seq, id.len()), (4, 0, 64));
    json!({"version":1,"graph":"groups","op":"sbm_fit","num_nodes":nodes,"applied_seq":seq,
        "snapshot_id":id,"group_count":4,"method":"analytic_mle","engine":"cpu"})
}

fn page(ids: &[u32], groups: &[Option<u32>]) -> RecordBatch {
    let schema = Schema::new(vec![
        Field::new("node_id", DataType::UInt32, false),
        Field::new("group_id", DataType::UInt32, true),
    ]);
    RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(UInt32Array::from(ids.to_vec())),
            Arc::new(UInt32Array::from(groups.to_vec())),
        ],
    )
    .unwrap()
}

fn input() -> Vec<RecordBatch> {
    vec![
        page(&[0, 1], &[Some(0), Some(0)]),
        page(&[2, 3], &[Some(1), Some(2)]),
    ]
}

async fn fit(
    client: &mut Client,
    spec: &Value,
    input: Vec<RecordBatch>,
    token: &str,
    split: bool,
) -> Result<Vec<RecordBatch>, Status> {
    let descriptor = FlightDescriptor::new_cmd(serde_json::to_vec(spec).unwrap());
    let mut frames: Vec<_> = FlightDataEncoderBuilder::new()
        .with_schema(input[0].schema())
        .with_flight_descriptor(Some(descriptor))
        .build(futures_util::stream::iter(input.into_iter().map(Ok)))
        .try_collect()
        .await
        .unwrap();
    if split {
        let descriptor = frames[0].flight_descriptor.take();
        frames.insert(
            0,
            FlightData {
                flight_descriptor: descriptor,
                ..Default::default()
            },
        );
    }
    send(client, frames, token).await
}

async fn send(
    client: &mut Client,
    frames: Vec<FlightData>,
    token: &str,
) -> Result<Vec<RecordBatch>, Status> {
    let mut request = Request::new(futures_util::stream::iter(frames));
    request
        .metadata_mut()
        .insert("authorization", format!("Bearer {token}").parse().unwrap());
    request
        .metadata_mut()
        .insert("x-tidegraph-operation", "sbm_fit".parse().unwrap());
    let response = client.do_exchange(request).await?.into_inner();
    FlightRecordBatchStream::new_from_flight_data(response.map_err(FlightError::Tonic))
        .try_collect()
        .await
        .map_err(Status::from)
}

fn check(batch: &RecordBatch, expected_kernel: &str) {
    let schema = batch.schema();
    let metadata = schema.metadata();
    assert_eq!(metadata["possible_dyads"], "6");
    assert_eq!(metadata["observed_edges"], "2");
    assert_eq!(metadata["group_count"], "4");
    let report: Value = serde_json::from_str(&metadata["execution"]).unwrap();
    assert_eq!(report["plan"]["kernel"], expected_kernel);
    assert_eq!(batch.num_rows(), 10);
    let values = |i| {
        batch
            .column(i)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
    };
    assert_eq!(values(2).as_ref(), &[1, 2, 0, 2, 1, 0, 0, 0, 0, 0]);
    assert_eq!(values(3).as_ref(), &[1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(values(5).as_ref(), &[2, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
    let ps = batch
        .column(4)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(
        ps.iter().collect::<Vec<_>>(),
        vec![
            Some(1.),
            Some(0.5),
            None,
            Some(0.),
            Some(0.),
            None,
            None,
            None,
            None,
            None
        ]
    );
}

#[test]
fn sbm_exchange_is_bound_to_membership_order_and_topology() {
    let svc = TideGraphFlightService::new(Engine::Cpu, None, Some("ops-secret".into()));
    svc.insert_graph("groups", graph(false, false)).unwrap();
    let read = svc
        .auth_manager()
        .create_scoped_token("sbm", "read", &["groups".into()], None)
        .unwrap();
    let mut handle = start_flight_server("127.0.0.1:0", svc.clone()).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let mut client = FlightServiceClient::connect(format!("http://{}", handle.addr()))
            .await
            .unwrap();
        let spec = descriptor(&mut client).await;
        let token = read.raw_token.as_str();
        for split in [true, false] {
            let batches = fit(&mut client, &spec, input(), token, split)
                .await
                .unwrap();
            assert_eq!(batches.len(), 1);
            check(&batches[0], "sbm_analytic_cpu");
        }
        // A standalone command can be echoed on the schema, but the
        // framing must never allow the peer to replace it mid-stream.
        let desc = FlightDescriptor::new_cmd(serde_json::to_vec(&spec).unwrap());
        let mut frames: Vec<_> = FlightDataEncoderBuilder::new()
            .with_schema(input()[0].schema())
            .with_flight_descriptor(Some(desc.clone()))
            .build(futures_util::stream::iter(input().into_iter().map(Ok)))
            .try_collect()
            .await
            .unwrap();
        frames.insert(
            0,
            FlightData {
                flight_descriptor: Some(desc.clone()),
                ..Default::default()
            },
        );
        let echoed = send(&mut client, frames.clone(), token).await.unwrap();
        check(&echoed[0], "sbm_analytic_cpu");
        let mut changed = frames.clone();
        changed[1].flight_descriptor = Some(FlightDescriptor::new_cmd(b"{}".to_vec()));
        frames[2].flight_descriptor = Some(desc);
        for bad in [changed, frames] {
            assert_eq!(
                send(&mut client, bad, token).await.unwrap_err().code(),
                Code::InvalidArgument
            );
        }
        for bad in [
            vec![page(&[0, 1], &[Some(0), Some(0)])],
            vec![page(&[0, 1, 3, 2], &[Some(0), Some(0), Some(1), Some(2)])],
            vec![page(&[0, 1, 2, 3], &[Some(0), None, Some(1), Some(2)])],
            vec![page(&[0, 1, 2, 3], &[Some(0), Some(4), Some(1), Some(2)])],
            vec![input()[0].clone(), input()[0].clone()],
        ] {
            assert_eq!(
                fit(&mut client, &spec, bad, token, false)
                    .await
                    .unwrap_err()
                    .code(),
                Code::InvalidArgument
            );
        }
        for (key, value, code) in [
            ("version", json!(2), Code::InvalidArgument),
            ("method", json!("other"), Code::InvalidArgument),
            ("graph", json!("other"), Code::PermissionDenied),
            ("applied_seq", json!(1), Code::FailedPrecondition),
            ("num_nodes", json!(5), Code::FailedPrecondition),
            ("labels", json!([0]), Code::InvalidArgument),
        ] {
            let mut bad = spec.clone();
            bad[key] = value;
            assert_eq!(
                fit(&mut client, &bad, input(), token, false)
                    .await
                    .unwrap_err()
                    .code(),
                code
            );
        }
        assert_eq!(
            fit(&mut client, &spec, input(), "wrong", false)
                .await
                .unwrap_err()
                .code(),
            Code::Unauthenticated
        );
        let mut gpu = spec.clone();
        gpu["engine"] = json!("gpu");
        assert!(matches!(
            fit(&mut client, &gpu, input(), token, false)
                .await
                .unwrap_err()
                .code(),
            Code::Unimplemented | Code::FailedPrecondition
        ));

        // More than one output page. Empty groups are still represented.
        let mut large = spec.clone();
        large["group_count"] = json!(182);
        let pages = fit(&mut client, &large, input(), token, false)
            .await
            .unwrap();
        assert!(pages.len() >= 2);
        assert_eq!(
            pages.iter().map(RecordBatch::num_rows).sum::<usize>(),
            182 * 183 / 2
        );

        for replacement in [graph(true, false), graph(false, true)] {
            svc.insert_graph("groups", replacement).unwrap();
            assert_ne!(
                descriptor(&mut client).await["snapshot_id"],
                spec["snapshot_id"]
            );
            assert_eq!(
                fit(&mut client, &spec, input(), token, false)
                    .await
                    .unwrap_err()
                    .code(),
                Code::FailedPrecondition
            );
        }
        let dir = tg_core::artifact::staging_dir(&std::env::temp_dir()).unwrap();
        let prefix = dir.join("test");
        graph(false, false).export_ipc(&prefix).unwrap();
        let disk = tg_core::DiskGraphCatalog::scan_ipc(&prefix, 1).unwrap();
        svc.space_manager()
            .mount_disk_catalog("groups", Arc::new(disk), 0)
            .unwrap();
        let disk_spec = descriptor(&mut client).await;
        let batches = fit(&mut client, &disk_spec, input(), token, false)
            .await
            .unwrap();
        check(&batches[0], "sbm_analytic_ooc_stream");
        svc.space_manager().unmount_space("groups").unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    });
    handle.shutdown();
}
