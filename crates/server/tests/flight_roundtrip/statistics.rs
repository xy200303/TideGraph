//! Compare Flight results on a live delta snapshot with an independently
//! numbered four-vertex graph. No client or server masking helper is shared.
use super::{authed, query_single_batch};
use arrow_array::{Array, FixedSizeListArray, Float64Array, RecordBatch, StringArray, UInt32Array};
use arrow_flight::{FlightDescriptor, flight_service_client::FlightServiceClient};
use serde_json::{Value, json};
use tg_core::encode_roaring_bitmap;
use tg_runtime::{Engine, ErgmFitOpts, ErgmGofOpts, import_edges};
use tonic::{Code, Request, transport::Channel};

type Client = FlightServiceClient<Channel>;

fn ticket(op: &str, options: Value) -> Value {
    json!({"graph":"tenant1:cmdb","op":op,"engine":"cpu","min_required_seq":12,
        "roaring_mask":encode_roaring_bitmap(&[0,2,3,4]).unwrap(),
        "spec":{"version":1,"covariate_order":"graph_node_id","options":options}})
}

fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<T>()
        .unwrap()
}

fn check_metadata(batch: &RecordBatch, op: &str) {
    let schema = batch.schema();
    let meta = schema.metadata();
    assert_eq!(meta["op"], op);
    assert_eq!(meta["statistics_version"], "1");
    assert_eq!(meta["covariate_order"], "graph_node_id");
    assert_eq!(meta["applied_seq"], "12");
    assert_eq!(meta["graph_num_nodes"], "5");
    assert_eq!(meta["masked"], "true");
    assert_eq!(meta["num_nodes"], "4");
    assert_eq!(meta["num_edges"], "3");
    assert_eq!(meta["result_rows"], batch.num_rows().to_string());
}

fn float(batch: &RecordBatch, name: &str, row: usize, expected: f64) {
    let col = column::<Float64Array>(batch, name);
    assert!(!col.is_null(row));
    let actual = col.value(row);
    assert!(
        (actual - expected).abs() < 1e-10,
        "{name}[{row}]={actual}, expected {expected}"
    );
}

pub(super) async fn verify(client: &mut Client) {
    let reference = import_edges(Some(4), &[(1, 0, 1.), (1, 2, 1.), (2, 3, 1.)], true).unwrap();
    let terms = json!(["edges",{"term":"nodeoutcov","values":[2,99,7,13,43]},{"term":"nodematch","values":[9,9,9,11,11]}]);
    let projected = json!(["edges",{"term":"nodeoutcov","values":[2,7,13,43]},{"term":"nodematch","values":[9,9,11,11]}]);
    let fit = ticket(
        "ergm_fit",
        json!({"terms":terms,"method":"mple","l2_penalty":0.1}),
    );
    let info = client
        .get_flight_info(authed(Request::new(FlightDescriptor::new_cmd(
            serde_json::to_vec(&fit).unwrap(),
        ))))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.total_records, -1);
    let batch = query_single_batch(client, fit.clone()).await.unwrap();
    check_metadata(&batch, "ergm_fit");
    let opts: ErgmFitOpts =
        serde_json::from_value(json!({"terms":projected,"method":"mple","l2_penalty":0.1}))
            .unwrap();
    let local = reference.ergm_fit_on(&opts, Engine::Cpu).unwrap();
    assert_eq!((batch.num_columns(), batch.num_rows()), (10, 3));
    let covariance = column::<FixedSizeListArray>(&batch, "covariance");
    assert_eq!(
        covariance
            .values()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .values()
            .as_ref(),
        local.covariance.as_slice()
    );
    for (i, e) in local.estimates.iter().enumerate() {
        assert_eq!(column::<StringArray>(&batch, "term").value(i), e.name);
        for (name, v) in [
            ("estimate", e.theta),
            ("std_error", e.std_error),
            ("z_score", e.z_score),
            ("p_value", e.p_value),
            ("observed_stat", e.observed_stat),
        ] {
            float(&batch, name, i, v);
        }
        for name in ["mcmc_t_ratio", "mcmc_lag1_autocorr", "mcmc_ess"] {
            assert!(column::<Float64Array>(&batch, name).is_null(i));
        }
    }
    let mut opts = json!({"terms":terms,"theta":[0.1,0.01,-0.5],"nsim":12,"burn_in":20,"interval":3,"mcmc_chains":1,"seed":42});
    let id = batch.schema().metadata()["observation_id"].clone();
    assert_eq!(id.len(), 64);
    let mut pinned = ticket("ergm_gof", opts.clone());
    pinned["spec"]["expected_observation"] = json!(id);
    let mut stale = pinned.clone();
    stale["spec"]["options"]["terms"][1]["values"][1] = json!(77);
    assert_eq!(
        query_single_batch(client, stale).await.unwrap_err().code(),
        Code::FailedPrecondition
    );
    let batch = query_single_batch(client, pinned).await.unwrap();
    opts["terms"] = projected;
    let opts: ErgmGofOpts = serde_json::from_value(opts).unwrap();
    let local = reference.ergm_gof_on(&opts, Engine::Cpu).unwrap();
    check_metadata(&batch, "ergm_gof");
    assert_eq!(batch.schema().metadata()["observation_id"], id);
    assert_eq!(
        (batch.num_columns(), batch.num_rows()),
        (13, local.bins.len())
    );
    for (i, b) in local.bins.iter().enumerate() {
        assert_eq!(
            column::<StringArray>(&batch, "category").value(i),
            b.category
        );
        assert_eq!(column::<StringArray>(&batch, "label").value(i), b.label);
        assert_eq!(
            column::<UInt32Array>(&batch, "bin_index").value(i),
            b.bin_index
        );
        for (name, v) in [
            ("observed", b.observed),
            ("sim_mean", b.sim_mean),
            ("sim_sd", b.sim_sd),
            ("sim_min", b.sim_min),
            ("sim_q025", b.sim_q025),
            ("sim_median", b.sim_median),
            ("sim_q975", b.sim_q975),
            ("sim_max", b.sim_max),
            ("z_score", b.z_score),
            ("p_value", b.p_value),
        ] {
            float(&batch, name, i, v);
        }
    }
    rejects_invalid_requests(client, fit).await;
}

async fn rejects_invalid_requests(client: &mut Client, fit: Value) {
    for (path, value) in [
        ("/op", json!("ergm")),
        ("/spec", fit["spec"]["options"].clone()),
        ("/spec/version", json!(2)),
        ("/spec/covariate_order", json!("mask_order")),
        ("/spec/options/method", json!("auto")),
        ("/spec/options/terms/1/values", json!([2, 7, 13, 43])),
        ("/roaring_mask", json!([])),
        ("/roaring_mask", json!(encode_roaring_bitmap(&[]).unwrap())),
        (
            "/roaring_mask",
            json!(encode_roaring_bitmap(&[0, 1, 5]).unwrap()),
        ),
    ] {
        let mut bad = fit.clone();
        *bad.pointer_mut(path).unwrap() = value;
        let err = query_single_batch(client, bad).await.unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument, "{path}: {err}");
    }
    for bad in [
        json!({"roaring_mask_hex":"01"}),
        json!({"mask":[0,2]}),
        json!({"nodes":[0,2]}),
    ] {
        let mut request = fit.clone();
        request
            .as_object_mut()
            .unwrap()
            .extend(bad.as_object().unwrap().clone());
        assert_eq!(
            query_single_batch(client, request)
                .await
                .unwrap_err()
                .code(),
            Code::InvalidArgument
        );
    }
    let mut unknown = fit.clone();
    unknown["spec"]["options"]["sampling"] = json!(1);
    assert_eq!(
        query_single_batch(client, unknown)
            .await
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
    let mut stale = fit.clone();
    stale["min_required_seq"] = json!(13);
    assert_eq!(
        query_single_batch(client, stale).await.unwrap_err().code(),
        Code::FailedPrecondition
    );
    let mut gpu = fit;
    gpu["engine"] = json!("gpu");
    assert!(matches!(
        query_single_batch(client, gpu).await.unwrap_err().code(),
        Code::Unimplemented | Code::FailedPrecondition
    ));
}
