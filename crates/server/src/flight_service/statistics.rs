//! ERGM Flight v1. Only the transport contract and column encoding live here.
//! Observation, method selection and statistical calculations stay in Rust's
//! shared runtime and solver packages.
use super::{QueryTicket, tg_err_to_status};
use arrow_array::{FixedSizeListArray, Float64Array, RecordBatch, StringArray, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use serde::Deserialize;
use std::{collections::HashMap, sync::Arc};
use tg_runtime::{Engine, ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult, Graph};
use tonic::Status;

const VERSION: u16 = 1;
const ORDER: &str = "graph_node_id";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec<T> {
    version: u16,
    covariate_order: String,
    options: T,
}

pub(super) enum Request {
    Fit(ErgmFitOpts),
    Gof(ErgmGofOpts),
}

fn parse<T: serde::de::DeserializeOwned>(spec: serde_json::Value) -> Result<T, Status> {
    let spec: Spec<T> = serde_json::from_value(spec)
        .map_err(|e| Status::invalid_argument(format!("invalid ERGM spec: {e}")))?;
    if spec.version != VERSION || spec.covariate_order != ORDER {
        return Err(Status::invalid_argument(
            "ERGM requires spec.version=1 and covariate_order=graph_node_id",
        ));
    }
    Ok(spec.options)
}

impl Request {
    /// Move the possibly large covariate columns out before loading topology.
    pub(super) fn take(ticket: &mut QueryTicket) -> Result<Option<Self>, Status> {
        match ticket.op.as_str() {
            "ergm" => {
                return Err(Status::invalid_argument(
                    "use ergm_fit with a versioned spec",
                ));
            }
            "ergm_fit" | "ergm_gof" => {}
            _ => return Ok(None),
        }
        if let Some(field) = ticket.extra.keys().next() {
            return Err(Status::invalid_argument(format!(
                "unknown ERGM ticket field {field}"
            )));
        }
        if !ticket.nodes.is_empty()
            || !ticket.node_keys.is_empty()
            || !ticket.seeds.is_empty()
            || !ticket.seed_keys.is_empty()
        {
            return Err(Status::invalid_argument(
                "ERGM node selection requires a Roaring mask",
            ));
        }
        if ticket.roaring_mask.is_some() && ticket.roaring_mask_hex.is_some()
            || ticket.roaring_mask.as_ref().is_some_and(Vec::is_empty)
            || ticket
                .roaring_mask_hex
                .as_ref()
                .is_some_and(|s| s.trim().is_empty())
        {
            return Err(Status::invalid_argument(
                "provide one nonempty ERGM observation mask or omit both mask fields",
            ));
        }
        let spec = ticket
            .spec
            .take()
            .ok_or_else(|| Status::invalid_argument("missing ERGM spec"))?;
        Ok(Some(if ticket.op == "ergm_fit" {
            Self::Fit(parse(spec)?)
        } else {
            Self::Gof(parse(spec)?)
        }))
    }

    pub(super) fn execute(
        self,
        graph: &Graph,
        engine: Engine,
        mask: Option<&[u8]>,
        applied_seq: i64,
    ) -> Result<RecordBatch, Status> {
        let mut meta = HashMap::from([
            ("statistics_version".to_owned(), VERSION.to_string()),
            ("covariate_order".to_owned(), ORDER.to_owned()),
            ("applied_seq".to_owned(), applied_seq.to_string()),
            ("graph_num_nodes".to_owned(), graph.num_nodes().to_string()),
            ("masked".to_owned(), mask.is_some().to_string()),
        ]);
        match self {
            Self::Fit(opts) => {
                meta.insert("op".into(), "ergm_fit".into());
                let result = match mask {
                    Some(mask) => graph.ergm_fit_masked_on(opts, mask, engine),
                    None => graph.ergm_fit_on(&opts, engine),
                }
                .map_err(tg_err_to_status)?;
                fit_batch(result, meta)
            }
            Self::Gof(opts) => {
                meta.insert("op".into(), "ergm_gof".into());
                let result = match mask {
                    Some(mask) => graph.ergm_gof_masked_on(opts, mask, engine),
                    None => graph.ergm_gof_on(&opts, engine),
                }
                .map_err(tg_err_to_status)?;
                gof_batch(result, meta)
            }
        }
    }
}

fn fit_batch(res: ErgmFitResult, mut meta: HashMap<String, String>) -> Result<RecordBatch, Status> {
    meta.insert("method_used".to_string(), res.method_used);
    meta.insert("is_approximate".to_string(), res.is_approximate.to_string());
    meta.insert("precision_note".to_string(), res.precision_note);
    meta.insert("log_likelihood".to_string(), res.log_likelihood.to_string());
    meta.insert("aic".to_string(), res.aic.to_string());
    meta.insert("bic".to_string(), res.bic.to_string());
    meta.insert("num_nodes".to_string(), res.num_nodes.to_string());
    meta.insert("num_edges".to_string(), res.num_edges.to_string());
    meta.insert(
        "evaluated_dyads".to_string(),
        res.evaluated_dyads.to_string(),
    );
    meta.insert("iterations".to_string(), res.iterations.to_string());
    meta.insert("converged".to_string(), res.converged.to_string());
    meta.insert(
        "degeneracy_warning".to_string(),
        res.degeneracy_warning.to_string(),
    );

    let m = res.estimates.len();
    if m == 0 || m.checked_mul(m) != Some(res.covariance.len()) {
        return Err(Status::internal(
            "ERGM covariance must have one square row per estimate",
        ));
    }
    let width = i32::try_from(m).map_err(|_| Status::resource_exhausted("too many ERGM terms"))?;
    let values = Arc::new(Field::new("item", DataType::Float64, false));
    let matrix = FixedSizeListArray::try_new(
        Arc::clone(&values),
        width,
        Arc::new(Float64Array::from(res.covariance)),
        None,
    )
    .map_err(|e| Status::internal(format!("invalid covariance: {e}")))?;
    meta.insert("result_rows".into(), m.to_string());
    let mut names = Vec::with_capacity(m);
    let mut thetas = Vec::with_capacity(m);
    let mut ses = Vec::with_capacity(m);
    let mut zs = Vec::with_capacity(m);
    let mut ps = Vec::with_capacity(m);
    let mut obs = Vec::with_capacity(m);
    let mut trs: Vec<Option<f64>> = Vec::with_capacity(m);
    let mut lag1s: Vec<Option<f64>> = Vec::with_capacity(m);
    let mut ess_vec: Vec<Option<f64>> = Vec::with_capacity(m);
    for est in res.estimates {
        names.push(est.name);
        thetas.push(est.theta);
        ses.push(est.std_error);
        zs.push(est.z_score);
        ps.push(est.p_value);
        obs.push(est.observed_stat);
        trs.push(est.mcmc_t_ratio);
        lag1s.push(est.mcmc_lag1_autocorr);
        ess_vec.push(est.mcmc_ess);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("term", DataType::Utf8, false),
            Field::new("estimate", DataType::Float64, false),
            Field::new("std_error", DataType::Float64, false),
            Field::new("z_score", DataType::Float64, false),
            Field::new("p_value", DataType::Float64, false),
            Field::new("observed_stat", DataType::Float64, false),
            Field::new("mcmc_t_ratio", DataType::Float64, true),
            Field::new("mcmc_lag1_autocorr", DataType::Float64, true),
            Field::new("mcmc_ess", DataType::Float64, true),
            Field::new("covariance", DataType::FixedSizeList(values, width), false),
        ])
        .with_metadata(meta),
    );
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(names)),
            Arc::new(Float64Array::from(thetas)),
            Arc::new(Float64Array::from(ses)),
            Arc::new(Float64Array::from(zs)),
            Arc::new(Float64Array::from(ps)),
            Arc::new(Float64Array::from(obs)),
            Arc::new(Float64Array::from(trs)),
            Arc::new(Float64Array::from(lag1s)),
            Arc::new(Float64Array::from(ess_vec)),
            Arc::new(matrix),
        ],
    )
    .map_err(|e| Status::internal(format!("ERGM RecordBatch construction failed: {e}")))
}

fn gof_batch(res: ErgmGofResult, mut meta: HashMap<String, String>) -> Result<RecordBatch, Status> {
    meta.insert("nsim".to_string(), res.nsim.to_string());
    meta.insert("burn_in".to_string(), res.burn_in.to_string());
    meta.insert("interval".to_string(), res.interval.to_string());
    meta.insert("num_nodes".to_string(), res.num_nodes.to_string());
    meta.insert("num_edges".to_string(), res.num_edges.to_string());
    meta.insert("is_directed".to_string(), res.is_directed.to_string());
    meta.insert("is_approximate".to_string(), res.is_approximate.to_string());
    meta.insert("precision_note".to_string(), res.precision_note);
    meta.insert(
        "max_model_abs_t_ratio".to_string(),
        res.max_model_abs_t_ratio.to_string(),
    );
    meta.insert("min_p_value".to_string(), res.min_p_value.to_string());
    meta.insert("pass_rate_05".to_string(), res.pass_rate_05.to_string());

    let m = res.bins.len();
    meta.insert("result_rows".into(), m.to_string());
    let mut cats = Vec::with_capacity(m);
    let mut labels = Vec::with_capacity(m);
    let mut idxs = Vec::with_capacity(m);
    let mut obs = Vec::with_capacity(m);
    let mut means = Vec::with_capacity(m);
    let mut sds = Vec::with_capacity(m);
    let mut mins = Vec::with_capacity(m);
    let mut q025s = Vec::with_capacity(m);
    let mut medians = Vec::with_capacity(m);
    let mut q975s = Vec::with_capacity(m);
    let mut maxs = Vec::with_capacity(m);
    let mut zs = Vec::with_capacity(m);
    let mut ps = Vec::with_capacity(m);
    for b in res.bins {
        cats.push(b.category);
        labels.push(b.label);
        idxs.push(b.bin_index);
        obs.push(b.observed);
        means.push(b.sim_mean);
        sds.push(b.sim_sd);
        mins.push(b.sim_min);
        q025s.push(b.sim_q025);
        medians.push(b.sim_median);
        q975s.push(b.sim_q975);
        maxs.push(b.sim_max);
        zs.push(b.z_score);
        ps.push(b.p_value);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("category", DataType::Utf8, false),
            Field::new("label", DataType::Utf8, false),
            Field::new("bin_index", DataType::UInt32, false),
            Field::new("observed", DataType::Float64, false),
            Field::new("sim_mean", DataType::Float64, false),
            Field::new("sim_sd", DataType::Float64, false),
            Field::new("sim_min", DataType::Float64, false),
            Field::new("sim_q025", DataType::Float64, false),
            Field::new("sim_median", DataType::Float64, false),
            Field::new("sim_q975", DataType::Float64, false),
            Field::new("sim_max", DataType::Float64, false),
            Field::new("z_score", DataType::Float64, false),
            Field::new("p_value", DataType::Float64, false),
        ])
        .with_metadata(meta),
    );
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(cats)),
            Arc::new(StringArray::from(labels)),
            Arc::new(UInt32Array::from(idxs)),
            Arc::new(Float64Array::from(obs)),
            Arc::new(Float64Array::from(means)),
            Arc::new(Float64Array::from(sds)),
            Arc::new(Float64Array::from(mins)),
            Arc::new(Float64Array::from(q025s)),
            Arc::new(Float64Array::from(medians)),
            Arc::new(Float64Array::from(q975s)),
            Arc::new(Float64Array::from(maxs)),
            Arc::new(Float64Array::from(zs)),
            Arc::new(Float64Array::from(ps)),
        ],
    )
    .map_err(|e| Status::internal(format!("ERGM GOF RecordBatch construction failed: {e}")))
}
