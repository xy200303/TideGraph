//! Typed ERGM request extraction and execution binding over Flight tickets.
#![allow(clippy::result_large_err)]

use crate::error::tg_err_to_status;
use crate::flight::statistics::{fit_batch, gof_batch};
use crate::flight::ticket::QueryTicket;
use arrow_array::RecordBatch;
use serde::Deserialize;
use std::collections::HashMap;
use tg_runtime::{Engine, ErgmFitOpts, ErgmGofOpts, Graph};
use tonic::Status;

use crate::flight::statistics::STATISTICS_VERSION;
const ORDER: &str = "graph_node_id";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec<T> {
    version: u16,
    covariate_order: String,
    options: T,
    #[serde(default)]
    expected_observation: Option<String>,
}

pub(crate) struct Request {
    operation: Operation,
    expected: Option<String>,
}

enum Operation {
    Fit(ErgmFitOpts),
    Gof(ErgmGofOpts),
}

fn parse<T: serde::de::DeserializeOwned>(spec: serde_json::Value) -> Result<Spec<T>, Status> {
    let spec: Spec<T> = serde_json::from_value(spec)
        .map_err(|e| Status::invalid_argument(format!("invalid ERGM spec: {e}")))?;
    if spec.version != STATISTICS_VERSION || spec.covariate_order != ORDER {
        return Err(Status::invalid_argument(
            "ERGM requires the supported statistics spec and covariate_order=graph_node_id",
        ));
    }
    if spec
        .expected_observation
        .as_ref()
        .is_some_and(|value| value.len() != 64 || !value.bytes().all(|c| c.is_ascii_hexdigit()))
    {
        return Err(Status::invalid_argument("invalid observation identity"));
    }
    Ok(spec)
}

impl Request {
    /// Move the possibly large covariate columns out before loading topology.
    pub(crate) fn take(ticket: &mut QueryTicket) -> Result<Option<Self>, Status> {
        match ticket.op.as_str() {
            "ergm" => {
                return Err(Status::invalid_argument(
                    "use ergm_fit with a versioned spec",
                ));
            }
            "ergm_fit" | "ergm_gof" => {}
            _ => return Ok(None),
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
            let parsed = parse(spec)?;
            Self {
                operation: Operation::Fit(parsed.options),
                expected: parsed.expected_observation,
            }
        } else {
            let parsed = parse(spec)?;
            Self {
                operation: Operation::Gof(parsed.options),
                expected: parsed.expected_observation,
            }
        }))
    }

    pub(crate) fn execute(
        self,
        graph: &Graph,
        engine: Engine,
        mask: Option<&[u8]>,
        applied_seq: i64,
        graph_name: &str,
    ) -> Result<RecordBatch, Status> {
        // Pin the original population before mask projection. A changed
        // term, reordered column or different graph with the same seq is stale.
        let mut digest = tg_core::artifact::Fingerprint::new("tg/flight-ergm-observation/v1");
        digest.bytes(graph_name.as_bytes());
        digest.bytes(&applied_seq.to_le_bytes());
        let snapshot = graph
            .snapshot_fingerprint(&tg_core::CancellationToken::default())
            .map_err(tg_err_to_status)?;
        digest.bytes(snapshot.as_bytes());
        digest.bytes(mask.unwrap_or_default());
        let terms = match &self.operation {
            Operation::Fit(options) => &options.terms,
            Operation::Gof(options) => &options.terms,
        };
        digest.ordered_json(terms).map_err(tg_err_to_status)?;
        let observation = digest.finish();
        if self
            .expected
            .as_ref()
            .is_some_and(|key| key != &observation)
        {
            return Err(Status::failed_precondition("ERGM observation changed"));
        }
        let mut meta = HashMap::from([
            ("observation_id".into(), observation),
            (
                "statistics_version".to_owned(),
                STATISTICS_VERSION.to_string(),
            ),
            ("covariate_order".to_owned(), ORDER.to_owned()),
            ("applied_seq".to_owned(), applied_seq.to_string()),
            ("graph_num_nodes".to_owned(), graph.num_nodes().to_string()),
            ("masked".to_owned(), mask.is_some().to_string()),
        ]);
        match self.operation {
            Operation::Fit(opts) => {
                meta.insert("op".into(), "ergm_fit".into());
                let run_opts = tg_runtime::ErgmOptions::new().with_engine(engine);
                let outcome = match mask {
                    Some(mask) => graph.ergm_fit_masked_with(opts, mask, run_opts),
                    None => graph.ergm_fit_with(&opts, run_opts),
                }
                .map_err(tg_err_to_status)?;
                meta.insert(
                    "backend".into(),
                    outcome.execution.plan.binding.backend.clone(),
                );
                meta.insert(
                    "kernel".into(),
                    outcome.execution.plan.binding.kernel.to_string(),
                );
                meta.insert(
                    "execution".into(),
                    outcome.execution.to_json().map_err(tg_err_to_status)?,
                );
                fit_batch(outcome.into_inner(), meta)
            }
            Operation::Gof(opts) => {
                meta.insert("op".into(), "ergm_gof".into());
                let run_opts = tg_runtime::ErgmOptions::new().with_engine(engine);
                let outcome = match mask {
                    Some(mask) => graph.ergm_gof_masked_with(opts, mask, run_opts),
                    None => graph.ergm_gof_with(&opts, run_opts),
                }
                .map_err(tg_err_to_status)?;
                meta.insert(
                    "backend".into(),
                    outcome.execution.plan.binding.backend.clone(),
                );
                meta.insert(
                    "kernel".into(),
                    outcome.execution.plan.binding.kernel.to_string(),
                );
                meta.insert(
                    "execution".into(),
                    outcome.execution.to_json().map_err(tg_err_to_status)?,
                );
                gof_batch(outcome.into_inner(), meta)
            }
        }
    }
}
