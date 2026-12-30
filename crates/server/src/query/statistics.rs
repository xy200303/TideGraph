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

const VERSION: u16 = 1;
const ORDER: &str = "graph_node_id";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec<T> {
    version: u16,
    covariate_order: String,
    options: T,
}

pub(crate) enum Request {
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

    pub(crate) fn execute(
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
            Self::Gof(opts) => {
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
