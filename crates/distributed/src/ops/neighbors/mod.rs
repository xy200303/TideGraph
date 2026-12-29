//! Synchronous integer columns on a symmetric neighborhood. Workers keep
//! two owned generations so a slow peer can finish its previous-round read.
mod kernel;
mod page;
mod peel;
mod worker;
pub(crate) use page::{Action, Request, Values, serve};
use serde::{Deserialize, Serialize};
use tg_core::Error;
pub(crate) use worker::Worker;

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("distributed neighbors: {reason}"))
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) enum Algorithm {
    Core,
    Labels,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Report {
    pub changed: u64,
    pub internal: f64,
    pub stats: crate::PullStats,
}
