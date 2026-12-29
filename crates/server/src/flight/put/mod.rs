//! Authenticated Arrow Flight `DoPut` edge imports, delta appends, and targeted removals.
#![allow(clippy::result_large_err)]

mod delta;
mod removals;
mod upload;

use crate::flight::ticket::default_true;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Upload {
    Edges(Box<PutEdgesSpec>),
    Remove(removals::Spec),
}

impl From<PutEdgesSpec> for Upload {
    fn from(spec: PutEdgesSpec) -> Self {
        Self::Edges(Box::new(spec))
    }
}

/// Limit decoded pages held at once. Deltas and attribute projections retain all pages.
pub(super) const MAX_DOPUT_BUFFERED_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PutEdgesSpec {
    pub(super) name: String,
    pub(super) mode: Option<String>,
    pub(super) expected_rows: Option<usize>,
    pub(super) chunk_nodes: Option<usize>,
    pub(super) host_limit_bytes: Option<usize>,
    pub(super) scratch_limit_bytes: Option<usize>,
    pub(super) retain_extra_properties: Option<bool>,
    #[serde(default = "default_true")]
    pub(super) directed: bool,
    #[serde(default)]
    pub(super) append: bool,
    #[serde(default)]
    pub(super) seq_id: Option<i64>,
    #[serde(default)]
    pub(super) src_col: Option<String>,
    #[serde(default)]
    pub(super) dst_col: Option<String>,
    #[serde(default)]
    pub(super) weight_col: Option<String>,
    #[serde(default)]
    pub(super) timestamp_col: Option<String>,
    #[serde(default)]
    pub(super) edge_type_col: Option<String>,
    #[serde(default)]
    pub(super) edge_seq_id_col: Option<String>,
    #[serde(default)]
    pub(super) num_nodes_hint: Option<usize>,
}
