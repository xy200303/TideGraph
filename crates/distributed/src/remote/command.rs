//! Shared by the Rust SDK and the Flight service. Removals have no mount
//! descriptor's "name", so an older service cannot interpret one as a graph.
use serde::{Deserialize, Serialize};

pub const VERSION: u16 = 1;
pub const EDIT_SNAPSHOT: &str = "edit_snapshot";
pub const REMOVE_EDGES: &str = "remove_edges_by_id";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inspect {
    pub version: u16,
    pub space_id: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Removal {
    pub op: String,
    pub version: u16,
    pub space_id: String,
    pub parent_revision: String,
    pub seq_id: i64,
    pub expected_rows: usize,
    pub host_limit_bytes: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EditSnapshot {
    pub space_id: String,
    pub revision: String,
    pub applied_seq: i64,
    pub num_nodes: usize,
    pub directed: bool,
}
