//! Remote synchronous pull. Workers retain scores, fetch only the fixed
//! boundary gather lists, and reduce scalar partials in partition order.
mod batch;
mod checkpoint;
mod coordinator;
mod exchange;
pub(crate) use exchange::Exchange;
mod hits;
mod kernel;
pub(crate) use hits::{hits_rounds, inproc_hits};
mod local;
use kernel::BoundPull;
pub(crate) use local::inproc;
mod routes;
mod seeds;
pub(crate) use seeds::Seeds;
#[cfg(test)]
mod tests;
mod worker;

use crate::memory::reserve;
use serde::{Deserialize, Serialize};
use tg_core::{Error, Result};

#[derive(Debug)]
struct PullInput {
    mode: PullStepMode,
    alpha: f32,
    beta_base: f32,
    mirror_values: tg_core::WorkspaceBuffer<f32>,
    owned_values: tg_core::ResultBuffer<f32>,
    owned_teleport: Option<tg_core::ResultBuffer<f32>>,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum PullStepMode {
    PageRank,
    Eigenvector,
    Katz,
}

pub(crate) use batch::{PAGE_ROWS, page_range};
pub(crate) use coordinator::{Job, PullSpec};
pub(crate) use routes::{PeerSet, Routes};
pub(crate) use worker::Workers;

const VERSION: u16 = 3;

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("distributed pull: {reason}"))
}

fn zero(counter: &u64) -> bool {
    *counter == 0
}

/// Counters for successful pull phases. Boundary batches count one per
/// local gather group or one per remote page. Groups and 32-bit payloads
/// include in-process reads. Only peer fields count actual Flight exchanges.
/// Peer requests and encoded bytes include retries seen by the consumer.
/// Coordinator traffic (including shard installation) is in ClusterHandle::stats.
#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct PullStats {
    #[serde(skip_serializing_if = "zero")]
    pub rounds: u64,
    /// Number of completed in-process pull jobs using unequal owner intervals.
    #[serde(skip_serializing_if = "zero")]
    pub nonuniform_jobs: u64,
    /// Largest incoming edge count of one in-process pull shard.
    #[serde(skip_serializing_if = "zero")]
    pub max_shard_in_edges: u64,
    #[serde(skip_serializing_if = "zero")]
    pub boundary_batches: u64,
    #[serde(skip_serializing_if = "zero")]
    pub boundary_value_bytes: u64,
    #[serde(skip_serializing_if = "zero")]
    pub peer_requests: u64,
    #[serde(skip_serializing_if = "zero")]
    pub peer_tx_bytes: u64,
    #[serde(skip_serializing_if = "zero")]
    pub peer_rx_bytes: u64,
    #[serde(skip_serializing_if = "zero")]
    pub teleport_pages: u64,
    #[serde(skip_serializing_if = "zero")]
    pub checkpoint_pages: u64,
    #[serde(skip_serializing_if = "zero")]
    pub restored_pages: u64,
    #[serde(skip_serializing_if = "zero")]
    pub teleport_bytes: u64,
    #[serde(skip_serializing_if = "zero")]
    pub checkpoint_bytes: u64,
    #[serde(skip_serializing_if = "zero")]
    pub restored_bytes: u64,
    #[serde(skip_serializing_if = "zero")]
    pub result_bytes: u64,
}

impl PullStats {
    pub(crate) fn merge(&mut self, delta: Self) {
        self.rounds += delta.rounds;
        self.nonuniform_jobs += delta.nonuniform_jobs;
        self.max_shard_in_edges = self.max_shard_in_edges.max(delta.max_shard_in_edges);
        self.boundary_batches += delta.boundary_batches;
        self.boundary_value_bytes += delta.boundary_value_bytes;
        self.peer_requests += delta.peer_requests;
        self.peer_tx_bytes += delta.peer_tx_bytes;
        self.peer_rx_bytes += delta.peer_rx_bytes;
        self.teleport_pages += delta.teleport_pages;
        self.checkpoint_pages += delta.checkpoint_pages;
        self.restored_pages += delta.restored_pages;
        self.teleport_bytes += delta.teleport_bytes;
        self.checkpoint_bytes += delta.checkpoint_bytes;
        self.restored_bytes += delta.restored_bytes;
        self.result_bytes += delta.result_bytes;
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct Column {
    version: u16,
    job: u64,
    rank: usize,
    round: u32,
    kind: Kind,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
enum Kind {
    Prepare {
        mode: PullStepMode,
        alpha: f32,
        personalized: bool,
        checkpoint: bool,
        // Only the sources the recipient actually depends on.
        owners: Vec<(usize, String)>,
    },
    PrepareHits {
        owners: Vec<(usize, String)>,
        hub_owners: Vec<(usize, String)>,
    },
    Authorities(usize),
    Teleport(usize),
    Restore(usize),
    Boundary {
        destination: usize,
        slots: String,
        page: usize,
    },
    Export(usize),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    version: u16,
    rank: usize,
    round: u32,
    action: Action,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Action {
    Read(Kind),
    CommitRestore,
    Step { beta: f32 },
    Normalize { norm: f32 },
    ScaleHits { inverse: f32 },
}

#[derive(Serialize, Deserialize)]
struct Ready {
    identity: Option<String>,
    dangling: f64,
}

#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize)]
struct Report {
    l1: f64,
    l2_sq: f64,
    dangling: f64,
    traffic: PullStats,
}

impl Report {
    fn norm(&self) -> Result<f32> {
        let norm = self.l2_sq.sqrt() as f32;
        if !norm.is_finite() {
            return Err(invalid("pull norm exceeds f32 range"));
        }
        Ok(norm)
    }
}

// Count distinct in-process owners once per shard. The epoch array
// replaces per-shard copies of global mirror IDs and their positions.
fn owner_count(ids: &[u32], width: usize, seen: &mut [usize], epoch: usize) -> usize {
    let mut count = 0;
    for &id in ids {
        let mark = &mut seen[id as usize / width];
        if *mark != epoch {
            *mark = epoch;
            count += 1;
        }
    }
    count
}

fn base(
    mode: PullStepMode,
    alpha: f32,
    beta: f32,
    personalized: bool,
    n: usize,
    dangling: f64,
) -> f32 {
    match mode {
        PullStepMode::PageRank => {
            let value = 1. - alpha + alpha * dangling as f32;
            if personalized {
                value
            } else {
                value / n as f32
            }
        }
        PullStepMode::Katz => beta,
        PullStepMode::Eigenvector => 0.,
    }
}
