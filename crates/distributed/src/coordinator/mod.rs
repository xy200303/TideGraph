//! Distributed job installation, bounded control fan-out, and automatic remote lease cleanup.

mod cleanup;
mod install;
mod superstep;

pub(crate) use cleanup::{RemoteJobGuard, controls};
pub(crate) use superstep::{fanout_items, fanout_peers, next_job_id, symmetric_peers};
