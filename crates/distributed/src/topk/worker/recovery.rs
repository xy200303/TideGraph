//! The live Flight snapshot binds a job number. Persisted row tiles instead
//! bind the typed inputs, kernel, global ID mapping and assigned source range.
//! No transport header or caller-supplied path is part of a persistent key.
use super::{Data, Job, Plan, invalid};
use std::path::Path;
use tg_core::{Result, artifact::Fingerprint};
use tg_runtime::TopKCheckpoints;

pub(super) fn initial(plan: Plan, rank: usize, kernel: &str, labels: &str) -> Result<String> {
    let mut key = Fingerprint::new("tg/flight/top-k/partition/v1");
    key.bytes(Plan { job: 0, ..plan }.identity()?.as_bytes());
    key.bytes(kernel.as_bytes());
    key.bytes(labels.as_bytes());
    key.number(rank as u64);
    // Numeric slices below are hashed directly in their native byte order.
    key.number(u64::from(cfg!(target_endian = "little")));
    Ok(key.finish())
}

pub(super) fn next(previous: &str, seq: usize, data: &Data) -> Result<String> {
    let mut key = Fingerprint::new("tg/flight/top-k/typed-input/v1");
    key.bytes(previous.as_bytes());
    key.number(seq as u64);
    match data {
        Data::Dictionary(idf) => {
            key.bytes(b"idf");
            key.bytes(bytemuck::cast_slice(idf));
        }
        Data::Features(tile) => {
            key.bytes(b"features");
            key.bytes(bytemuck::cast_slice(&tile.indptr));
            key.bytes(bytemuck::cast_slice(&tile.indices));
            key.bytes(bytemuck::cast_slice(&tile.node_weight_sums));
            key.bytes(bytemuck::cast_slice(&tile.degrees));
        }
        Data::Vectors(tile) => {
            key.bytes(b"vectors");
            key.bytes(bytemuck::cast_slice(&tile.normalized_data));
            for &zero in &tile.is_zero_vec {
                key.number(u64::from(zero));
            }
        }
        Data::Rows(..) => return Err(invalid("result page in input fingerprint")),
    }
    Ok(key.finish())
}

impl Job {
    pub(super) fn checkpoints(&self, root: &Path) -> Result<Option<TopKCheckpoints>> {
        let Some(key) = &self.recovery else {
            return Ok(None);
        };
        let mut identity = Fingerprint::new("tg/flight/top-k/committed-rows/v1");
        identity.bytes(key.as_bytes());
        let plan = self.plan;
        TopKCheckpoints::open(root, identity, plan.nodes, plan.tile_nodes, plan.top_k).map(Some)
    }
}
