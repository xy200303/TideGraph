//! Local immutable node tables. Values stay borrowed, only the ID permutation
//! and rows for sampled nodes occupy TG-owned buffers.
use super::{Graph, NeighborSampler, Snapshot, Workspace, memory::overflow};
use tg_core::{CancellationToken, Error, Result, ResultBuffer};

/// Row keys belong to the pinned graph. Never infer a join from row counts.
pub enum NodeKeys<'a> {
    Global(&'a [u32]),
    Names(&'a [&'a str]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableVersion {
    pub revision: u64,
    /// Upper bound on input time, including any source of a derived feature.
    /// None means unknown and is rejected for time-constrained requests.
    pub through_ms: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingVersions {
    pub features: TableVersion,
    pub labels: TableVersion,
    pub split: TableVersion,
}

pub struct NodeTable<'a, T> {
    snapshot: Snapshot,
    version: TableVersion,
    indices: ResultBuffer<u32>,
    width: usize,
    values: &'a [T],
}

pub struct TrainingTables<'a> {
    pub features: NodeTable<'a, f32>,
    pub labels: NodeTable<'a, i64>,
    pub split: NodeTable<'a, u8>,
}

pub struct SampledRows {
    pub versions: TrainingVersions,
    pub(super) pin: Option<std::sync::Arc<super::revisions::Pin>>,
    pub features: ResultBuffer<f32>,
    pub feature_width: usize,
    pub labels: ResultBuffer<i64>,
    pub split: ResultBuffer<u8>,
}

impl std::fmt::Debug for SampledRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampledRows")
            .field("rows", &self.labels.len())
            .field("feature_width", &self.feature_width)
            .field("pinned", &self.pin.is_some())
            .finish_non_exhaustive()
    }
}

impl SampledRows {
    /// Durable checkpoint for partition-backed data, absent for borrowed tables.
    pub fn checkpoint(&self) -> Option<&super::TrainingCheckpoint> {
        self.pin.as_ref().map(|pin| &pin.checkpoint)
    }
}

pub(super) trait BatchRows {
    fn gather(
        &self,
        ids: &[u32],
        work: &mut Workspace,
        cancel: &CancellationToken,
    ) -> Result<SampledRows>;
}

fn invalid_keys() -> Error {
    Error::InvalidArgument("node table IDs must match the graph exactly once".into())
}

impl Graph {
    /// Validate a dense, caller-owned row-major table before any sampling.
    /// Named keys require a resident name dictionary. Disk callers bind by
    /// global ID to avoid a hidden scan and materialization of all names.
    pub fn bind_node_table<'a, T: Copy>(
        &self,
        keys: NodeKeys<'_>,
        values: &'a [T],
        width: usize,
        version: TableVersion,
    ) -> Result<NodeTable<'a, T>> {
        let snapshot = Snapshot::of(self)?;
        let n = self.num_nodes();
        if n > u32::MAX as usize || width == 0 || n.checked_mul(width) != Some(values.len()) {
            return Err(Error::InvalidArgument(
                "invalid node table dimensions".into(),
            ));
        }
        let view = self.view()?;
        let mut work = Workspace::new(view.resource_budget(), usize::MAX, 0)?;
        let mut indices = work.vector::<u32>(n)?;
        indices.resize(n, u32::MAX);
        match keys {
            NodeKeys::Global(keys) => {
                if keys.len() != n {
                    return Err(invalid_keys());
                }
                for (row, &node) in keys.iter().enumerate() {
                    let slot = indices.get_mut(node as usize).ok_or_else(invalid_keys)?;
                    if *slot != u32::MAX {
                        return Err(invalid_keys());
                    }
                    *slot = row as u32;
                }
            }
            NodeKeys::Names(keys) => {
                let names = self
                    .as_csr()?
                    .node_names
                    .as_ref()
                    .ok_or_else(invalid_keys)?;
                if names.len() != n || keys.len() != n {
                    return Err(invalid_keys());
                }
                let mut order = work.vector(n)?;
                order.extend(0..n as u32);
                order.sort_unstable_by_key(|&row| keys[row as usize]);
                let mut used = work.vector(n)?;
                used.resize(n, 0_u8);
                for (slot, name) in indices.iter_mut().zip(names) {
                    let pos = order
                        .binary_search_by_key(&name.as_str(), |&row| keys[row as usize])
                        .map_err(|_| invalid_keys())?;
                    if used[pos] != 0 {
                        return Err(invalid_keys());
                    }
                    used[pos] = 1;
                    *slot = order[pos];
                }
            }
        }
        Ok(NodeTable {
            snapshot,
            version,
            indices: work.output(indices)?,
            width,
            values,
        })
    }
}

impl<T: Copy> NodeTable<'_, T> {
    fn validate(&self, sampler: &NeighborSampler, expected: TableVersion) -> Result<()> {
        if !self.snapshot.matches(&sampler.snapshot) || self.version != expected {
            return Err(Error::InvalidArgument(
                "node table version or graph snapshot mismatch".into(),
            ));
        }
        if let Some(cutoff) = sampler.options.cutoff_ms
            && self.version.through_ms.is_none_or(|time| time > cutoff)
        {
            return Err(Error::InvalidArgument(
                "node table visibility exceeds sample cutoff or is unknown".into(),
            ));
        }
        Ok(())
    }

    fn gather(
        &self,
        ids: &[u32],
        work: &mut Workspace,
        cancel: &CancellationToken,
    ) -> Result<ResultBuffer<T>> {
        let mut rows = work.vector(ids.len().checked_mul(self.width).ok_or_else(overflow)?)?;
        for (i, &id) in ids.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.check()?;
            }
            let start = self.indices[id as usize] as usize * self.width;
            rows.extend_from_slice(&self.values[start..start + self.width]);
        }
        work.output(rows)
    }
}

impl TrainingTables<'_> {
    pub(super) fn validate(
        &self,
        sampler: &NeighborSampler,
        versions: TrainingVersions,
    ) -> Result<()> {
        self.features.validate(sampler, versions.features)?;
        self.labels.validate(sampler, versions.labels)?;
        self.split.validate(sampler, versions.split)?;
        if self.labels.width != 1 || self.split.width != 1 {
            return Err(Error::InvalidArgument(
                "labels and split must be scalar columns".into(),
            ));
        }
        Ok(())
    }
}
impl BatchRows for TrainingTables<'_> {
    fn gather(
        &self,
        ids: &[u32],
        work: &mut Workspace,
        cancel: &CancellationToken,
    ) -> Result<SampledRows> {
        Ok(SampledRows {
            pin: None,
            versions: TrainingVersions {
                features: self.features.version,
                labels: self.labels.version,
                split: self.split.version,
            },
            features: self.features.gather(ids, work, cancel)?,
            feature_width: self.features.width,
            labels: self.labels.gather(ids, work, cancel)?,
            split: self.split.gather(ids, work, cancel)?,
        })
    }
}
