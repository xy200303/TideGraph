//! Local training data. This layer never creates a model or schedules a training step.
mod access;
mod batch;
mod manifest;
mod revisions;
use manifest::BatchRows;
pub use manifest::{
    NodeKeys, NodeTable, SampledRows, TableVersion, TrainingTables, TrainingVersions,
};
pub use revisions::{
    TrainingCheckpoint, TrainingKind, TrainingRevision, TrainingSnapshot, TrainingWriter,
};
mod memory;
mod partitions;
mod prefetch;
pub use partitions::{NeighborPartitions, RemoteNeighborRows};
mod sampler;
pub use prefetch::{NeighborBatches, PrefetchStats};

use crate::{Graph, identity::Snapshot};
use access::Access;
pub use batch::{NeighborBatch, SampleSnapshot};
use memory::Workspace;
use std::sync::Arc;
use tg_core::{CancellationToken, Error, ResourceBudget, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleDirection {
    Incoming,
    Outgoing,
}

/// Each hop gets a maximum count per distinct frontier node. None visits
/// all eligible entries once. The time comparison is inclusive.
#[derive(Clone, Debug)]
pub struct SampleOptions {
    pub direction: SampleDirection,
    pub fanouts: Vec<Option<usize>>,
    pub replacement: bool,
    pub cutoff_ms: Option<i64>,
    pub random_seed: u64,
    /// Per-batch cap after the caller's safety margin. The worker budget
    /// independently enforces its watermark across retained batches.
    pub max_bytes: usize,
    pub cancellation: CancellationToken,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            direction: SampleDirection::Incoming,
            fanouts: vec![None],
            replacement: false,
            cutoff_ms: None,
            random_seed: 0,
            max_bytes: usize::MAX,
            cancellation: CancellationToken::default(),
        }
    }
}

type ExcludedEdges = tg_core::ResultBuffer<(u32, u32)>;

/// Pinned read source. Only an explicit prefetch starts a reader thread.
#[derive(Clone)]
pub struct NeighborSampler {
    access: Access,
    snapshot: Snapshot,
    options: SampleOptions,
    budget: Arc<ResourceBudget>,
    nodes: usize,
    temporal: bool,
    // Clones (including the prefetch reader) pin the same sorted endpoint set.
    excluded: Option<Arc<ExcludedEdges>>,
}

impl Graph {
    pub fn neighbor_sampler(&self, options: SampleOptions) -> Result<NeighborSampler> {
        options.cancellation.check()?;
        let snapshot = Snapshot::of(self)?;
        if options.fanouts.is_empty() || options.fanouts.contains(&Some(0)) {
            return Err(Error::InvalidArgument(
                "each hop needs a positive fanout or all neighbors".into(),
            ));
        }
        if options.cutoff_ms.is_some() && !self.has_timestamps() {
            return Err(Error::InvalidArgument(
                "sampling with a cutoff requires edge timestamps".into(),
            ));
        }
        if self.num_nodes() > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "sampling requires u32 node IDs".into(),
            ));
        }
        Ok(NeighborSampler {
            access: Access::bind(self, options.direction)?,
            snapshot,
            options,
            budget: self.view()?.resource_budget().clone(),
            nodes: self.num_nodes(),
            temporal: self.has_timestamps(),
            excluded: None,
        })
    }
}

impl NeighborSampler {
    /// Return a sampler excluding all parallel entries for the supplied global
    /// (source, destination) pairs on every hop. This is independent of traversal
    /// direction. Include the reverse pairs if they would reveal the same label.
    /// Calls accumulate, so a test split cannot undo a validation split.
    pub fn excluding_edges(&self, pairs: &[(u32, u32)], exclude_reverse: bool) -> Result<Self> {
        self.options.cancellation.check()?;
        let mut next = self.clone();
        if pairs.is_empty() {
            return Ok(next);
        }
        let old: &[(u32, u32)] = self.excluded.as_deref().map_or(&[], |v| v);
        let slots = pairs
            .len()
            .checked_mul(if exclude_reverse { 2 } else { 1 })
            .and_then(|n| n.checked_add(old.len()))
            .ok_or_else(memory::overflow)?;
        // The lookup survives batches. Charge its capacity to this worker, not
        // to a single seed batch. A failed extension leaves old readers intact.
        let mut work = Workspace::new(&self.budget, usize::MAX, 0)?;
        let mut keys = work.vector(slots)?;
        keys.extend_from_slice(old);
        for (i, &(u, v)) in pairs.iter().enumerate() {
            if i.is_multiple_of(4096) {
                self.options.cancellation.check()?;
            }
            if u as usize >= self.nodes || v as usize >= self.nodes {
                return Err(Error::InvalidArgument("excluded edge outside graph".into()));
            }
            keys.push((u, v));
            if exclude_reverse {
                keys.push((v, u));
            }
        }
        keys.sort_unstable();
        keys.dedup();
        self.options.cancellation.check()?;
        next.excluded = Some(Arc::new(work.output(keys)?));
        Ok(next)
    }

    /// Return all seed positions, or fail without changing the requested fanouts.
    pub fn sample(&self, seeds: &[u32]) -> Result<NeighborBatch> {
        self.read(seeds, None)
    }

    fn read(&self, seeds: &[u32], tables: Option<&dyn BatchRows>) -> Result<NeighborBatch> {
        self.validate_seeds(seeds)?;
        let mut work = Workspace::new(
            &self.budget,
            self.options.max_bytes,
            self.access.window_bytes(),
        )?;
        self.read_into(seeds, tables, &mut work)
    }

    fn validate_seeds(&self, seeds: &[u32]) -> Result<()> {
        self.options.cancellation.check()?;
        if seeds.is_empty() || seeds.iter().any(|&u| u as usize >= self.nodes) {
            return Err(Error::InvalidArgument(
                "expected nonempty, in-range sample seeds".into(),
            ));
        }
        Ok(())
    }

    fn read_into(
        &self,
        seeds: &[u32],
        tables: Option<&dyn BatchRows>,
        work: &mut Workspace,
    ) -> Result<NeighborBatch> {
        self.access.verify()?;
        let layers = self.sample_layers(seeds, work)?;
        self.access.verify()?;
        self.options.cancellation.check()?;
        self.assemble(seeds, layers, work, tables)
    }

    /// Retry smaller prefixes only on quota denial. Consume exactly
    /// batch.seed_positions.len() supervision rows, including duplicates.
    pub fn sample_prefix(&self, seeds: &[u32]) -> Result<NeighborBatch> {
        self.prefix(seeds, None)
    }

    /// Require the requested versions before reading adjacency. Features,
    /// labels and split rows participate in the same prefix admission.
    pub fn training_prefix(
        &self,
        seeds: &[u32],
        tables: &TrainingTables<'_>,
        versions: TrainingVersions,
    ) -> Result<NeighborBatch> {
        tables.validate(self, versions)?;
        self.prefix(seeds, Some(tables))
    }

    fn prefix(&self, seeds: &[u32], tables: Option<&dyn BatchRows>) -> Result<NeighborBatch> {
        let mut len = seeds.len();
        loop {
            match self.read(&seeds[..len], tables) {
                Err(Error::BudgetExceeded { .. }) if len > 1 => len = len.div_ceil(2),
                result => return result,
            }
        }
    }
}
