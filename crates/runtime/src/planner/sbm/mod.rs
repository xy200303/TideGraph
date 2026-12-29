//! The fixed-membership operator binds one immutable graph and one physical
//! implementation. Metadata and budget checks precede any adjacency reads.
mod columns;
use super::{ExecutionPlanner, Graph};
use crate::identity::Snapshot;
use serde::Serialize;
use std::{sync::Arc, time::Instant};
use tg_backend::{
    AnalyticsPlugin, Engine, SbmEntry, SbmEstimates, SbmMembership, SbmMethod,
    resolve_engine_with_source,
};
use tg_core::{CancellationToken, Error, Resident, Resource, Result};
use tg_model::BackingKind;

/// Borrow one group ID per internal node. The binding never keeps topology
/// or device buffers alive, and cannot be reused on a different snapshot.
#[derive(Debug, Clone)]
pub struct SbmGroups<'a> {
    snapshot: Snapshot,
    membership: SbmMembership<'a>,
}

#[derive(Debug, Clone)]
pub struct SbmFitOptions {
    pub method: SbmMethod,
    pub engine: Option<Engine>,
    pub cancellation: CancellationToken,
}

impl SbmFitOptions {
    pub fn new(method: SbmMethod) -> Self {
        Self {
            method,
            engine: None,
            cancellation: CancellationToken::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SbmAccess {
    Resident,
    Chunks,
}

#[derive(Debug, Serialize)]
pub struct SbmPlan {
    pub model: &'static str,
    pub op: &'static str,
    #[serde(flatten)]
    pub binding: super::KernelBinding,
    pub method: SbmMethod,
    pub access: SbmAccess,
    pub nodes: usize,
    pub groups: usize,
    pub logical_edges: usize,
    pub workspace_bytes: usize,
    pub window_bytes: usize,
    pub output_bytes: usize,
    pub peak_bytes: usize,
    pub memory_watermark_pct: u8,
    pub available_bytes: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SbmExecution {
    pub plan: SbmPlan,
    pub solve_us: u128,
    pub chunks_read: usize,
}

#[derive(Debug, Serialize)]
pub struct SbmFitResult {
    #[serde(flatten)]
    estimates: SbmEstimates,
    pub execution: SbmExecution,
    #[serde(skip)]
    _quota: Resident,
}

impl SbmFitResult {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

impl std::ops::Deref for SbmFitResult {
    type Target = SbmEstimates;
    fn deref(&self) -> &SbmEstimates {
        &self.estimates
    }
}

struct BoundSbm {
    plan: SbmPlan,
    entry: SbmEntry,
    _owner: Arc<dyn AnalyticsPlugin>,
}

impl ExecutionPlanner {
    fn bind_sbm(
        &self,
        graph: &Graph,
        groups: &SbmGroups<'_>,
        opts: SbmFitOptions,
    ) -> Result<BoundSbm> {
        opts.cancellation.check()?;
        if !groups.snapshot.matches(&Snapshot::of(graph)?) {
            return Err(Error::InvalidArgument(
                "SBM group mapping belongs to a different graph snapshot".into(),
            ));
        }
        groups.membership.validate_graph(
            graph.num_nodes(),
            graph.is_directed(),
            graph.has_timestamps(),
            graph.num_self_loops(),
        )?;
        let (engine, engine_source) = resolve_engine_with_source(opts.engine)?;
        let disk = graph.as_disk_catalog_arc();
        let (backing, access) = if disk.is_some() {
            (BackingKind::DiskScanned, SbmAccess::Chunks)
        } else {
            (BackingKind::InMemory, SbmAccess::Resident)
        };
        let (owner, kernel, backend_generation) = crate::global_registry().resolve_sbm(
            &engine,
            opts.method,
            backing,
            graph.num_edges(),
            graph.backend_cache(),
        )?;
        let workspace_bytes = (kernel.workspace_bytes)(graph.max_degree()? as usize)?;
        let window_bytes = disk
            .as_ref()
            .map(|d| d.single_window_bytes())
            .transpose()?
            .unwrap_or(0);
        let output_bytes = groups.membership.output_bytes()?;
        let peak_bytes = workspace_bytes
            .checked_add(window_bytes)
            .and_then(|n| n.checked_add(output_bytes))
            .ok_or_else(|| Error::InvalidArgument("SBM peak size overflow".into()))?;
        let plan = SbmPlan {
            model: "sbm",
            op: "sbm_fit",
            binding: super::KernelBinding::new(
                &engine,
                engine_source,
                owner.as_ref(),
                backend_generation,
                kernel.name,
                kernel.contract_version,
            ),
            method: opts.method,
            access,
            nodes: graph.num_nodes(),
            groups: groups.membership.groups(),
            logical_edges: graph.edge_counts().logical,
            workspace_bytes,
            window_bytes,
            output_bytes,
            peak_bytes,
            memory_watermark_pct: self.budget.usage(Resource::Host)?.watermark_pct,
            available_bytes: self.budget.plannable_host_bytes(self.host_headroom())?,
        };
        Ok(BoundSbm {
            plan,
            entry: kernel.entry,
            _owner: owner,
        })
    }

    pub fn explain_sbm_fit(
        &self,
        graph: &Graph,
        groups: &SbmGroups<'_>,
        opts: SbmFitOptions,
    ) -> Result<SbmPlan> {
        Ok(self.bind_sbm(graph, groups, opts)?.plan)
    }

    pub fn run_sbm_fit(
        &self,
        graph: &Graph,
        groups: &SbmGroups<'_>,
        opts: SbmFitOptions,
    ) -> Result<SbmFitResult> {
        let cancel = opts.cancellation.clone();
        let bound = self.bind_sbm(graph, groups, opts)?;
        let plan = bound.plan;
        let quota = self
            .budget
            .reserve_measured(&[(Resource::Host, plan.peak_bytes)], || {
                [(Resource::Host, self.host_headroom().unwrap_or(0))]
            })?;
        cancel.check()?;
        let started = Instant::now();
        let (estimates, chunks_read) = match bound.entry {
            SbmEntry::Csr(solve) => (solve(graph.as_csr()?, groups.membership, &cancel)?, 0),
            SbmEntry::Chunks(solve) => solve(graph.disk_catalog()?, groups.membership, &cancel)?,
        };
        let solve_us = started.elapsed().as_micros();
        cancel.check()?;
        let allocated = estimates.allocated_bytes();
        if allocated > plan.output_bytes {
            return Err(Error::Internal(
                "SBM implementation exceeded its output allowance".into(),
            ));
        }
        estimates.validate(groups.membership, plan.logical_edges, &cancel)?;
        Ok(SbmFitResult {
            estimates,
            execution: SbmExecution {
                plan,
                solve_us,
                chunks_read,
            },
            _quota: quota.into_resident(allocated)?,
        })
    }
}

impl Graph {
    pub fn sbm_groups<'a>(&self, labels: &'a [u32], groups: usize) -> Result<SbmGroups<'a>> {
        Ok(SbmGroups {
            snapshot: Snapshot::of(self)?,
            membership: SbmMembership::new(labels, groups, self.num_nodes())?,
        })
    }

    pub fn sbm_fit(&self, groups: &SbmGroups<'_>, opts: SbmFitOptions) -> Result<SbmFitResult> {
        ExecutionPlanner::for_snapshot(self)?.run_sbm_fit(self, groups, opts)
    }

    pub fn explain_sbm_fit(&self, groups: &SbmGroups<'_>, opts: SbmFitOptions) -> Result<SbmPlan> {
        ExecutionPlanner::for_snapshot(self)?.explain_sbm_fit(self, groups, opts)
    }
}
