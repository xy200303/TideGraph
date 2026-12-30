//! Bind a solver once. Explanations own no buffers, execution admits a fresh peak.
use super::{ExecutionPlanner, Graph};
use serde::Serialize;
use std::{sync::Arc, time::Instant};
use tg_backend::{
    AnalyticsPlugin, BackendTier, Engine, ForestEdge, MstAlgorithm, MstEntry, MstKernel,
    mst::forest_bytes, resolve_engine_with_source,
};
use tg_core::{
    Error, ExecutionWork, Resource, Result, ResultBuffer, WorkspaceLease,
    catalog::MaterializationPlan,
};
use tg_model::BackingKind;

#[derive(Clone, Debug, Default)]
pub struct MstOptions {
    pub algorithm: Option<MstAlgorithm>,
    pub engine: Option<Engine>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MstAccess {
    Resident,
    Chunks,
    Materialize,
}

#[derive(Debug, Serialize)]
pub struct MstPlan {
    #[serde(flatten)]
    pub binding: super::KernelBinding,
    pub algorithm: MstAlgorithm,
    pub requested_algorithm: Option<MstAlgorithm>,
    pub access: MstAccess,
    pub nodes: usize,
    pub entries: usize,
    pub directed_input: bool,
    pub workspace_bytes: usize,
    pub output_bytes: usize,
    /// None for a native input layout. A refused conversion remains inspectable.
    pub conversion: Option<MaterializationPlan>,
    pub window_bytes: usize,
    pub conversion_workspace_bytes: usize,
    /// Additional arrays only. The input graph is already resident or mounted.
    pub peak_bytes: usize,
    pub memory_watermark_pct: u8,
    pub available_bytes: Option<usize>,
}

impl MstPlan {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

#[derive(Debug, Serialize)]
pub struct MstExecution {
    pub plan: MstPlan,
    pub actual_algorithm: MstAlgorithm,
    pub actual_kernel: &'static str,
    pub work: ExecutionWork,
    pub passes: usize,
    pub chunks_read: usize,
    pub conversion_us: u128,
    pub solve_us: u128,
}

impl MstExecution {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

#[derive(Debug)]
pub struct MinimumSpanningForest {
    edges: ResultBuffer<ForestEdge>,
    pub execution: MstExecution,
}

impl MinimumSpanningForest {
    /// Transfer the allocation to the caller's own memory accounting.
    pub fn into_edges(self) -> Vec<ForestEdge> {
        self.edges.into_vec()
    }
}

impl std::ops::Deref for MinimumSpanningForest {
    type Target = [ForestEdge];
    fn deref(&self) -> &Self::Target {
        &self.edges
    }
}

struct BoundMst {
    plan: MstPlan,
    entry: MstEntry,
    // A concurrent unregister must not unload the selected implementation.
    owner: Arc<dyn AnalyticsPlugin>,
}

impl ExecutionPlanner {
    fn bind_mst(&self, graph: &Graph, opts: MstOptions) -> Result<BoundMst> {
        let algorithm = opts.algorithm.unwrap_or_default();
        let (engine, engine_source) = resolve_engine_with_source(opts.engine)?;
        let catalog = graph.as_disk_catalog_arc();
        let backing = if catalog.is_some() {
            BackingKind::DiskScanned
        } else {
            BackingKind::InMemory
        };
        let nodes = graph.num_nodes();
        let entries = graph.num_edges();
        let (
            owner,
            MstKernel {
                contract_version,
                entry,
                name,
                workspace_bytes,
                ..
            },
            backend_generation,
        ) = crate::global_registry().resolve_mst(
            &engine,
            algorithm,
            backing,
            entries,
            graph.backend_cache(),
        )?;
        if graph.needs_csr_compaction() {
            return Err(Error::BackendUnsupported {
                backend: owner.name().into(),
                algorithm: "mst".into(),
                reason: "compact pending updates before MST to avoid an unbudgeted snapshot".into(),
            });
        }
        let (access, conversion, window_bytes) = match (&catalog, entry) {
            (None, MstEntry::Csr(_)) => (MstAccess::Resident, None, 0),
            (Some(disk), MstEntry::Chunks(_)) => (
                MstAccess::Chunks,
                None,
                if nodes < 2 || entries == 0 {
                    0
                } else {
                    disk.chunk_window_bytes()?
                },
            ),
            (Some(disk), MstEntry::Csr(_)) => (
                MstAccess::Materialize,
                Some(disk.plan_materialization()?),
                disk.chunk_window_bytes()?,
            ),
            (None, MstEntry::Chunks(_)) => {
                return Err(Error::Internal("MST requires a chunk catalog".into()));
            }
        };
        let workspace_bytes = workspace_bytes(nodes, entries)?;
        let output_bytes = forest_bytes(nodes, entries)?;
        let overflow = || Error::InvalidArgument("MST peak size overflow".into());
        let solve = workspace_bytes
            .checked_add(output_bytes)
            .ok_or_else(overflow)?;
        // Materialization ends before sort begins. Chunked rounds keep their window live.
        let conversion_workspace_bytes = match (&catalog, access) {
            (Some(disk), MstAccess::Materialize) => disk.materialization_workspace()?.0,
            _ => 0,
        };
        let peak_bytes = if let Some(csr) = conversion {
            csr.required_bytes
                .checked_add(solve.max(conversion_workspace_bytes))
        } else {
            solve.checked_add(window_bytes)
        }
        .ok_or_else(overflow)?;
        let host = self.budget.usage(Resource::Host)?;
        let available_bytes = self.budget.plannable_host_bytes(self.host_headroom())?;
        let plan = MstPlan {
            memory_watermark_pct: host.watermark_pct,
            binding: super::KernelBinding::new(
                &engine,
                engine_source,
                owner.as_ref(),
                backend_generation,
                name,
                contract_version,
            ),
            algorithm,
            requested_algorithm: opts.algorithm,
            access,
            nodes,
            entries,
            directed_input: graph.is_directed(),
            workspace_bytes,
            output_bytes,
            conversion,
            window_bytes,
            conversion_workspace_bytes,
            peak_bytes,
            available_bytes,
        };
        Ok(BoundMst { plan, entry, owner })
    }

    pub fn explain_mst(&self, graph: &Graph, opts: MstOptions) -> Result<MstPlan> {
        Ok(self.bind_mst(graph, opts)?.plan)
    }

    pub fn run_mst(&self, graph: &Graph, opts: MstOptions) -> Result<MinimumSpanningForest> {
        let initial = ExecutionWork::current();
        let bound = self.bind_mst(graph, opts)?;
        let plan = bound.plan;
        if let Some(csr) = &plan.conversion {
            // Refuse before reservation, view acquisition or opening a block.
            csr.require(&plan.binding.backend, "mst")?;
        }
        let mut quota = self
            .budget
            .reserve_measured(&[(Resource::Host, plan.peak_bytes)], || {
                [(Resource::Host, self.host_headroom().unwrap_or(0))]
            })?;
        let view = graph.view()?;
        let mismatch = || Error::Internal("MST plan and graph input disagree".into());
        let mut conversion_us = 0;
        let mut conversion_chunks = 0;
        let materialized = if plan.access == MstAccess::Materialize {
            let start = Instant::now();
            let disk = view.as_catalog().ok_or_else(mismatch)?;
            let csr = disk.materialize_reserved(&plan.binding.backend, "mst", &mut quota)?;
            conversion_chunks = disk.num_chunks;
            conversion_us = start.elapsed().as_micros();
            Some(csr)
        } else {
            None
        };
        let start = Instant::now();
        let local_cpu = bound.owner.tier() == BackendTier::LocalCpu;
        let bytes = plan.workspace_bytes + plan.output_bytes;
        let mut group = WorkspaceLease::from(if bytes == 0 {
            self.budget.reserve(&[])?
        } else {
            quota.split(Resource::Host, bytes)?
        });
        let run = match bound.entry {
            MstEntry::Csr(solve) => {
                let csr = materialized
                    .as_deref()
                    .or_else(|| view.as_csr())
                    .ok_or_else(mismatch)?;
                ExecutionWork::enter_kernel(local_cpu);
                solve(csr, &mut group)?
            }
            MstEntry::Chunks(solve) => {
                let disk = view.as_catalog().ok_or_else(mismatch)?;
                ExecutionWork::enter_kernel(local_cpu);
                solve(disk, &mut group)?
            }
        };
        let solve_us = start.elapsed().as_micros();
        if run.actual_algorithm != plan.algorithm || run.actual_kernel != plan.binding.kernel {
            return Err(Error::Internal(
                "MST solver identity differs from registered entry".into(),
            ));
        }
        let work = initial.since();
        if work.full_materializations != u64::from(plan.conversion.is_some()) {
            return Err(Error::Internal(
                "MST performed an unplanned layout conversion".into(),
            ));
        }
        let live_bytes = run.edges.capacity() * size_of::<ForestEdge>();
        if live_bytes > plan.output_bytes {
            return Err(Error::Internal(
                "MST implementation exceeded its output bound".into(),
            ));
        }
        Ok(MinimumSpanningForest {
            edges: run.edges,
            execution: MstExecution {
                plan,
                actual_algorithm: run.actual_algorithm,
                actual_kernel: run.actual_kernel,
                work,
                passes: run.passes,
                chunks_read: conversion_chunks + run.chunks_read,
                conversion_us,
                solve_us,
            },
        })
    }
}

impl Graph {
    /// Minimum spanning forest of the undirected projection. Parallel edges
    /// compete by weight, then canonical endpoints. Self-loops never join components.
    pub fn mst(&self) -> Result<MinimumSpanningForest> {
        self.mst_with(MstOptions::default())
    }

    pub fn mst_on(&self, engine: Engine) -> Result<MinimumSpanningForest> {
        self.mst_with(MstOptions {
            engine: Some(engine),
            ..Default::default()
        })
    }

    pub fn mst_with(&self, opts: MstOptions) -> Result<MinimumSpanningForest> {
        ExecutionPlanner::for_snapshot(self)?.run_mst(self, opts)
    }

    pub fn explain_mst(&self, opts: MstOptions) -> Result<MstPlan> {
        ExecutionPlanner::for_snapshot(self)?.explain_mst(self, opts)
    }
}
