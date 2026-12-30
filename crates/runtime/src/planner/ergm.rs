//! Execution planning, dynamic workspace binding, cancellation, and provenance tracking
//! for Exponential Random Graph Models (`ergm_fit`, `ergm_simulate`, `ergm_gof`).
use super::{ExecutionPlanner, Graph};
use serde::Serialize;
use std::{ops::Deref, sync::Arc, time::Instant};
use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, ERGM_CONTRACT_VERSION, Engine, ErgmEntry, ErgmFitOpts,
    ErgmFitResult, ErgmGofOpts, ErgmGofResult, ErgmKernel, ErgmMethod, ErgmSimulateOpts,
    resolve_engine_with_source,
};
use tg_core::{
    CancellationToken, CsrGraph, Error, Resource, Result, Workspace, catalog::MaterializationPlan,
};
use tg_model::BackingKind;

/// Per-request execution and cancellation controls for ERGM operations.
#[derive(Debug, Clone, Default)]
pub struct ErgmOptions {
    pub engine: Option<Engine>,
    pub cancellation: CancellationToken,
}

impl ErgmOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_engine(mut self, engine: Engine) -> Self {
        self.engine = Some(engine);
        self
    }

    pub fn with_cancellation(mut self, cancellation: CancellationToken) -> Self {
        self.cancellation = cancellation;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErgmAccess {
    Resident,
    Materialize,
    PluginDelegate,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ErgmPlan {
    pub model: &'static str,
    pub op: &'static str,
    #[serde(flatten)]
    pub binding: super::KernelBinding,
    pub requested_method: Option<ErgmMethod>,
    pub neg_sample_ratio: Option<usize>,
    pub access: ErgmAccess,
    pub nodes: usize,
    pub entries: usize,
    pub directed: bool,
    pub conversion: Option<MaterializationPlan>,
    pub memory_watermark_pct: u8,
    pub available_bytes: Option<usize>,
}

impl ErgmPlan {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ErgmExecution {
    pub plan: ErgmPlan,
    pub actual_method: String,
    pub evaluated_nodes: usize,
    pub evaluated_simple_edges: usize,
    pub evaluated_dyads: Option<u64>,
    pub conversion_us: u128,
    pub solve_us: u128,
    /// High-water mark of the shared host budget since its creation, across all tasks.
    pub budget_lifetime_host_peak_bytes: usize,
}

impl ErgmExecution {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

#[derive(Debug, Serialize)]
pub struct ErgmFitOutcome {
    #[serde(flatten)]
    result: ErgmFitResult,
    pub execution: ErgmExecution,
}

impl ErgmFitOutcome {
    pub fn into_inner(self) -> ErgmFitResult {
        self.result
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

impl Deref for ErgmFitOutcome {
    type Target = ErgmFitResult;

    fn deref(&self) -> &Self::Target {
        &self.result
    }
}

#[derive(Debug)]
pub struct ErgmSimulateOutcome {
    pub graph: Graph,
    pub execution: ErgmExecution,
}

impl ErgmSimulateOutcome {
    pub fn into_graph(self) -> Graph {
        self.graph
    }
}

impl Deref for ErgmSimulateOutcome {
    type Target = Graph;

    fn deref(&self) -> &Self::Target {
        &self.graph
    }
}

#[derive(Debug, Serialize)]
pub struct ErgmGofOutcome {
    #[serde(flatten)]
    result: ErgmGofResult,
    pub execution: ErgmExecution,
}

impl ErgmGofOutcome {
    pub fn into_inner(self) -> ErgmGofResult {
        self.result
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

impl Deref for ErgmGofOutcome {
    type Target = ErgmGofResult;

    fn deref(&self) -> &Self::Target {
        &self.result
    }
}

struct BoundErgm {
    plan: ErgmPlan,
    kernel: Option<ErgmKernel>,
    owner: Arc<dyn AnalyticsPlugin>,
}

impl ExecutionPlanner {
    fn bind_ergm(
        &self,
        graph: &Graph,
        op: AnalyticsOp,
        requested_method: Option<ErgmMethod>,
        neg_sample_ratio: Option<usize>,
        run_opts: &ErgmOptions,
    ) -> Result<BoundErgm> {
        run_opts.cancellation.check()?;
        let (engine, engine_source) = resolve_engine_with_source(run_opts.engine.clone())?;
        let disk = graph.as_disk_catalog_arc();
        let backing = if disk.is_some() {
            BackingKind::DiskScanned
        } else {
            BackingKind::InMemory
        };
        let nodes = graph.num_nodes();
        let entries = graph.num_edges();
        let directed = graph.is_directed();
        let (owner, kernel, backend_generation) = crate::global_registry().resolve_ergm(
            &engine,
            op,
            requested_method,
            backing,
            entries,
            graph.backend_cache(),
        )?;
        let (access, conversion, kernel_name, contract_version) = match (&disk, kernel) {
            (None, Some(k)) => (ErgmAccess::Resident, None, k.name, k.contract_version),
            (Some(catalog), Some(k)) => (
                ErgmAccess::Materialize,
                Some(catalog.plan_materialization()?),
                k.name,
                k.contract_version,
            ),
            (_, None) => (
                ErgmAccess::PluginDelegate,
                None,
                "analytics_plugin_delegate",
                ERGM_CONTRACT_VERSION,
            ),
        };
        let plan = ErgmPlan {
            model: "ergm",
            op: op.as_str(),
            binding: super::KernelBinding::new(
                &engine,
                engine_source,
                owner.as_ref(),
                backend_generation,
                kernel_name,
                contract_version,
            ),
            requested_method,
            neg_sample_ratio,
            access,
            nodes,
            entries,
            directed,
            conversion,
            memory_watermark_pct: self.budget.usage(Resource::Host)?.watermark_pct,
            available_bytes: self.budget.plannable_host_bytes(self.host_headroom())?,
        };
        Ok(BoundErgm {
            plan,
            kernel,
            owner,
        })
    }

    fn execute_on_csr<T>(
        &self,
        graph: &Graph,
        owner: &dyn AnalyticsPlugin,
        op: AnalyticsOp,
        cancel: &CancellationToken,
        run: impl FnOnce(&CsrGraph, &Workspace) -> Result<T>,
    ) -> Result<(T, u128, u128)> {
        cancel.check()?;
        let ws = Workspace::with_cancellation(&self.budget, cancel.clone());
        if let Some(catalog) = graph.as_disk_catalog_arc() {
            let conv_started = Instant::now();
            let materialized = catalog.materialize_for(owner.name(), op.as_str())?;
            let conversion_us = conv_started.elapsed().as_micros();
            cancel.check()?;
            let solve_started = Instant::now();
            let out = run(&materialized, &ws)?;
            let solve_us = solve_started.elapsed().as_micros();
            cancel.check()?;
            Ok((out, conversion_us, solve_us))
        } else {
            let csr = graph.as_csr()?;
            cancel.check()?;
            let solve_started = Instant::now();
            let out = run(csr, &ws)?;
            let solve_us = solve_started.elapsed().as_micros();
            cancel.check()?;
            Ok((out, 0, solve_us))
        }
    }

    pub fn explain_ergm_fit(
        &self,
        graph: &Graph,
        opts: &ErgmFitOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmPlan> {
        run_opts.cancellation.check()?;
        opts.validate_shape(graph.num_nodes(), graph.is_directed())?;
        Ok(self
            .bind_ergm(
                graph,
                AnalyticsOp::ErgmFit,
                Some(opts.method),
                Some(opts.neg_sample_ratio),
                &run_opts,
            )?
            .plan)
    }

    pub fn explain_ergm_simulate(
        &self,
        graph: &Graph,
        opts: &ErgmSimulateOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmPlan> {
        run_opts.cancellation.check()?;
        opts.validate_shape(graph.num_nodes(), graph.is_directed())?;
        Ok(self
            .bind_ergm(graph, AnalyticsOp::ErgmSimulate, None, None, &run_opts)?
            .plan)
    }

    pub fn explain_ergm_gof(
        &self,
        graph: &Graph,
        opts: &ErgmGofOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmPlan> {
        run_opts.cancellation.check()?;
        opts.validate_shape(graph.num_nodes(), graph.is_directed())?;
        Ok(self
            .bind_ergm(graph, AnalyticsOp::ErgmGof, None, None, &run_opts)?
            .plan)
    }

    pub fn run_ergm_fit(
        &self,
        graph: &Graph,
        opts: &ErgmFitOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmFitOutcome> {
        run_opts.cancellation.check()?;
        opts.validate_shape(graph.num_nodes(), graph.is_directed())?;
        let bound = self.bind_ergm(
            graph,
            AnalyticsOp::ErgmFit,
            Some(opts.method),
            Some(opts.neg_sample_ratio),
            &run_opts,
        )?;
        let cancel = &run_opts.cancellation;
        let (result, conversion_us, solve_us) = match bound.kernel {
            Some(ErgmKernel {
                entry: ErgmEntry::FitCsr(solve),
                ..
            }) => self.execute_on_csr(
                graph,
                bound.owner.as_ref(),
                AnalyticsOp::ErgmFit,
                cancel,
                |csr, ws| solve(csr, ws, opts),
            )?,
            None => {
                cancel.check()?;
                let view = graph.view()?;
                let started = Instant::now();
                let res = bound.owner.ergm_fit(&view, opts)?;
                let elapsed = started.elapsed().as_micros();
                cancel.check()?;
                (res, 0, elapsed)
            }
            Some(_) => {
                return Err(Error::Internal(
                    "ERGM fit bound a non-fit kernel entry".into(),
                ));
            }
        };
        let budget_lifetime_host_peak_bytes = self.budget.usage(Resource::Host)?.peak_bytes;
        let execution = ErgmExecution {
            plan: bound.plan,
            actual_method: result.method_used.clone(),
            evaluated_nodes: result.num_nodes,
            evaluated_simple_edges: result.num_edges,
            evaluated_dyads: Some(result.evaluated_dyads),
            conversion_us,
            solve_us,
            budget_lifetime_host_peak_bytes,
        };
        Ok(ErgmFitOutcome { result, execution })
    }

    pub fn run_ergm_simulate(
        &self,
        graph: &Graph,
        opts: &ErgmSimulateOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmSimulateOutcome> {
        run_opts.cancellation.check()?;
        opts.validate_shape(graph.num_nodes(), graph.is_directed())?;
        let bound = self.bind_ergm(graph, AnalyticsOp::ErgmSimulate, None, None, &run_opts)?;
        let cancel = &run_opts.cancellation;
        let (csr, conversion_us, solve_us) = match bound.kernel {
            Some(ErgmKernel {
                entry: ErgmEntry::SimulateCsr(solve),
                ..
            }) => self.execute_on_csr(
                graph,
                bound.owner.as_ref(),
                AnalyticsOp::ErgmSimulate,
                cancel,
                |csr, ws| solve(csr, ws, opts),
            )?,
            None => {
                cancel.check()?;
                let view = graph.view()?;
                let started = Instant::now();
                let sim = bound.owner.ergm_simulate(&view, opts)?;
                let elapsed = started.elapsed().as_micros();
                cancel.check()?;
                (sim, 0, elapsed)
            }
            Some(_) => {
                return Err(Error::Internal(
                    "ERGM simulate bound a non-simulate kernel entry".into(),
                ));
            }
        };
        let sim_graph = Graph::from_csr(csr);
        let budget_lifetime_host_peak_bytes = self.budget.usage(Resource::Host)?.peak_bytes;
        let execution = ErgmExecution {
            plan: bound.plan,
            actual_method: "tnt_mcmc".into(),
            evaluated_nodes: sim_graph.num_nodes(),
            evaluated_simple_edges: sim_graph.edge_counts().logical,
            evaluated_dyads: None,
            conversion_us,
            solve_us,
            budget_lifetime_host_peak_bytes,
        };
        Ok(ErgmSimulateOutcome {
            graph: sim_graph,
            execution,
        })
    }

    pub fn run_ergm_gof(
        &self,
        graph: &Graph,
        opts: &ErgmGofOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmGofOutcome> {
        run_opts.cancellation.check()?;
        opts.validate_shape(graph.num_nodes(), graph.is_directed())?;
        let bound = self.bind_ergm(graph, AnalyticsOp::ErgmGof, None, None, &run_opts)?;
        let cancel = &run_opts.cancellation;
        let (result, conversion_us, solve_us) = match bound.kernel {
            Some(ErgmKernel {
                entry: ErgmEntry::GofCsr(solve),
                ..
            }) => self.execute_on_csr(
                graph,
                bound.owner.as_ref(),
                AnalyticsOp::ErgmGof,
                cancel,
                |csr, ws| solve(csr, ws, opts),
            )?,
            None => {
                cancel.check()?;
                let view = graph.view()?;
                let started = Instant::now();
                let res = bound.owner.ergm_gof(&view, opts)?;
                let elapsed = started.elapsed().as_micros();
                cancel.check()?;
                (res, 0, elapsed)
            }
            Some(_) => {
                return Err(Error::Internal(
                    "ERGM gof bound a non-gof kernel entry".into(),
                ));
            }
        };
        let budget_lifetime_host_peak_bytes = self.budget.usage(Resource::Host)?.peak_bytes;
        let execution = ErgmExecution {
            plan: bound.plan,
            actual_method: "tnt_mcmc_gof".into(),
            evaluated_nodes: result.num_nodes,
            evaluated_simple_edges: result.num_edges,
            evaluated_dyads: None,
            conversion_us,
            solve_us,
            budget_lifetime_host_peak_bytes,
        };
        Ok(ErgmGofOutcome { result, execution })
    }
}
