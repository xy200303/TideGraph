//! Statistical requests share the analytics registry and execution planner.
//! A node mask selects the observed induced graph without altering model term order.
use super::Graph;
use crate::planner::{
    ErgmFitOutcome, ErgmGofOutcome, ErgmOptions, ErgmPlan, ErgmSimulateOutcome, ExecutionPlanner,
};
use std::borrow::Cow;
use tg_backend::{
    Engine, ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult, ErgmSimulateOpts, ErgmTerm,
};
use tg_core::{CancellationToken, Error, Headroom, Resource, Result, decode_roaring_bitmap};

impl Graph {
    /// Inspect the bound ERGM fit plan without allocating solver workspaces or reading chunks.
    pub fn explain_ergm_fit(&self, opts: &ErgmFitOpts, run_opts: ErgmOptions) -> Result<ErgmPlan> {
        ExecutionPlanner::for_snapshot(self)?.explain_ergm_fit(self, opts, run_opts)
    }

    /// Inspect the bound ERGM simulation plan without allocating solver workspaces or reading chunks.
    pub fn explain_ergm_simulate(
        &self,
        opts: &ErgmSimulateOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmPlan> {
        ExecutionPlanner::for_snapshot(self)?.explain_ergm_simulate(self, opts, run_opts)
    }

    /// Inspect the bound ERGM GOF plan without allocating solver workspaces or reading chunks.
    pub fn explain_ergm_gof(&self, opts: &ErgmGofOpts, run_opts: ErgmOptions) -> Result<ErgmPlan> {
        ExecutionPlanner::for_snapshot(self)?.explain_ergm_gof(self, opts, run_opts)
    }

    /// Fit an ERGM with explicit execution & cancellation options, returning both statistical
    /// estimates and the execution provenance record.
    pub fn ergm_fit_with(
        &self,
        opts: &ErgmFitOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmFitOutcome> {
        ExecutionPlanner::for_snapshot(self)?.run_ergm_fit(self, opts, run_opts)
    }

    /// Simulate an ERGM network with explicit execution & cancellation options, returning both
    /// the simulated [`Graph`] and the execution provenance record.
    pub fn ergm_simulate_with(
        &self,
        opts: &ErgmSimulateOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmSimulateOutcome> {
        ExecutionPlanner::for_snapshot(self)?.run_ergm_simulate(self, opts, run_opts)
    }

    /// Run ERGM Goodness-of-Fit diagnostics with explicit execution & cancellation options,
    /// returning both diagnostic bins and the execution provenance record.
    pub fn ergm_gof_with(
        &self,
        opts: &ErgmGofOpts,
        run_opts: ErgmOptions,
    ) -> Result<ErgmGofOutcome> {
        ExecutionPlanner::for_snapshot(self)?.run_ergm_gof(self, opts, run_opts)
    }

    /// Fit on an explicitly selected induced graph with cancellation & execution tracking.
    pub fn ergm_fit_masked_with(
        &self,
        mut opts: ErgmFitOpts,
        mask: &[u8],
        run_opts: ErgmOptions,
    ) -> Result<ErgmFitOutcome> {
        let observed = self.ergm_observation(mask, &mut opts.terms, &run_opts.cancellation)?;
        observed.ergm_fit_with(&opts, run_opts)
    }

    /// Apply the same observation and covariate order to GOF as to fitting, with cancellation & execution tracking.
    pub fn ergm_gof_masked_with(
        &self,
        mut opts: ErgmGofOpts,
        mask: &[u8],
        run_opts: ErgmOptions,
    ) -> Result<ErgmGofOutcome> {
        let observed = self.ergm_observation(mask, &mut opts.terms, &run_opts.cancellation)?;
        observed.ergm_gof_with(&opts, run_opts)
    }

    /// Fit on an explicitly selected induced graph. Supply every covariate
    /// in original graph node order. The owned options are compacted in place.
    pub fn ergm_fit_masked_on(
        &self,
        opts: ErgmFitOpts,
        mask: &[u8],
        engine: Engine,
    ) -> Result<ErgmFitResult> {
        Ok(self
            .ergm_fit_masked_with(opts, mask, ErgmOptions::new().with_engine(engine))?
            .into_inner())
    }

    /// Apply the same observation and covariate order to GOF as to fitting.
    pub fn ergm_gof_masked_on(
        &self,
        opts: ErgmGofOpts,
        mask: &[u8],
        engine: Engine,
    ) -> Result<ErgmGofResult> {
        Ok(self
            .ergm_gof_masked_with(opts, mask, ErgmOptions::new().with_engine(engine))?
            .into_inner())
    }

    fn ergm_observation(
        &self,
        mask: &[u8],
        terms: &mut [ErgmTerm],
        cancel: &CancellationToken,
    ) -> Result<Cow<'_, Graph>> {
        cancel.check()?;
        let full_nodes = self.num_nodes();
        let bitmap = decode_roaring_bitmap(mask)?;
        if bitmap.is_empty()
            || bitmap.len() > full_nodes as u64
            || bitmap
                .iter()
                .next_back()
                .is_some_and(|id| id as usize >= full_nodes)
        {
            return Err(Error::InvalidArgument(
                "ERGM mask must select existing graph nodes".into(),
            ));
        }
        // A mask selecting all IDs must respect the original backing and
        // the same implicit materialization ceiling as an unmasked request.
        if bitmap.len() == full_nodes as u64 {
            return Ok(Cow::Borrowed(self));
        }
        let count = bitmap.len() as usize;
        let _selection = self.resource_budget().reserve_measured(
            &[(Resource::Host, count.saturating_mul(size_of::<u32>()))],
            Headroom::measure_host,
        )?;
        let mut selected = Vec::new();
        selected
            .try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        selected.extend(bitmap.iter());
        drop(bitmap);
        cancel.check()?;

        fn compact<T: Copy>(
            column: &mut Vec<T>,
            full_nodes: usize,
            selected: &[u32],
        ) -> Result<()> {
            if column.len() != full_nodes {
                return Err(Error::InvalidArgument(format!(
                    "ERGM covariate must have {full_nodes} entries in graph node ID order, got {}",
                    column.len()
                )));
            }
            for (dest, &id) in selected.iter().enumerate() {
                column[dest] = column[id as usize];
            }
            column.truncate(selected.len());
            Ok(())
        }
        let mut implicit_match = false;
        for term in terms {
            cancel.check()?;
            match term {
                ErgmTerm::NodeMatch {
                    values: Some(values),
                    ..
                } => compact(values, full_nodes, &selected)?,
                ErgmTerm::NodeMatch { values: None, .. } => implicit_match = true,
                ErgmTerm::NodeCov { values, .. }
                | ErgmTerm::NodeOutCov { values, .. }
                | ErgmTerm::NodeInCov { values, .. }
                | ErgmTerm::AbsDiff { values, .. } => {
                    if !values.iter().all(|v| v.is_finite()) {
                        return Err(Error::InvalidArgument(
                            "ERGM covariates must be finite".into(),
                        ));
                    }
                    compact(values, full_nodes, &selected)?;
                }
                _ => {}
            }
        }
        if let Some(catalog) = self.as_disk_catalog_arc() {
            let (csr, _) = catalog.project_induced_topology(&selected, implicit_match)?;
            cancel.check()?;
            return Ok(Cow::Owned(Self::from_csr(csr)));
        }
        self.induced_subgraph(&selected).map(Cow::Owned)
    }

    /// Fit an Exponential Random Graph Model (`ERGM`) using Exact MPLE, Raftery Horvitz-Thompson
    /// Case-Control Sampled MPLE, or parallel multi-chain Tie-No-Tie (`TNT`) MCMC-MLE (`statistical_estimator`).
    pub fn ergm_fit(&self, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
        Ok(self.ergm_fit_with(opts, ErgmOptions::new())?.into_inner())
    }

    /// Fit an Exponential Random Graph Model (`ERGM`) with explicit [`Engine`].
    pub fn ergm_fit_on(&self, opts: &ErgmFitOpts, engine: Engine) -> Result<ErgmFitResult> {
        Ok(self
            .ergm_fit_with(opts, ErgmOptions::new().with_engine(engine))?
            .into_inner())
    }

    /// Fit an Exponential Random Graph Model from a JSON [`ErgmFitOpts`] payload, returning JSON [`ErgmFitResult`].
    pub fn ergm_fit_json(&self, opts_json: &str, engine: Engine) -> Result<String> {
        let opts: ErgmFitOpts = serde_json::from_str(opts_json)
            .map_err(|e| Error::InvalidArgument(format!("invalid ErgmFitOpts JSON: {e}")))?;
        let res = self.ergm_fit_on(&opts, engine)?;
        serde_json::to_string(&res)
            .map_err(|e| Error::InvalidArgument(format!("ErgmFitResult JSON serialize error: {e}")))
    }

    /// Simulate a new binary simple [`Graph`] from an Exponential Random Graph Model via Tie-No-Tie (`TNT`) MCMC.
    pub fn ergm_simulate(&self, opts: &ErgmSimulateOpts) -> Result<Graph> {
        Ok(self
            .ergm_simulate_with(opts, ErgmOptions::new())?
            .into_graph())
    }

    /// Simulate an Exponential Random Graph Model network with explicit [`Engine`].
    pub fn ergm_simulate_on(&self, opts: &ErgmSimulateOpts, engine: Engine) -> Result<Graph> {
        Ok(self
            .ergm_simulate_with(opts, ErgmOptions::new().with_engine(engine))?
            .into_graph())
    }

    /// Simulate an Exponential Random Graph Model network from a JSON [`ErgmSimulateOpts`] payload.
    pub fn ergm_simulate_json(&self, opts_json: &str, engine: Engine) -> Result<Graph> {
        let opts: ErgmSimulateOpts = serde_json::from_str(opts_json)
            .map_err(|e| Error::InvalidArgument(format!("invalid ErgmSimulateOpts JSON: {e}")))?;
        self.ergm_simulate_on(&opts, engine)
    }

    /// Run parallel Tie-No-Tie (`TNT`) Monte Carlo Goodness-of-Fit diagnostics (`ergm_gof`)
    /// comparing observed degree, edgewise shared partner (`ESP`), and geodesic distance
    /// distributions against `opts.nsim` simulated ERGM networks (`statistical_estimator`).
    pub fn ergm_gof(&self, opts: &ErgmGofOpts) -> Result<ErgmGofResult> {
        Ok(self.ergm_gof_with(opts, ErgmOptions::new())?.into_inner())
    }

    /// Run ERGM Goodness-of-Fit diagnostics (`ergm_gof`) with explicit [`Engine`].
    pub fn ergm_gof_on(&self, opts: &ErgmGofOpts, engine: Engine) -> Result<ErgmGofResult> {
        Ok(self
            .ergm_gof_with(opts, ErgmOptions::new().with_engine(engine))?
            .into_inner())
    }

    /// Run ERGM Goodness-of-Fit diagnostics from a JSON [`ErgmGofOpts`] payload, returning JSON [`ErgmGofResult`].
    pub fn ergm_gof_json(&self, opts_json: &str, engine: Engine) -> Result<String> {
        let opts: ErgmGofOpts = serde_json::from_str(opts_json)
            .map_err(|e| Error::InvalidArgument(format!("invalid ErgmGofOpts JSON: {e}")))?;
        let res = self.ergm_gof_on(&opts, engine)?;
        serde_json::to_string(&res)
            .map_err(|e| Error::InvalidArgument(format!("ErgmGofResult JSON serialize error: {e}")))
    }
}
