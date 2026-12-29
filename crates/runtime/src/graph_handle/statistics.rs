//! Statistical requests share the analytics registry. A node mask selects
//! the observed induced graph. It never changes the ordering of model terms.
use super::Graph;
use std::borrow::Cow;
use tg_backend::{
    AnalyticsOp, Engine, ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult, ErgmSimulateOpts,
    ErgmTerm, resolve_engine,
};
use tg_core::{Error, Headroom, Resource, Result, decode_roaring_bitmap};

impl Graph {
    /// Fit on an explicitly selected induced graph. Supply every covariate
    /// in original graph node order. The owned options are compacted in place.
    pub fn ergm_fit_masked_on(
        &self,
        mut opts: ErgmFitOpts,
        mask: &[u8],
        engine: Engine,
    ) -> Result<ErgmFitResult> {
        let observed = self.ergm_observation(mask, &mut opts.terms)?;
        observed.ergm_fit_on(&opts, engine)
    }

    /// Apply the same observation and covariate order to GOF as to fitting.
    pub fn ergm_gof_masked_on(
        &self,
        mut opts: ErgmGofOpts,
        mask: &[u8],
        engine: Engine,
    ) -> Result<ErgmGofResult> {
        let observed = self.ergm_observation(mask, &mut opts.terms)?;
        observed.ergm_gof_on(&opts, engine)
    }

    fn ergm_observation(&self, mask: &[u8], terms: &mut [ErgmTerm]) -> Result<Cow<'_, Graph>> {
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
        let disk = self.as_disk_catalog_arc();
        let count = bitmap.len() as usize;
        let _selection = disk
            .as_ref()
            .map(|catalog| {
                catalog.resource_budget().reserve_measured(
                    &[(Resource::Host, count.saturating_mul(size_of::<u32>()))],
                    Headroom::measure_host,
                )
            })
            .transpose()?;
        let mut selected = Vec::new();
        selected
            .try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        selected.extend(bitmap.iter());
        drop(bitmap);
        // The induced graph is numbered by increasing original ID. Compact
        // forward because every source index is at least its output index.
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
        if let Some(catalog) = disk {
            let (csr, _) = catalog.project_induced_topology(&selected, implicit_match)?;
            return Ok(Cow::Owned(Self::from_csr(csr)));
        }
        self.induced_subgraph(&selected).map(Cow::Owned)
    }

    /// Fit an Exponential Random Graph Model (`ERGM`) using Exact MPLE, Raftery Horvitz-Thompson
    /// Case-Control Sampled MPLE, or parallel multi-chain Tie-No-Tie (`TNT`) MCMC-MLE (`statistical_estimator`).
    pub fn ergm_fit(&self, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
        self.ergm_fit_on(opts, resolve_engine(None)?)
    }

    /// Fit an Exponential Random Graph Model (`ERGM`) with explicit [`Engine`].
    pub fn ergm_fit_on(&self, opts: &ErgmFitOpts, engine: Engine) -> Result<ErgmFitResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::ErgmFit)?;
        plugin.ergm_fit(&view, opts)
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
        self.ergm_simulate_on(opts, resolve_engine(None)?)
    }

    /// Simulate an Exponential Random Graph Model network with explicit [`Engine`].
    pub fn ergm_simulate_on(&self, opts: &ErgmSimulateOpts, engine: Engine) -> Result<Graph> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::ErgmSimulate)?;
        plugin.ergm_simulate(&view, opts).map(Graph::from_csr)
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
        self.ergm_gof_on(opts, resolve_engine(None)?)
    }

    /// Run ERGM Goodness-of-Fit diagnostics (`ergm_gof`) with explicit [`Engine`].
    pub fn ergm_gof_on(&self, opts: &ErgmGofOpts, engine: Engine) -> Result<ErgmGofResult> {
        let (plugin, view) = self.analytics(engine, AnalyticsOp::ErgmGof)?;
        plugin.ergm_gof(&view, opts)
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
