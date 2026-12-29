//! Bind a score kernel once. The workspace and its input are admitted together.
//! Only the returned columns keep a reservation after the last iteration.
use super::{
    Graph,
    batches::{admit_with_retry, filled},
};
use tg_backend::{
    AnalyticsOp, Engine, HitsResult, Implementation, PageRankResult, resolve_engine,
    spectral::{Entry, Iteration, Katz, Kernel, Work},
};
use tg_core::{CancellationToken, Error, Headroom, Reservation, Resource, Result, ResultBuffer};
use tg_model::GraphView;

fn mismatched_kernel() -> Error {
    Error::Internal("spectral kernel does not match the bound operation or input".into())
}

fn solve<const N: usize>(
    quota: Reservation,
    nodes: usize,
    bytes: usize,
    run: impl FnOnce(&mut [Vec<f32>; N]) -> Result<Work>,
) -> Result<([ResultBuffer<f32>; N], Work)> {
    let mut state = quota.into_resident(bytes)?;
    let cancel = CancellationToken::default();
    let mut columns = std::array::from_fn(|_| Vec::new());
    for column in &mut columns {
        *column = filled(nodes, 0., &cancel)?;
    }
    let work = run(&mut columns)?;
    if columns
        .iter()
        .any(|v| v.len() != nodes || v.capacity() != nodes)
    {
        return Err(Error::Internal(
            "spectral kernel resized its workspace".into(),
        ));
    }
    let mut results = std::array::from_fn(|_| ResultBuffer::default());
    for (target, column) in results.iter_mut().zip(columns).take(N - 1) {
        *target = state.take_buffer(column)?;
    }
    Ok((results, work))
}

fn execute<P, const N: usize>(
    view: &GraphView<'_>,
    kernel: Kernel<P, N>,
    params: P,
) -> Result<([ResultBuffer<f32>; N], Work)> {
    let nodes = view.num_nodes();
    if nodes == 0 {
        return Ok((
            std::array::from_fn(|_| ResultBuffer::default()),
            Work::default(),
        ));
    }
    let bytes = nodes
        .checked_mul(size_of::<[f32; N]>())
        .ok_or_else(|| Error::InvalidArgument("spectral workspace overflow".into()))?;
    match kernel.entry {
        Entry::Pull(run) => {
            let graph = view.as_csr().ok_or_else(mismatched_kernel)?;
            let (csc, quota) = graph.incoming_csc_with_workspace(bytes)?;
            solve(quota, nodes, bytes, |columns| {
                run(graph, &csc, params, columns)
            })
        }
        Entry::Stream(run) => {
            let disk = view.as_catalog().ok_or_else(mismatched_kernel)?;
            let budget = disk.resource_budget();
            let available = budget
                .plannable_host_bytes(Headroom::local(None).default_host_bytes())?
                .unwrap_or(0);
            let mut input = disk.fit_sweep(available.saturating_sub(bytes))?;
            let mut quota = admit_with_retry(
                &mut input,
                |sweep| {
                    budget.reserve_measured(
                        &[
                            (Resource::Host, sweep.window_bytes()),
                            (Resource::Host, bytes),
                        ],
                        Headroom::measure_host,
                    )
                },
                |sweep, available| {
                    let remaining = available.saturating_sub(bytes);
                    let smaller = disk.fit_sweep(remaining)?;
                    if smaller.window_bytes() >= sweep.window_bytes()
                        || smaller.window_bytes() > remaining
                    {
                        return Ok(false);
                    }
                    *sweep = smaller;
                    Ok(true)
                },
            )?;
            solve(
                quota.split(Resource::Host, bytes)?,
                nodes,
                bytes,
                |columns| run(input, params, columns),
            )
        }
    }
}

fn scores<P>(view: &GraphView<'_>, kernel: Kernel<P, 2>, params: P) -> Result<PageRankResult> {
    let ([scores, _], work) = execute(view, kernel, params)?;
    Ok(PageRankResult {
        scores,
        iterations: work.iterations,
        residual_l1: work.residual_l1,
    })
}

impl Graph {
    /// L2-normalized incoming eigenvector centrality.
    pub fn eigenvector_centrality(&self, max_iters: u32, tol: f32) -> Result<PageRankResult> {
        self.eigenvector_centrality_on(max_iters, tol, resolve_engine(None)?)
    }

    pub fn eigenvector_centrality_on(
        &self,
        max_iters: u32,
        tol: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        let view = self.view()?;
        let (plugin, entry) = crate::global_registry().resolve_spectral(
            &engine,
            AnalyticsOp::EigenvectorCentrality,
            &view,
        )?;
        match entry {
            Some(Implementation::Eigenvector(kernel)) => {
                scores(&view, kernel, Iteration { max_iters, tol })
            }
            None => plugin.eigenvector_centrality(&view, max_iters, tol),
            _ => Err(mismatched_kernel()),
        }
    }

    /// Katz attenuated path centrality, normalized after the last iteration.
    pub fn katz_centrality(
        &self,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        self.katz_centrality_on(alpha, beta, max_iters, tol, resolve_engine(None)?)
    }

    pub fn katz_centrality_on(
        &self,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        let view = self.view()?;
        let (plugin, entry) = crate::global_registry().resolve_spectral(
            &engine,
            AnalyticsOp::KatzCentrality,
            &view,
        )?;
        if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
            return Err(Error::InvalidArgument(
                "Katz alpha must be > 0 and finite, beta must be finite".into(),
            ));
        }
        match entry {
            Some(Implementation::Katz(kernel)) => scores(
                &view,
                kernel,
                Katz {
                    alpha,
                    beta,
                    iteration: Iteration { max_iters, tol },
                },
            ),
            None => plugin.katz_centrality(&view, alpha, beta, max_iters, tol),
            _ => Err(mismatched_kernel()),
        }
    }

    /// Kleinberg HITS with independent hub and authority columns.
    pub fn hits(&self, max_iters: u32, tol: f32) -> Result<HitsResult> {
        self.hits_on(max_iters, tol, resolve_engine(None)?)
    }

    pub fn hits_on(&self, max_iters: u32, tol: f32, engine: Engine) -> Result<HitsResult> {
        let view = self.view()?;
        let (plugin, entry) =
            crate::global_registry().resolve_spectral(&engine, AnalyticsOp::Hits, &view)?;
        match entry {
            Some(Implementation::Hits(kernel)) => {
                let ([hubs, authorities, _], work) =
                    execute(&view, kernel, Iteration { max_iters, tol })?;
                Ok(HitsResult {
                    hubs,
                    authorities,
                    iterations: work.iterations,
                    residual_l1: work.residual_l1,
                })
            }
            None => plugin.hits(&view, max_iters, tol),
            _ => Err(mismatched_kernel()),
        }
    }
}
