//! The runtime owns all allocations and transfers only the final score column.
use super::{BatchOptions, Graph, PageRankEntry, PageRankParams, Values, filled, overflow};
use tg_backend::{
    Engine, PageRankResult,
    pagerank::{PullRun, PullWorkspace},
};
use tg_core::{CancellationToken, CsrGraph, Error, Result};

impl Graph {
    pub(crate) fn rank_column(
        &self,
        engine: Engine,
        seeds: Option<&[u32]>,
        params: PageRankParams,
    ) -> Result<PageRankResult> {
        params.validate()?;
        if seeds
            .is_some_and(|s| s.is_empty() || s.iter().any(|&id| id as usize >= self.num_nodes()))
        {
            return Err(Error::InvalidArgument(
                "PPR requires nonempty, in-range seeds".into(),
            ));
        }
        let view = self.view()?;
        let (owner, kernel, generation) = crate::global_registry().resolve_rank_column(
            &engine,
            seeds.is_some(),
            view.backing_kind(),
            view.num_edges(),
            view.cache,
        )?;
        let Some(kernel) = kernel else {
            let PageRankParams {
                alpha,
                max_iters,
                tol_l1,
            } = params;
            return match seeds {
                Some(ids) => owner.ppr(&view, ids, alpha, max_iters, tol_l1),
                None => owner.pagerank(&view, alpha, max_iters, tol_l1),
            };
        };
        if self.num_nodes() == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        if let PageRankEntry::Csc(run) = kernel.entry {
            let graph = view
                .as_csr()
                .ok_or_else(|| Error::Internal("rank pull requires CSR".into()))?;
            return pull(graph, run, params, seeds);
        }

        let planner = self.batch_planner()?;
        let opts = BatchOptions {
            engine: Some(engine),
            ..Default::default()
        };
        let mut job =
            planner.bind_pagerank(self, params, &opts, Some((owner, kernel, generation)))?;
        let (Values::Flat(scores), work) =
            planner.execute_rank(self, &mut job, &opts.cancellation, seeds)?
        else {
            return Err(Error::Internal("expected contiguous rank scores".into()));
        };
        Ok(PageRankResult {
            scores,
            iterations: work.iterations,
            residual_l1: work.residual_l1,
        })
    }
}

fn pull(
    graph: &CsrGraph,
    run: PullRun,
    params: PageRankParams,
    seeds: Option<&[u32]>,
) -> Result<PageRankResult> {
    let n = graph.num_nodes;
    let edges = graph.num_edges();
    let per_node = size_of::<f64>() + (2 + usize::from(seeds.is_some())) * size_of::<f32>();
    let bytes = n
        .checked_mul(per_node)
        .and_then(|v| v.checked_add(edges.checked_mul(size_of::<f32>())?))
        .ok_or_else(overflow)?;
    let (csc, quota) = graph.incoming_csc_with_workspace(bytes)?;
    let cancel = CancellationToken::default();
    let mut scores = [filled(n, 0., &cancel)?, filled(n, 0., &cancel)?];
    let mut sums = filled(n, 0., &cancel)?;
    let mut normalized = filled(edges, 0., &cancel)?;
    let mut restart = seeds.map(|_| filled(n, 0., &cancel)).transpose()?;
    let mut state = quota.into_resident(bytes)?;
    let (iterations, residual_l1) = run(
        graph,
        params,
        PullWorkspace {
            csc: &csc,
            scores: &mut scores,
            out_weight_sums: &mut sums,
            normalized: &mut normalized,
            personalized: seeds.zip(restart.as_deref_mut()),
        },
    )?;
    let [scores, previous] = scores;
    drop((previous, sums, normalized, restart));
    Ok(PageRankResult {
        scores: state.take_buffer(scores)?,
        iterations,
        residual_l1,
    })
}
