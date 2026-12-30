//! Resolve the typed implementation and pass the requested semantics unchanged.
use super::{BatchOptions, Graph, PageRankEntry, PageRankParams, Values};
use tg_backend::{Engine, PageRankResult};
use tg_core::{Error, Result};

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
            return run(graph, params, seeds);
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
