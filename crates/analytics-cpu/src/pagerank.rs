//! Synchronous weighted PageRank. Each round reads the previous scores
//! until the last source has distributed its mass.
mod pull;
mod scatter;
mod vector;
use scatter::Scatter;
use tg_backend::{
    Implementation, PageRankEntry, PageRankKernel, PageRankParams, PageRankWork,
    pagerank::{PAGERANK_CONTRACT_VERSION, RankRows},
};
use tg_core::{
    CancellationToken, CsrGraph, Result,
    workspace::{PAGE_NODES, PageIo, PageValue, VertexPages},
};

const fn registered(name: &'static str, entry: PageRankEntry) -> Implementation {
    Implementation::PageRank(PageRankKernel {
        contract_version: PAGERANK_CONTRACT_VERSION,
        name,
        entry,
    })
}
pub(super) const PULL: Implementation = registered(
    "pagerank_pull_cpu_rayon",
    PageRankEntry::Csc(pull::pagerank_pull_cpu_rayon),
);
pub(super) const RESIDENT: Implementation =
    registered("pagerank_push_cpu", PageRankEntry::Csr(pagerank_push_cpu));
pub(super) const CHUNKS: Implementation = registered(
    "pagerank_flat_ooc_stream",
    PageRankEntry::Chunks(vector::pagerank_flat_ooc_stream),
);
pub(super) const PAGED_SCORES: Implementation = registered(
    "pagerank_scores_ooc_stream",
    PageRankEntry::PagedScores(pagerank_scores_ooc_stream),
);
pub(super) const PAGED: Implementation = registered(
    "pagerank_paged_ooc_stream",
    PageRankEntry::Paged(pagerank_paged_ooc_stream),
);

trait State<T> {
    fn read(&mut self, page: usize) -> Result<&[T]>;
    fn write(&mut self, page: usize) -> Result<&mut [T]>;
    fn stats(&self) -> PageIo {
        PageIo::default()
    }
}
impl<T> State<T> for [T] {
    fn read(&mut self, page: usize) -> Result<&[T]> {
        Ok(self.write(page)?)
    }
    fn write(&mut self, page: usize) -> Result<&mut [T]> {
        let begin = page * PAGE_NODES;
        let end = begin.saturating_add(PAGE_NODES).min(self.len());
        Ok(&mut self[begin..end])
    }
}
impl<T: PageValue> State<T> for VertexPages<T> {
    fn read(&mut self, page: usize) -> Result<&[T]> {
        self.output_page(page)
    }
    fn write(&mut self, page: usize) -> Result<&mut [T]> {
        self.page_mut(page)
    }
    fn stats(&self) -> PageIo {
        VertexPages::stats(self)
    }
}

trait Contributions: State<f64> {
    fn add(&mut self, indices: &[u32], weights: &[f32], scale: f64) -> Result<()>;
    fn reset(&mut self);
}
impl Contributions for [f64] {
    #[inline]
    fn add(&mut self, indices: &[u32], weights: &[f32], scale: f64) -> Result<()> {
        for (&dst, &weight) in indices.iter().zip(weights) {
            self[dst as usize] += scale * f64::from(weight);
        }
        Ok(())
    }
    fn reset(&mut self) {
        self.fill(0.0);
    }
}
impl Contributions for VertexPages<f64> {
    fn add(&mut self, indices: &[u32], weights: &[f32], scale: f64) -> Result<()> {
        // One page lookup for a run of neighbors in the same destination range.
        // Preserve the CSR order even for unsorted parallel edges.
        let mut pos = 0;
        while pos < indices.len() {
            let page = indices[pos] as usize / PAGE_NODES;
            let slots = self.page_mut(page)?;
            while pos < indices.len() && indices[pos] as usize / PAGE_NODES == page {
                slots[indices[pos] as usize % PAGE_NODES] += scale * f64::from(weights[pos]);
                pos += 1;
            }
        }
        Ok(())
    }
    fn reset(&mut self) {
        VertexPages::reset(self);
    }
}

// A uniform restart is applied while writing the new scores. Personalized
// restart adds mass only to the specified destinations before the barrier.
fn uniform<A: ?Sized>(mass: f64, nodes: usize, _: &mut A) -> f64 {
    mass / nodes as f64
}

fn solve<S: State<f32> + ?Sized, A: Contributions + ?Sized>(
    nodes: usize,
    mut rows: RankRows<'_>,
    params: PageRankParams,
    cancel: &CancellationToken,
    scores: &mut S,
    contributions: &mut A,
    distribute: impl Fn(f64, usize, &mut A) -> f64,
) -> Result<PageRankWork> {
    let mut work = PageRankWork::default();
    if nodes == 0 {
        work.converged = true;
        return Ok(work);
    }
    let pages = nodes.div_ceil(PAGE_NODES);
    let alpha = f64::from(params.alpha);
    for iteration in 1..=params.max_iters {
        cancel.check()?;
        if iteration > 1 {
            contributions.reset();
        }
        let dangling_mass = Scatter::run(
            &mut rows,
            scores,
            contributions,
            alpha,
            iteration == 1,
            cancel,
            &mut work,
        )?;
        // A barrier between scatter and update keeps the iteration synchronous.
        let restart = distribute((1.0 - alpha) + alpha * dangling_mass, nodes, contributions);
        let mut residual = 0.0;
        let mut score_sum = 0.0;
        for page in 0..pages {
            cancel.check()?;
            let incoming = contributions.read(page)?;
            let current = scores.write(page)?;
            for (slot, &sum) in current.iter_mut().zip(incoming) {
                let value = (restart + sum) as f32;
                residual += (f64::from(value) - f64::from(*slot)).abs();
                score_sum += f64::from(value);
                *slot = value;
            }
        }
        work.iterations = iteration;
        work.dangling_mass = dangling_mass;
        work.score_sum = score_sum;
        work.residual_l1 = residual as f32;
        work.converged = work.residual_l1 <= params.tol_l1;
        if work.converged {
            break;
        }
    }
    if let RankRows::Chunks(window) = rows {
        let io = window.stats();
        work.chunks_read = io.reads;
        work.edge_pages_read = io.pages_read;
        work.chunk_cache_hits = io.cache_hits;
        work.chunk_cache_peak_bytes = io.cache_peak_bytes;
        work.chunk_cache_pressure_releases = io.pressure_releases;
    }
    work.accumulator_io = contributions.stats();
    Ok(work)
}

fn pagerank_push_cpu(
    graph: &CsrGraph,
    params: PageRankParams,
    cancel: &CancellationToken,
    scores: &mut [f32],
    contributions: &mut [f64],
) -> Result<PageRankWork> {
    solve(
        graph.num_nodes,
        RankRows::Csr(graph),
        params,
        cancel,
        scores,
        contributions,
        uniform,
    )
}
fn pagerank_scores_ooc_stream(
    rows: RankRows<'_>,
    params: PageRankParams,
    cancel: &CancellationToken,
    scores: &mut VertexPages<f32>,
    contributions: &mut [f64],
) -> Result<PageRankWork> {
    solve(
        rows.num_nodes(),
        rows,
        params,
        cancel,
        scores,
        contributions,
        uniform,
    )
}
fn pagerank_paged_ooc_stream(
    rows: RankRows<'_>,
    params: PageRankParams,
    cancel: &CancellationToken,
    scores: &mut VertexPages<f32>,
    contributions: &mut VertexPages<f64>,
) -> Result<PageRankWork> {
    solve(
        rows.num_nodes(),
        rows,
        params,
        cancel,
        scores,
        contributions,
        uniform,
    )
}
