//! Each source gets one normalization factor. A page break inside a row
//! retains just that factor, even when the row crosses many score pages.
use super::{Contributions, PAGE_NODES, State};
use crate::rows::Rows;
use tg_backend::{PageRankWork, pagerank::RankRows};
use tg_core::{
    CancellationToken, Error, Result,
    catalog::{WeightTail, WeightedScan},
};

pub(super) struct Scatter<'a, A: ?Sized> {
    alpha: f64,
    validate: bool,
    cancel: &'a CancellationToken,
    incoming: &'a mut A,
    work: &'a mut PageRankWork,
    dangling: f64,
}

impl<A: Contributions + ?Sized> Scatter<'_, A> {
    pub(super) fn run(
        rows: &mut RankRows<'_>,
        scores: &mut (impl State<f32> + ?Sized),
        incoming: &mut A,
        alpha: f64,
        validate: bool,
        cancel: &CancellationToken,
        work: &mut PageRankWork,
    ) -> Result<f64> {
        let mut step = Scatter {
            alpha,
            validate,
            cancel,
            incoming,
            work,
            dangling: 0.0,
        };
        let nodes = rows.num_nodes();
        match rows {
            RankRows::Csr(csr) => step.complete(csr, scores, nodes)?,
            RankRows::Chunks(window) => step.complete(*window, scores, nodes)?,
            RankRows::Pages(scan) => step.segmented(*scan, scores)?,
        }
        Ok(step.dangling)
    }

    fn complete(
        &mut self,
        rows: &mut impl Rows,
        scores: &mut (impl State<f32> + ?Sized),
        nodes: usize,
    ) -> Result<()> {
        for page in 0..nodes.div_ceil(PAGE_NODES) {
            self.cancel.check()?;
            for (local, &score) in scores.read(page)?.iter().enumerate() {
                let (ids, weights) = rows.row(page * PAGE_NODES + local)?;
                let scale = self.scale(score, weights, None)?;
                self.add(ids, weights, scale)?;
            }
        }
        Ok(())
    }

    fn segmented(
        &mut self,
        scan: WeightedScan<'_>,
        scores: &mut (impl State<f32> + ?Sized),
    ) -> Result<()> {
        let mut next = 0;
        let mut scale = 0.0;
        let pages = scan.visit(self.cancel, |page, mut tail| {
            let end = page.start_node + page.indptr.len() - 1;
            let mut source = page.start_node;
            // Empty pointer batches need no edge I/O, but their scores still
            // enter the dangling mass in the original vertex order.
            self.empty(scores, next, source)?;
            while source < end {
                self.cancel.check()?;
                let base = source / PAGE_NODES * PAGE_NODES;
                let current = scores.read(source / PAGE_NODES)?;
                while source < end.min(base + current.len()) {
                    let i = source - page.start_node;
                    let range = page.indptr[i] as usize..page.indptr[i + 1] as usize;
                    let weights = &page.weights[range.clone()];
                    if source >= next {
                        let suffix = if source + 1 == end { tail.take() } else { None };
                        scale = self.scale(current[source - base], weights, suffix)?;
                    }
                    self.add(&page.indices[range], weights, scale)?;
                    source += 1;
                }
            }
            next = end;
            Ok(())
        })?;
        self.empty(scores, next, scan.num_nodes())?;
        self.work.chunks_read += scan.num_chunks();
        self.work.edge_pages_read += pages;
        Ok(())
    }

    fn empty(
        &mut self,
        scores: &mut (impl State<f32> + ?Sized),
        mut start: usize,
        end: usize,
    ) -> Result<()> {
        while start < end {
            self.cancel.check()?;
            let current = scores.read(start / PAGE_NODES)?;
            let local = start % PAGE_NODES;
            let take = (end - start).min(current.len() - local);
            for &score in &current[local..local + take] {
                self.dangling += f64::from(score);
            }
            start += take;
        }
        Ok(())
    }

    fn scale(&mut self, score: f32, weights: &[f32], tail: Option<WeightTail<'_>>) -> Result<f64> {
        let mut total = 0.0;
        let mut accumulate = |values: &[f32]| {
            for group in values.chunks(PAGE_NODES) {
                self.cancel.check()?;
                for &w in group {
                    if self.validate && (!w.is_finite() || w < 0.0) {
                        return Err(Error::InvalidArgument(
                            "PageRank requires finite non-negative weights".into(),
                        ));
                    }
                    total += f64::from(w);
                }
            }
            Ok(())
        };
        accumulate(weights)?;
        if let Some(tail) = tail {
            tail.visit(|values| {
                self.work.weights_read_ahead += values.len() as u64;
                accumulate(values)
            })?;
        }
        if total == 0.0 {
            self.dangling += f64::from(score);
            return Ok(0.0);
        }
        Ok(self.alpha * f64::from(score) / total)
    }

    fn add(&mut self, ids: &[u32], weights: &[f32], scale: f64) -> Result<()> {
        self.work.edges_scanned += ids.len() as u64;
        if scale != 0.0 {
            for (group, (ids, w)) in ids
                .chunks(PAGE_NODES)
                .zip(weights.chunks(PAGE_NODES))
                .enumerate()
            {
                if group > 0 {
                    self.cancel.check()?;
                }
                self.incoming.add(ids, w, scale)?;
            }
        }
        Ok(())
    }
}
