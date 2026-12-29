//! Both products preserve the edge order within each sum, including
//! repeated destinations and rows split across reader windows.
use rayon::prelude::*;
use tg_core::{CancellationToken, CsrGraph, IncomingCscIndex, Result, catalog::EdgeSweep};

pub(super) trait Products {
    fn incoming(&self, input: &[f32], output: &mut [f32]) -> Result<()>;
    fn outgoing(&self, input: &[f32], output: &mut [f32]) -> Result<()>;
}

pub(super) struct Pull<'a>(pub &'a CsrGraph, pub &'a IncomingCscIndex);

impl Products for Pull<'_> {
    fn incoming(&self, input: &[f32], output: &mut [f32]) -> Result<()> {
        let Self(graph, csc) = *self;
        output.par_iter_mut().enumerate().for_each(|(v, slot)| {
            let mut sum = 0.;
            for p in csc.indptr[v]..csc.indptr[v + 1] {
                sum += input[csc.srcs[p] as usize] * graph.weights[csc.edge_ids[p]];
            }
            *slot = sum;
        });
        Ok(())
    }

    fn outgoing(&self, input: &[f32], output: &mut [f32]) -> Result<()> {
        let graph = self.0;
        output.par_iter_mut().enumerate().for_each(|(u, slot)| {
            let mut sum = 0.;
            for p in graph.indptr[u] as usize..graph.indptr[u + 1] as usize {
                sum += input[graph.indices[p] as usize] * graph.weights[p];
            }
            *slot = sum;
        });
        Ok(())
    }
}

pub(super) struct Stream<'a>(EdgeSweep<'a>, CancellationToken);

impl<'a> Stream<'a> {
    pub fn new(input: EdgeSweep<'a>) -> Self {
        Self(input, CancellationToken::default())
    }
}

impl Products for Stream<'_> {
    fn incoming(&self, input: &[f32], output: &mut [f32]) -> Result<()> {
        output.fill(0.);
        self.0.for_each_page(&self.1, |page| {
            for (row, span) in page.indptr.windows(2).enumerate() {
                let value = input[page.start_node + row];
                for p in span[0] as usize..span[1] as usize {
                    output[page.indices[p] as usize] += value * page.weights[p];
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    fn outgoing(&self, input: &[f32], output: &mut [f32]) -> Result<()> {
        output.fill(0.);
        self.0.for_each_page(&self.1, |page| {
            for (row, span) in page.indptr.windows(2).enumerate() {
                let slot = &mut output[page.start_node + row];
                // A previous page may already have contributed to this row.
                let mut sum = *slot;
                for p in span[0] as usize..span[1] as usize {
                    sum += input[page.indices[p] as usize] * page.weights[p];
                }
                *slot = sum;
            }
            Ok(())
        })?;
        Ok(())
    }
}
