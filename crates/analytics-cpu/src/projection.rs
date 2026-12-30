//! Shared deduplicated symmetric simple-graph CSR projection (`SimpleUndirCsr`, loopless).

use rayon::prelude::*;
use tg_core::{CsrGraph, Error, Result, WorkspaceBuffer};

pub(crate) struct SimpleUndirCsr {
    pub(crate) num_nodes: usize,
    pub(crate) indptr: WorkspaceBuffer<usize>,
    pub(crate) indices: WorkspaceBuffer<u32>,
    pub(crate) weights: WorkspaceBuffer<f32>,
}

impl SimpleUndirCsr {
    /// Build a deduplicated, self-loop-free symmetric CSR keeping the minimum edge weight
    /// (when `keep_max_weight == false`, for shortest-path / Steiner tasks) or maximum edge weight
    /// (when `keep_max_weight == true`, for maximum-weight matching).
    pub(crate) fn from_csr(graph: &CsrGraph, keep_max_weight: bool) -> Result<Self> {
        let n = graph.num_nodes;
        let ws = graph.workspace();
        let slots = graph
            .num_edges()
            .checked_mul(1 + usize::from(graph.directed))
            .ok_or_else(|| Error::InvalidArgument("projection overflow".into()))?;
        let mut raw_pairs = ws.with_capacity::<(u32, u32, f32)>(slots)?;
        for u in 0..n {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let u32_u = u as u32;
            for pos in s..e {
                let v = graph.indices[pos];
                let w = graph.weights[pos];
                if !w.is_finite() {
                    return Err(Error::InvalidArgument(
                        "graph contains non-finite (NaN/Inf) edge weight".into(),
                    ));
                }
                if u32_u == v {
                    continue;
                }
                raw_pairs.push((u32_u, v, w))?;
                if graph.directed {
                    raw_pairs.push((v, u32_u, w))?;
                }
            }
        }

        raw_pairs.par_sort_unstable_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| {
                if keep_max_weight {
                    b.2.total_cmp(&a.2)
                } else {
                    a.2.total_cmp(&b.2)
                }
            })
        });

        let mut indptr = ws.alloc_filled(n + 1, 0_usize)?;
        let mut indices = ws.with_capacity(raw_pairs.len())?;
        let mut weights = ws.with_capacity(raw_pairs.len())?;

        let mut prev_uv: Option<(u32, u32)> = None;
        for &(u, v, w) in raw_pairs.iter() {
            if prev_uv == Some((u, v)) {
                continue;
            }
            prev_uv = Some((u, v));
            indptr[u as usize + 1] += 1;
            indices.push(v)?;
            weights.push(w)?;
        }
        for u in 0..n {
            indptr[u + 1] += indptr[u];
        }

        Ok(Self {
            num_nodes: n,
            indptr,
            indices,
            weights,
        })
    }

    #[inline]
    pub(crate) fn degree(&self, u: usize) -> usize {
        self.indptr[u + 1] - self.indptr[u]
    }

    #[inline]
    pub(crate) fn neighbors(&self, u: usize) -> &[u32] {
        &self.indices[self.indptr[u]..self.indptr[u + 1]]
    }

    #[inline]
    pub(crate) fn row(&self, u: usize) -> (&[u32], &[f32]) {
        let s = self.indptr[u];
        let e = self.indptr[u + 1];
        (&self.indices[s..e], &self.weights[s..e])
    }
}
