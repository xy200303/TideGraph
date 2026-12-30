//! Choose a representation once per fit. Every IRLS evaluation, covariance
//! pass and bootstrap replicate sees the same population (or sampled pairs).
use super::dyads::{DyadRecord, enumerate_or_sample_dyads};
use super::observation::SimpleErgmGraph;
use super::terms::PreparedTerm;
use rayon::prelude::*;
use tg_core::{Error, Result, Workspace, WorkspaceBuffer};

pub(super) enum Design<'a> {
    Cached {
        dyads: WorkspaceBuffer<DyadRecord>,
        values: WorkspaceBuffer<f64>,
        width: usize,
    },
    Sampled {
        graph: &'a SimpleErgmGraph,
        terms: &'a [PreparedTerm],
        dyads: WorkspaceBuffer<DyadRecord>,
    },
    Full {
        graph: &'a SimpleErgmGraph,
        terms: &'a [PreparedTerm],
    },
}

impl<'a> Design<'a> {
    pub(super) fn prepare(
        graph: &'a SimpleErgmGraph,
        ws: &Workspace,
        terms: &'a [PreparedTerm],
        full: bool,
        negatives: usize,
        seed: u64,
        cache_rows: usize,
    ) -> Result<Self> {
        ws.check_cancelled()?;
        let width = terms.len();
        let count = graph.pos_edges.len().saturating_add(negatives);
        let want_cache =
            count <= cache_rows && count.saturating_mul(width) <= cache_rows.saturating_mul(8);

        if full {
            if !want_cache {
                return Ok(Self::Full { graph, terms });
            }
            let dyads = match enumerate_or_sample_dyads(graph, ws, true, negatives, seed) {
                Ok(d) => d,
                // Full-dyad CSR cursor streaming evaluates the exact same population without
                // materializing a dyad table or changing `method_used` / `evaluated_dyads`.
                Err(Error::BudgetExceeded { .. }) => return Ok(Self::Full { graph, terms }),
                Err(err) => return Err(err),
            };
            let matrix_len = match count.checked_mul(width) {
                Some(len) => len,
                None => return Ok(Self::Full { graph, terms }),
            };
            let mut values = match ws.alloc_filled::<f64>(matrix_len, 0.0) {
                Ok(v) => v,
                Err(Error::BudgetExceeded { .. }) => {
                    drop(dyads);
                    return Ok(Self::Full { graph, terms });
                }
                Err(err) => return Err(err),
            };
            Self::populate_cached_values(graph, ws, terms, &dyads, &mut values, width)?;
            return Ok(Self::Cached {
                dyads,
                values,
                width,
            });
        }

        // Sampled Case-Control MPLE: the sampled pair list is mandatory so every IRLS step,
        // sandwich pass, and bootstrap replicate shares the exact requested sample size.
        let dyads = enumerate_or_sample_dyads(graph, ws, false, negatives, seed)?;
        if !want_cache {
            return Ok(Self::Sampled {
                graph,
                terms,
                dyads,
            });
        }
        let Some(matrix_len) = dyads.len().checked_mul(width) else {
            return Ok(Self::Sampled {
                graph,
                terms,
                dyads,
            });
        };
        let mut values = match ws.alloc_filled::<f64>(matrix_len, 0.0) {
            Ok(v) => v,
            Err(Error::BudgetExceeded { .. }) => {
                return Ok(Self::Sampled {
                    graph,
                    terms,
                    dyads,
                });
            }
            Err(err) => return Err(err),
        };
        Self::populate_cached_values(graph, ws, terms, &dyads, &mut values, width)?;
        Ok(Self::Cached {
            dyads,
            values,
            width,
        })
    }

    fn populate_cached_values(
        graph: &SimpleErgmGraph,
        ws: &Workspace,
        terms: &[PreparedTerm],
        dyads: &[DyadRecord],
        values: &mut [f64],
        width: usize,
    ) -> Result<()> {
        values
            .par_chunks_mut(width)
            .zip(dyads.par_iter())
            .enumerate()
            .try_for_each(|(idx, (row, d))| -> Result<()> {
                if (idx & 2047) == 0 {
                    ws.check_cancelled()?;
                }
                graph.eval_change_stats(terms, d.u as usize, d.v as usize, d.is_edge, row);
                Ok(())
            })
    }

    pub(super) fn len(&self) -> u64 {
        match self {
            Self::Cached { dyads, .. } | Self::Sampled { dyads, .. } => dyads.len() as u64,
            Self::Full { graph, .. } => graph.total_dyads(),
        }
    }

    pub(super) fn try_fold<T: Send>(
        &self,
        ws: &Workspace,
        init: impl Fn() -> Result<T> + Sync + Send,
        visit: impl Fn(&mut T, &DyadRecord, &[f64]) + Sync + Send,
        merge: impl Fn(T, T) -> T + Sync + Send,
    ) -> Result<T> {
        ws.check_cancelled()?;
        let folded = match self {
            Self::Cached {
                dyads,
                values,
                width,
            } => dyads
                .as_slice()
                .par_iter()
                .zip(values.as_slice().par_chunks(*width))
                .enumerate()
                .fold(&init, |acc, (idx, (d, x))| -> Result<T> {
                    let mut acc = acc?;
                    if (idx & 2047) == 0 {
                        ws.check_cancelled()?;
                    }
                    visit(&mut acc, d, x);
                    Ok(acc)
                })
                .try_reduce_with(|a, b| Ok(merge(a, b))),
            Self::Sampled {
                graph,
                terms,
                dyads,
            } => dyads
                .as_slice()
                .par_iter()
                .enumerate()
                .fold(
                    || Ok((init()?, ws.alloc_filled(terms.len(), 0f64)?)),
                    |state, (idx, d)| -> Result<(T, tg_core::WorkspaceBuffer<f64>)> {
                        let (mut acc, mut x) = state?;
                        if (idx & 1023) == 0 {
                            ws.check_cancelled()?;
                        }
                        graph.eval_change_stats(
                            terms,
                            d.u as usize,
                            d.v as usize,
                            d.is_edge,
                            &mut x,
                        );
                        visit(&mut acc, d, &x);
                        Ok((acc, x))
                    },
                )
                .map(|res| res.map(|(acc, _)| acc))
                .try_reduce_with(|a, b| Ok(merge(a, b))),
            Self::Full { graph, terms } => (0..graph.num_nodes)
                .into_par_iter()
                .fold(
                    || Ok((init()?, ws.alloc_filled(terms.len(), 0f64)?)),
                    |state, u| -> Result<(T, tg_core::WorkspaceBuffer<f64>)> {
                        let (mut acc, mut x) = state?;
                        ws.check_cancelled()?;
                        let neighbors = graph.out_nbrs(u);
                        let start = if graph.directed { 0 } else { u + 1 };
                        let mut cursor = neighbors.partition_point(|&v| (v as usize) < start);
                        for v in start..graph.num_nodes {
                            if u == v {
                                continue;
                            }
                            if ((v - start) & 2047) == 0 {
                                ws.check_cancelled()?;
                            }
                            let edge = neighbors.get(cursor) == Some(&(v as u32));
                            cursor += usize::from(edge);
                            let d = DyadRecord {
                                u: u as u32,
                                v: v as u32,
                                is_edge: edge,
                            };
                            graph.eval_change_stats(terms, u, v, edge, &mut x);
                            visit(&mut acc, &d, &x);
                        }
                        Ok((acc, x))
                    },
                )
                .map(|res| res.map(|(acc, _)| acc))
                .try_reduce_with(|a, b| Ok(merge(a, b))),
        };
        folded.unwrap_or_else(init)
    }
}
