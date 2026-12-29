//! Choose a representation once per fit. Every IRLS evaluation, covariance
//! pass and bootstrap replicate sees the same population (or sampled pairs).
use super::dyads::{DyadRecord, enumerate_or_sample_dyads};
use super::observation::SimpleErgmGraph;
use super::terms::PreparedTerm;
use rayon::prelude::*;

pub(super) enum Design<'a> {
    Cached {
        dyads: Vec<DyadRecord>,
        values: Vec<f64>,
        width: usize,
    },
    Sampled {
        graph: &'a SimpleErgmGraph,
        terms: &'a [PreparedTerm],
        dyads: Vec<DyadRecord>,
    },
    Full {
        graph: &'a SimpleErgmGraph,
        terms: &'a [PreparedTerm],
    },
}

impl<'a> Design<'a> {
    pub(super) fn prepare(
        graph: &'a SimpleErgmGraph,
        terms: &'a [PreparedTerm],
        full: bool,
        negatives: usize,
        seed: u64,
        cache_rows: usize,
    ) -> Self {
        let width = terms.len();
        let count = graph.pos_edges.len().saturating_add(negatives);
        let cache =
            count <= cache_rows && count.saturating_mul(width) <= cache_rows.saturating_mul(8);
        if full && !cache {
            return Self::Full { graph, terms };
        }
        let dyads = enumerate_or_sample_dyads(graph, full, negatives, seed);
        if !cache {
            return Self::Sampled {
                graph,
                terms,
                dyads,
            };
        }
        let mut values = vec![0.0; count * width];
        values
            .par_chunks_mut(width)
            .zip(dyads.par_iter())
            .for_each(|(row, d)| {
                graph.eval_change_stats(terms, d.u as usize, d.v as usize, d.is_edge, row);
            });
        Self::Cached {
            dyads,
            values,
            width,
        }
    }

    pub(super) fn len(&self) -> u64 {
        match self {
            Self::Cached { dyads, .. } | Self::Sampled { dyads, .. } => dyads.len() as u64,
            Self::Full { graph, .. } => graph.total_dyads(),
        }
    }

    pub(super) fn fold<T: Send>(
        &self,
        init: impl Fn() -> T + Sync + Send,
        visit: impl Fn(&mut T, &DyadRecord, &[f64]) + Sync + Send,
        merge: impl Fn(T, T) -> T + Sync + Send,
    ) -> T {
        match self {
            Self::Cached {
                dyads,
                values,
                width,
            } => dyads
                .par_iter()
                .zip(values.par_chunks(*width))
                .fold(&init, |mut acc, (d, x)| {
                    visit(&mut acc, d, x);
                    acc
                })
                .reduce(&init, merge),
            Self::Sampled {
                graph,
                terms,
                dyads,
            } => dyads
                .par_iter()
                .fold(
                    || (init(), vec![0.; terms.len()]),
                    |(mut acc, mut x), d| {
                        graph.eval_change_stats(
                            terms,
                            d.u as usize,
                            d.v as usize,
                            d.is_edge,
                            &mut x,
                        );
                        visit(&mut acc, d, &x);
                        (acc, x)
                    },
                )
                .map(|(acc, _)| acc)
                .reduce(&init, merge),
            Self::Full { graph, terms } => (0..graph.num_nodes)
                .into_par_iter()
                .fold(
                    || (init(), vec![0.; terms.len()]),
                    |(mut acc, mut x), u| {
                        // The sorted CSR cursor advances once per observed edge.
                        // The diagonal is excluded and undirected pairs appear once.
                        let neighbors = graph.out_nbrs(u);
                        let start = if graph.directed { 0 } else { u + 1 };
                        let mut cursor = neighbors.partition_point(|&v| (v as usize) < start);
                        for v in start..graph.num_nodes {
                            if u == v {
                                continue;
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
                        (acc, x)
                    },
                )
                .map(|(acc, _)| acc)
                .reduce(&init, merge),
        }
    }
}
