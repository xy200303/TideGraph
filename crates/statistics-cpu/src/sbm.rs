//! Fixed-membership SBM. Both layouts visit each source row once. An
//! undirected edge contributes exactly once, in its lower-to-higher direction.
use tg_core::{CancellationToken, CsrGraph, DiskGraphCatalog, Error, Result};
use tg_statistics::{SbmEstimates, SbmMembership, SbmPair, SbmUnavailable};

fn array<T>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(data)
}

pub fn sbm_workspace_bytes(max_degree: usize) -> Result<usize> {
    max_degree
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| Error::InvalidArgument("SBM row size overflow".into()))
}

struct Counter<'a> {
    labels: &'a [u32],
    scratch: Vec<u32>,
    estimates: SbmEstimates,
    cancel: &'a CancellationToken,
}

impl<'a> Counter<'a> {
    fn new(
        input: SbmMembership<'a>,
        max_degree: usize,
        cancel: &'a CancellationToken,
    ) -> Result<Self> {
        cancel.check()?;
        let nodes = input.labels().len();
        let mut sizes = array(input.groups())?;
        sizes.resize(input.groups(), 0u64);
        for batch in input.labels().chunks(4096) {
            cancel.check()?;
            for &label in batch {
                sizes[label as usize] += 1;
            }
        }
        let mut pairs = array(input.pair_count()?)?;
        for right in 0..sizes.len() {
            for left in 0..=right {
                if left.is_multiple_of(4096) {
                    cancel.check()?;
                }
                let possible_dyads = if left == right {
                    sizes[left] * sizes[left].saturating_sub(1) / 2
                } else {
                    sizes[left] * sizes[right]
                };
                pairs.push(SbmPair {
                    left: left as u32,
                    right: right as u32,
                    possible_dyads,
                    observed_edges: 0,
                    probability: None,
                    reason: None,
                });
            }
        }
        let n = nodes as u64;
        Ok(Self {
            labels: input.labels(),
            scratch: array(max_degree)?,
            cancel,
            estimates: SbmEstimates {
                group_sizes: sizes,
                pairs,
                possible_dyads: n * n.saturating_sub(1) / 2,
                observed_edges: 0,
            },
        })
    }

    fn row(&mut self, u: usize, indices: &[u32], weights: &[f32]) -> Result<()> {
        if u.is_multiple_of(4096) {
            self.cancel.check()?;
        }
        if indices.len() > self.scratch.capacity()
            || indices.len() != weights.len()
            || u >= self.labels.len()
        {
            return Err(Error::InvalidArgument("invalid SBM input row".into()));
        }
        for batch in weights.chunks(4096) {
            self.cancel.check()?;
            if batch.iter().any(|&w| w != 1.) {
                return Err(Error::InvalidArgument(
                    "binary SBM requires unit edge weights".into(),
                ));
            }
        }
        let ordered = if indices.is_sorted() {
            indices
        } else {
            self.scratch.clear();
            self.scratch.extend_from_slice(indices);
            self.scratch.sort_unstable();
            self.scratch.as_slice()
        };
        let mut prev = None;
        let a = self.labels[u];
        for part in ordered.chunks(4096) {
            self.cancel.check()?;
            for &v in part {
                if v as usize == u || prev == Some(v) || v as usize >= self.labels.len() {
                    return Err(Error::InvalidArgument(
                        "SBM needs a simple graph without loops or repeated neighbors".into(),
                    ));
                }
                prev = Some(v);
                if u < v as usize {
                    let b = self.labels[v as usize];
                    let pair = self
                        .estimates
                        .pair_mut(a, b)
                        .ok_or_else(|| Error::Internal("missing SBM pair".into()))?;
                    pair.observed_edges += 1;
                    self.estimates.observed_edges += 1;
                }
            }
        }
        Ok(())
    }

    fn finish(mut self, logical_edges: usize) -> Result<SbmEstimates> {
        if self.estimates.observed_edges != logical_edges as u64 {
            return Err(Error::InvalidArgument(
                "SBM logical edge count mismatch".into(),
            ));
        }
        for batch in self.estimates.pairs.chunks_mut(4096) {
            self.cancel.check()?;
            for pair in batch {
                if pair.observed_edges > pair.possible_dyads {
                    return Err(Error::InvalidArgument(
                        "SBM group count exceeds dyads".into(),
                    ));
                }
                if pair.possible_dyads == 0 {
                    pair.reason = Some(SbmUnavailable::NoDyads);
                } else {
                    pair.probability =
                        Some(pair.observed_edges as f64 / pair.possible_dyads as f64);
                }
            }
        }
        Ok(self.estimates)
    }
}

pub fn sbm_analytic_cpu(
    csr: &CsrGraph,
    input: SbmMembership<'_>,
    cancel: &CancellationToken,
) -> Result<SbmEstimates> {
    input.validate_graph(
        csr.num_nodes,
        csr.directed,
        csr.timestamps_ms.is_some(),
        csr.edge_counts().self_loops,
    )?;
    let mut counter = Counter::new(input, csr.max_degree as usize, cancel)?;
    for (u, span) in csr.indptr.windows(2).enumerate() {
        let range = span[0] as usize..span[1] as usize;
        counter.row(u, &csr.indices[range.clone()], &csr.weights[range])?;
    }
    counter.finish(csr.edge_counts().logical)
}

pub fn sbm_analytic_ooc_stream(
    disk: &DiskGraphCatalog,
    input: SbmMembership<'_>,
    cancel: &CancellationToken,
) -> Result<(SbmEstimates, usize)> {
    let mut chunks_read = 0;
    input.validate_graph(
        disk.num_nodes,
        disk.directed,
        disk.has_timestamps,
        disk.edge_counts().self_loops,
    )?;
    let mut counter = Counter::new(input, disk.max_degree as usize, cancel)?;
    for idx in 0..disk.num_chunks {
        cancel.check()?;
        let chunk = disk.read_chunk(idx)?;
        chunks_read += 1;
        for u in chunk.start_node..chunk.start_node + chunk.num_nodes {
            let (indices, weights) = chunk.neighbors_of_global(u);
            counter.row(u, indices, weights)?;
        }
    }
    Ok((counter.finish(disk.edge_counts().logical)?, chunks_read))
}
