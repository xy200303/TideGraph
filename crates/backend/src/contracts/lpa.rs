//! CPU voting rule for local rows and partition rows. The caller owns
//! and reuses the row workspace. Input IDs are labels, not vertex IDs.
pub fn vote_cpu(votes: &mut [(u32, f32)], current: u32, global_row: u32, iter: u32) -> u32 {
    votes.sort_unstable_by_key(|v| v.0);
    let (mut best, mut weight) = (current, -1.0f32);
    for group in votes.chunk_by(|a, b| a.0 == b.0) {
        let label = group[0].0;
        let sum = group.iter().map(|v| v.1).sum::<f32>();
        if sum > weight + 1e-6 || ((sum - weight).abs() <= 1e-6 && label < best) {
            best = label;
            weight = sum;
        }
    }
    if (global_row ^ iter) & 1 == 0 {
        best
    } else {
        best.min(current)
    }
}

use crate::{CommunityResult, symmetric::column};
use tg_core::{CsrGraph, DiskGraphCatalog, Result, ResultBuffer};

pub fn initial(n: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut labels = column(n, 0u32)?;
    for (i, value) in labels.iter_mut().enumerate() {
        *value = i as u32;
    }
    Ok((labels, column(n, 0u32)?))
}

pub fn compact(labels: &mut [u32], map: &mut [u32]) -> usize {
    map.fill(u32::MAX);
    let mut count = 0;
    for label in labels {
        let id = &mut map[*label as usize];
        if *id == u32::MAX {
            *id = count;
            count += 1;
        }
        *label = *id;
    }
    count as usize
}

struct Score {
    labels: ResultBuffer<u32>,
    strengths: Vec<f64>,
    internal: f64,
    total: f64,
}

impl Score {
    fn new(labels: ResultBuffer<u32>, groups: usize) -> Result<Self> {
        Ok(Self {
            labels,
            strengths: column(groups, 0.)?,
            internal: 0.,
            total: 0.,
        })
    }

    fn add(&mut self, start: usize, indptr: &[i64], indices: &[u32], weights: &[f32]) {
        for (i, p) in indptr.windows(2).enumerate() {
            let a = self.labels[start + i] as usize;
            for j in p[0] as usize..p[1] as usize {
                let w = f64::from(weights[j]);
                if w <= 0. {
                    continue;
                }
                let b = self.labels[indices[j] as usize] as usize;
                self.total += w;
                self.strengths[a] += 0.5 * w;
                self.strengths[b] += 0.5 * w;
                if a == b {
                    self.internal += w;
                }
            }
        }
    }

    fn finish(self) -> CommunityResult {
        let modularity = if self.total > 0. {
            self.internal / self.total
                - self
                    .strengths
                    .iter()
                    .map(|s| (s / self.total).powi(2))
                    .sum::<f64>()
        } else {
            0.
        };
        CommunityResult {
            labels: self.labels,
            num_communities: self.strengths.len(),
            modularity,
        }
    }
}

/// Account positive original arcs at both endpoints, including loops
/// once. Voting uses a different projection and cannot supply this score.
pub fn score_csr(
    g: &CsrGraph,
    current: ResultBuffer<u32>,
    groups: usize,
) -> Result<CommunityResult> {
    let _strengths = g.resource_budget().reserve_output::<f64>(groups)?;
    let mut score = Score::new(current, groups)?;
    score.add(0, &g.indptr, &g.indices, &g.weights);
    Ok(score.finish())
}

pub fn score_disk(
    catalog: &DiskGraphCatalog,
    current: ResultBuffer<u32>,
    groups: usize,
) -> Result<CommunityResult> {
    let budget = catalog.resource_budget();
    let _strengths = budget.reserve_output::<f64>(groups)?;
    let _window = budget.reserve_output::<u8>(catalog.single_window_bytes()?)?;
    let mut score = Score::new(current, groups)?;
    for index in 0..catalog.num_chunks {
        let c = catalog.read_chunk(index)?;
        score.add(c.start_node, &c.indptr, &c.indices, &c.weights);
    }
    Ok(score.finish())
}
