//! Disk-only CPU kernels. Vertex state is reused across pivots. The input
//! remains partitioned, including during the reverse pass of Brandes.

use tg_core::{DiskGraphCatalog, Error, Result};

use crate::centrality::{Distances, dependency, scale_betweenness, select_pivot_samples};

struct Search {
    dist: Vec<i32>,
    order: Vec<u32>,
    levels: Vec<usize>,
    next: Vec<u32>,
}

impl Search {
    fn new(n: usize) -> Self {
        Self {
            dist: vec![-1; n],
            order: Vec::with_capacity(n),
            levels: Vec::new(),
            next: Vec::new(),
        }
    }

    /// For a reverse search we stream incoming candidates. Only sources
    /// touching the previous level can be activated in this pass.
    fn run(
        &mut self,
        catalog: &DiskGraphCatalog,
        source: u32,
        reverse: bool,
        mut sigma: Option<&mut [f64]>,
    ) -> Result<()> {
        self.dist.fill(-1);
        self.order.clear();
        self.levels.clear();
        self.order.push(source);
        self.dist[source as usize] = 0;
        if let Some(paths) = sigma.as_deref_mut() {
            paths.fill(0.0);
            paths[source as usize] = 1.0;
        }
        let mut start = 0;
        while start < self.order.len() {
            let end = self.order.len();
            let level = self.levels.len() as i32;
            self.levels.push(start);
            self.order[start..end].sort_unstable();
            let dist = &mut self.dist;
            if reverse {
                catalog.stream_chunks_ping_pong(|chunk| {
                    for u in chunk.start_node..chunk.start_node + chunk.num_nodes {
                        if dist[u] == -1
                            && chunk
                                .neighbors_of_global(u)
                                .0
                                .iter()
                                .any(|&v| dist[v as usize] == level)
                        {
                            dist[u] = level + 1;
                            self.order.push(u as u32);
                        }
                    }
                    Ok(())
                })?;
            } else {
                catalog.visit_sorted_rows(&self.order[start..end], |u, row, _| {
                    for &v in row {
                        let w = v as usize;
                        if dist[w] < 0 {
                            dist[w] = level + 1;
                            self.next.push(v);
                        }
                        if dist[w] == level + 1
                            && let Some(paths) = sigma.as_deref_mut()
                        {
                            paths[w] += paths[u];
                        }
                    }
                })?;
                self.order.append(&mut self.next);
            }
            start = end;
        }
        self.levels.push(start);
        Ok(())
    }
}

pub(crate) fn compute_betweenness_centrality_ooc_stream(
    catalog: &DiskGraphCatalog,
    k: Option<usize>,
    normalized: bool,
) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok(Vec::new());
    }
    let pivots = pivots(n, k)?;
    let mut search = Search::new(n);
    let mut sigma = vec![0.0; n];
    let mut delta = vec![0.0; n];
    let mut total = vec![0.0; n];
    for &src in &pivots {
        search.run(catalog, src, false, Some(&mut sigma))?;
        delta.fill(0.0);
        // Leaves have zero dependency, and the source is excluded from its own score.
        for span in search.levels.windows(2).skip(1).rev().skip(1) {
            catalog.visit_sorted_rows(&search.order[span[0]..span[1]], |u, row, _| {
                delta[u] = dependency(u, row, &search.dist, &sigma, &delta);
                total[u] += delta[u];
            })?;
        }
    }
    Ok(scale_betweenness(
        total,
        pivots.len(),
        catalog.directed,
        normalized,
    ))
}

fn pivots(n: usize, k: Option<usize>) -> Result<Vec<u32>> {
    if k == Some(0) {
        return Err(Error::InvalidArgument(
            "k_samples must be >= 1 when specified".into(),
        ));
    }
    Ok(select_pivot_samples(n, k))
}

pub(crate) fn compute_closeness_or_harmonic_ooc_stream(
    catalog: &DiskGraphCatalog,
    k: Option<usize>,
    harmonic: bool,
) -> Result<Vec<f32>> {
    let n = catalog.num_nodes;
    if n < 2 {
        return Ok(vec![0.0; n]);
    }
    let pivots = pivots(n, k)?;
    let sampled = pivots.len() < n;
    let mut search = Search::new(n);
    let mut stats = vec![Distances::default(); n];
    for &src in &pivots {
        search.run(catalog, src, sampled && catalog.directed, None)?;
        for &v in &search.order {
            let u = if sampled { v } else { src };
            stats[u as usize].add(search.dist[v as usize]);
        }
    }
    let count = if sampled { pivots.len() } else { n - 1 };
    Ok(stats.iter().map(|s| s.score(harmonic, count)).collect())
}
