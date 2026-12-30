//! Disk-only CPU kernels. Vertex state is reused across pivots. The input
//! remains partitioned, including during the reverse pass of Brandes.

use tg_backend::BetweennessStats;
use tg_core::{DiskGraphCatalog, Error, Result, ResultBuffer, Workspace, WorkspaceBuffer};

use crate::centrality::{
    Distances, dependency, scale_betweenness_into, select_pivot_samples_in_workspace,
};

struct Search {
    dist: WorkspaceBuffer<i32>,
    order: WorkspaceBuffer<u32>,
    levels: WorkspaceBuffer<usize>,
    next: WorkspaceBuffer<u32>,
}

impl Search {
    fn try_new(ws: &Workspace, n: usize) -> Result<Self> {
        Ok(Self {
            dist: ws.alloc_filled::<i32>(n, -1)?,
            order: ws.with_capacity::<u32>(n)?,
            levels: ws.with_capacity::<usize>(64.min(n.saturating_add(2)))?,
            next: ws.buffer::<u32>()?,
        })
    }

    /// For a reverse search we stream incoming candidates. Only sources
    /// touching the previous level can be activated in this pass.
    fn run(
        &mut self,
        ws: &Workspace,
        catalog: &DiskGraphCatalog,
        source: u32,
        reverse: bool,
        mut sigma: Option<&mut [f64]>,
    ) -> Result<()> {
        ws.check_cancelled()?;
        self.dist.as_mut_slice().fill(-1);
        self.order.clear();
        self.levels.clear();
        self.order.push(source)?;
        self.dist[source as usize] = 0;
        if let Some(paths) = sigma.as_deref_mut() {
            paths.fill(0.0);
            paths[source as usize] = 1.0;
        }
        let mut start = 0;
        while start < self.order.len() {
            ws.check_cancelled()?;
            let end = self.order.len();
            let level = self.levels.len() as i32;
            self.levels.push(start)?;
            self.order.as_mut_slice()[start..end].sort_unstable();
            let dist = self.dist.as_mut_slice();
            if reverse {
                let order = &mut self.order;
                catalog.stream_chunks_ping_pong(|chunk| {
                    ws.check_cancelled()?;
                    for u in chunk.start_node..chunk.start_node + chunk.num_nodes {
                        if dist[u] == -1
                            && chunk
                                .neighbors_of_global(u)
                                .0
                                .iter()
                                .any(|&v| dist[v as usize] == level)
                        {
                            dist[u] = level + 1;
                            order.push(u as u32)?;
                        }
                    }
                    Ok(())
                })?;
            } else {
                self.next.clear();
                let next = &mut self.next;
                let mut push_err: Option<Error> = None;
                catalog.visit_sorted_rows(&self.order.as_slice()[start..end], |u, row, _| {
                    if push_err.is_some() {
                        return;
                    }
                    for &v in row {
                        let w = v as usize;
                        if dist[w] < 0 {
                            dist[w] = level + 1;
                            if let Err(err) = next.push(v) {
                                push_err = Some(err);
                                return;
                            }
                        }
                        if dist[w] == level + 1
                            && let Some(paths) = sigma.as_deref_mut()
                        {
                            paths[w] += paths[u];
                        }
                    }
                })?;
                if let Some(err) = push_err {
                    return Err(err);
                }
                self.order.extend_from_slice(self.next.as_slice())?;
                self.next.clear();
            }
            start = end;
        }
        self.levels.push(start)?;
        Ok(())
    }
}

pub(crate) fn compute_betweenness_centrality_ooc_stream(
    catalog: &DiskGraphCatalog,
    ws: &Workspace,
    k: Option<usize>,
    normalized: bool,
) -> Result<(ResultBuffer<f32>, BetweennessStats)> {
    ws.check_cancelled()?;
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok((
            ResultBuffer::default(),
            BetweennessStats {
                pivots_evaluated: 0,
                slots_initialized: 0,
                max_live_slots: 0,
            },
        ));
    }
    if k == Some(0) {
        return Err(Error::InvalidArgument(
            "k_samples must be >= 1 when specified".into(),
        ));
    }
    let mut out_scores = ws.alloc_filled::<f32>(n, 0.0)?;
    let full_exact = k.is_none() || k.unwrap_or(n) >= n;
    let sampled_pivots = if full_exact {
        None
    } else {
        Some(select_pivot_samples_in_workspace(ws, n, k.unwrap_or(n))?)
    };
    let pivot_count = sampled_pivots.as_ref().map_or(n, WorkspaceBuffer::len);

    let mut search = Search::try_new(ws, n)?;
    let mut sigma = ws.alloc_filled::<f64>(n, 0.0)?;
    let mut delta = ws.alloc_filled::<f64>(n, 0.0)?;
    let mut total = ws.alloc_filled::<f64>(n, 0.0)?;

    for idx in 0..pivot_count {
        ws.check_cancelled()?;
        let src = match &sampled_pivots {
            Some(buf) => buf[idx],
            None => idx as u32,
        };
        search.run(ws, catalog, src, false, Some(sigma.as_mut_slice()))?;
        delta.as_mut_slice().fill(0.0);
        // Leaves have zero dependency, and the source is excluded from its own score.
        for span in search.levels.as_slice().windows(2).skip(1).rev().skip(1) {
            ws.check_cancelled()?;
            catalog.visit_sorted_rows(
                &search.order.as_slice()[span[0]..span[1]],
                |u, row, _| {
                    let dep = dependency(
                        u,
                        row,
                        search.dist.as_slice(),
                        sigma.as_slice(),
                        delta.as_slice(),
                    );
                    delta[u] = dep;
                    total[u] += dep;
                },
            )?;
        }
    }

    scale_betweenness_into(
        total.as_slice(),
        out_scores.as_mut_slice(),
        pivot_count,
        catalog.directed,
        normalized,
    );
    drop((total, delta, sigma, search, sampled_pivots));
    Ok((
        out_scores.into_result()?,
        BetweennessStats {
            pivots_evaluated: pivot_count,
            slots_initialized: 1,
            max_live_slots: 1,
        },
    ))
}

pub(crate) fn compute_closeness_or_harmonic_ooc_stream(
    catalog: &DiskGraphCatalog,
    ws: &Workspace,
    k: Option<usize>,
    harmonic: bool,
) -> Result<tg_core::ResultBuffer<f32>> {
    ws.check_cancelled()?;
    let n = catalog.num_nodes;
    if k == Some(0) {
        return Err(Error::InvalidArgument(
            "k_samples must be >= 1 when specified".into(),
        ));
    }
    if n < 2 {
        return ws.alloc_filled(n, 0.)?.into_result();
    }
    let pivots = select_pivot_samples_in_workspace(ws, n, k.unwrap_or(n).min(n))?;
    let sampled = pivots.len() < n;
    let mut search = Search::try_new(ws, n)?;
    let mut stats = ws.alloc_filled(n, Distances::default())?;
    for &src in &pivots {
        search.run(ws, catalog, src, sampled && catalog.directed, None)?;
        for &v in search.order.iter() {
            let u = if sampled { v } else { src };
            stats[u as usize].add(search.dist[v as usize]);
        }
    }
    let count = if sampled { pivots.len() } else { n - 1 };
    ws.collect(stats.iter().map(|s| s.score(harmonic, count)))?
        .into_result()
}
