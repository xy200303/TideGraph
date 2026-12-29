//! Synchronous weighted voting. A directed vote uses the maximum
//! incident weight per neighbor. Scoring uses every positive original
//! arc, including loops and parallel edges.
use rayon::prelude::*;
use tg_backend::{CommunityResult, lpa::vote_cpu};
use tg_backend::{
    lpa::{compact, initial, score_csr, score_disk},
    symmetric::{Rows, max_by_neighbor},
};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

type Row = Vec<(u32, f32)>;

fn buffer(capacity: usize) -> Result<Row> {
    let mut row = Vec::new();
    row.try_reserve_exact(capacity)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(row)
}

fn choose(row: &mut Row, directed: bool, labels: &[u32], u: usize, iter: u32) -> u32 {
    if directed {
        max_by_neighbor(row);
    }
    for pair in row.iter_mut() {
        pair.0 = labels[pair.0 as usize];
    }
    vote_cpu(row, labels[u], u as u32, iter)
}

pub fn compute_lpa_cpu_rayon(g: &CsrGraph, max_iters: u32) -> Result<CommunityResult> {
    let n = g.num_nodes;
    let budget = g.resource_budget();
    let _output = budget.reserve_output::<u32>(n)?;
    let _next = budget.reserve_output::<u32>(n)?;
    let (mut current, mut next) = initial(n)?;
    if n == 0 {
        return Ok(CommunityResult {
            labels: current,
            num_communities: 0,
            modularity: 0.,
        });
    }
    {
        let csc = g.directed.then(|| g.incoming_csc()).transpose()?;
        let width = n.div_ceil(rayon::current_num_threads());
        // Each task has one buffer sized to its actual largest row.
        let maxima: Vec<_> = (0..n)
            .step_by(width)
            .map(|first| {
                (first..(first + width).min(n))
                    .map(|u| {
                        (g.indptr[u + 1] - g.indptr[u]) as usize
                            + csc.as_ref().map_or(0, |r| r.indptr[u + 1] - r.indptr[u])
                    })
                    .max()
                    .unwrap_or_default()
            })
            .collect();
        let _scratch = budget.reserve_output::<(u32, f32)>(maxima.iter().sum())?;
        let mut buffers = maxima.into_iter().map(buffer).collect::<Result<Vec<_>>>()?;
        for iter in 0..max_iters.max(1) {
            let changed: usize = next
                .par_chunks_mut(width)
                .zip(buffers.par_iter_mut())
                .enumerate()
                .map(|(block, (out, row))| {
                    let mut count = 0;
                    for (i, slot) in out.iter_mut().enumerate() {
                        let u = block * width + i;
                        row.clear();
                        row.extend(
                            (g.indptr[u] as usize..g.indptr[u + 1] as usize)
                                .map(|j| (g.indices[j], g.weights[j])),
                        );
                        if let Some(r) = &csc {
                            for j in r.indptr[u]..r.indptr[u + 1] {
                                if r.srcs[j] as usize != u {
                                    row.push((r.srcs[j], g.weights[r.edge_ids[j]]));
                                }
                            }
                        }
                        *slot = choose(row, g.directed, &current, u, iter);
                        count += usize::from(*slot != current[u]);
                    }
                    count
                })
                .sum();
            std::mem::swap(&mut current, &mut next);
            if changed == 0 {
                break;
            }
        }
    }
    let groups = compact(&mut current, &mut next);
    drop(next);
    drop(_next);
    score_csr(g, current, groups)
}

pub fn compute_lpa_ooc_stream(
    catalog: &DiskGraphCatalog,
    max_iters: u32,
) -> Result<CommunityResult> {
    let n = catalog.num_nodes;
    let budget = catalog.resource_budget();
    let _output = budget.reserve_output::<u32>(n)?;
    let _next = budget.reserve_output::<u32>(n)?;
    let (mut current, mut next) = initial(n)?;
    if n == 0 {
        return Ok(CommunityResult {
            labels: current,
            num_communities: 0,
            modularity: 0.,
        });
    }
    {
        let mut rows = Rows::new(catalog)?;
        let _scratch = budget.reserve_output::<(u32, f32)>(rows.max_row())?;
        let mut row = buffer(rows.max_row())?;
        for iter in 0..max_iters.max(1) {
            let mut changed = false;
            rows.visit(|u, indices, weights, incoming| {
                row.clear();
                row.extend(indices.iter().copied().zip(weights.iter().copied()));
                if let Some(r) = incoming {
                    r.visit(u, |v, w| row.push((v, w)))?;
                }
                next[u] = choose(&mut row, catalog.directed, &current, u, iter);
                changed |= next[u] != current[u];
                Ok(())
            })?;
            std::mem::swap(&mut current, &mut next);
            if !changed {
                break;
            }
        }
    }
    let groups = compact(&mut current, &mut next);
    drop(next);
    drop(_next);
    score_disk(catalog, current, groups)
}
