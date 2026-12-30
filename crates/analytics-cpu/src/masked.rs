//! Masked kernels preserve global node IDs. Storage chooses how to visit a row;
//! the same traversal and rank iteration operate on all three inputs.
use tg_backend::{PageRankParams, PageRankResult, SubgraphView, UNREACHABLE_HOP};
use tg_core::{Error, Result, ResultBuffer, Workspace, decode_roaring_bitmap};

trait Neighbors {
    fn visit(&mut self, u: usize, f: impl FnMut(u32, f32)) -> Result<()>;
}
impl<T: crate::rows::Rows> Neighbors for T {
    fn visit(&mut self, u: usize, mut f: impl FnMut(u32, f32)) -> Result<()> {
        let (indices, weights) = self.row(u)?;
        for (&v, &w) in indices.iter().zip(weights) {
            f(v, w);
        }
        Ok(())
    }
}
struct Overlay<'a>(&'a tg_core::CsrGraph, &'a tg_core::DeltaOverlay);
impl Neighbors for Overlay<'_> {
    fn visit(&mut self, u: usize, f: impl FnMut(u32, f32)) -> Result<()> {
        self.1.visit_weighted_row(self.0, u, f);
        Ok(())
    }
}

pub(super) fn bfs_cpu_roaring(
    view: SubgraphView<'_>,
    source: u32,
    mask: &[u8],
) -> Result<ResultBuffer<u32>> {
    match view {
        SubgraphView::Csr(g) => bfs(g, g.num_nodes, &g.workspace(), source, mask),
        SubgraphView::Delta(g, d) => bfs(
            Overlay(g, d),
            d.effective_num_nodes(g),
            &g.workspace(),
            source,
            mask,
        ),
        SubgraphView::Chunks(c) => {
            c.with_adaptive_rows(|rows| bfs(rows, c.num_nodes, &c.workspace(), source, mask))
        }
    }
}
fn bfs(
    mut rows: impl Neighbors,
    n: usize,
    ws: &Workspace,
    source: u32,
    mask: &[u8],
) -> Result<ResultBuffer<u32>> {
    if source as usize >= n {
        return Err(Error::InvalidArgument(format!(
            "BFS source {source} >= num_nodes {n}"
        )));
    }
    let allowed = decode_roaring_bitmap(mask)?;
    let mut distance = ws.alloc_filled(n, UNREACHABLE_HOP)?;
    if allowed.contains(source) {
        let mut queue = ws.deque(0)?;
        distance[source as usize] = 0;
        queue.push_back(source)?;
        while let Some(u) = queue.pop_front() {
            let next = distance[u as usize] + 1;
            let mut status = Ok(());
            rows.visit(u as usize, |v, _| {
                let i = v as usize;
                if i < n && distance[i] == UNREACHABLE_HOP && allowed.contains(v) && status.is_ok()
                {
                    status = queue.push_back(v);
                    distance[i] = next;
                }
            })?;
            status?;
        }
    }
    distance.into_result()
}

pub(super) fn rank_cpu_roaring(
    view: SubgraphView<'_>,
    seeds: &[u32],
    params: PageRankParams,
    mask: &[u8],
) -> Result<PageRankResult> {
    match view {
        SubgraphView::Csr(g) => rank(g, g.num_nodes, &g.workspace(), seeds, params, mask),
        SubgraphView::Delta(g, d) => rank(
            Overlay(g, d),
            d.effective_num_nodes(g),
            &g.workspace(),
            seeds,
            params,
            mask,
        ),
        SubgraphView::Chunks(c) => c.with_adaptive_rows(|rows| {
            rank(rows, c.num_nodes, &c.workspace(), seeds, params, mask)
        }),
    }
}
fn rank(
    mut rows: impl Neighbors,
    n: usize,
    ws: &Workspace,
    seeds: &[u32],
    params: PageRankParams,
    mask: &[u8],
) -> Result<PageRankResult> {
    let allowed = decode_roaring_bitmap(mask)?;
    let nodes = ws.collect(allowed.iter().map(|u| u as usize).take_while(|&u| u < n))?;
    if seeds.iter().any(|&s| s as usize >= n) {
        return Err(Error::InvalidArgument("PPR seed out of bounds".into()));
    }
    let mut starts = ws.collect(
        seeds
            .iter()
            .copied()
            .filter(|&s| allowed.contains(s))
            .map(|s| s as usize),
    )?;
    // Seed multiplicity is the teleport weight.
    let starts = if seeds.is_empty() {
        nodes.as_slice()
    } else {
        starts.sort_unstable();
        starts.as_slice()
    };
    let mut output = ws.alloc_filled(n, 0.0_f32)?;
    let mut iterations = 0;
    let mut residual_l1 = 0.;
    if !starts.is_empty() {
        let mut sums = ws.alloc_filled(n, 0.0_f64)?;
        let mut rank = ws.alloc_filled(n, 0.0_f64)?;
        let mut next = ws.alloc_filled(n, 0.0_f64)?;
        let mut bits = ws.alloc_filled(n.div_ceil(64), 0u64)?;
        for &u in &nodes {
            bits[u / 64] |= 1 << (u % 64);
        }
        let keep = |v: usize| v < n && bits[v / 64] & (1 << (v % 64)) != 0;
        for &u in &nodes {
            rows.visit(u, |v, w| {
                if keep(v as usize) {
                    sums[u] += f64::from(w);
                }
            })?;
        }
        let inv = 1. / starts.len() as f64;
        for &u in starts {
            rank[u] += inv;
        }
        let alpha = f64::from(params.alpha);
        for iter in 1..=params.max_iters {
            let mut dangling = 0.;
            for &u in &nodes {
                if sums[u] <= 0. {
                    dangling += rank[u];
                } else if rank[u] != 0. {
                    let scale = alpha * rank[u] / sums[u];
                    rows.visit(u, |v, w| {
                        if keep(v as usize) {
                            next[v as usize] += scale * f64::from(w);
                        }
                    })?;
                }
            }
            let restart = ((1. - alpha) + alpha * dangling) * inv;
            for &u in starts {
                next[u] += restart;
            }
            let mut diff = 0.;
            for &u in &nodes {
                diff += (next[u] - rank[u]).abs();
                rank[u] = next[u];
                next[u] = 0.;
            }
            iterations = iter;
            residual_l1 = diff as f32;
            if residual_l1 <= params.tol_l1 {
                break;
            }
        }
        for &u in &nodes {
            output[u] = rank[u] as f32;
        }
    }
    Ok(PageRankResult {
        scores: output.into_result()?,
        iterations,
        residual_l1,
    })
}
