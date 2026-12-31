//! Weighted power iterations. The input and all score columns are bound before entry.
mod products;
use products::{Products, Pull, Stream};
use rayon::prelude::*;
use tg_backend::{
    Implementation,
    spectral::{Entry, Iteration, Katz, Kernel, Work},
};
use tg_core::{CsrGraph, IncomingCscIndex, Result, ResultBuffer, catalog::EdgeSweep};

const fn kernel<P, const N: usize>(name: &'static str, entry: Entry<P, N>) -> Kernel<P, N> {
    Kernel { name, entry }
}

pub(super) const EIGENVECTOR_PULL: Implementation = Implementation::Eigenvector(kernel(
    "eigenvector_cpu_rayon",
    Entry::Pull(eigenvector_cpu_rayon),
));
pub(super) const EIGENVECTOR_STREAM: Implementation = Implementation::Eigenvector(kernel(
    "eigenvector_ooc_stream",
    Entry::Stream(eigenvector_ooc_stream),
));
pub(super) const KATZ_PULL: Implementation =
    Implementation::Katz(kernel("katz_cpu_rayon", Entry::Pull(katz_cpu_rayon)));
pub(super) const KATZ_STREAM: Implementation =
    Implementation::Katz(kernel("katz_ooc_stream", Entry::Stream(katz_ooc_stream)));
pub(super) const HITS_PULL: Implementation =
    Implementation::Hits(kernel("hits_cpu_rayon", Entry::Pull(hits_cpu_rayon)));
pub(super) const HITS_STREAM: Implementation =
    Implementation::Hits(kernel("hits_ooc_stream", Entry::Stream(hits_ooc_stream)));

fn eigenvector_cpu_rayon(
    graph: &CsrGraph,
    csc: &IncomingCscIndex,
    params: Iteration,
    columns: &mut [ResultBuffer<f32>; 2],
) -> Result<Work> {
    eigenvector(Pull(graph, csc), params, columns)
}

fn eigenvector_ooc_stream(
    input: EdgeSweep<'_>,
    params: Iteration,
    columns: &mut [ResultBuffer<f32>; 2],
) -> Result<Work> {
    eigenvector(Stream::new(input), params, columns)
}

fn katz_cpu_rayon(
    graph: &CsrGraph,
    csc: &IncomingCscIndex,
    params: Katz,
    columns: &mut [ResultBuffer<f32>; 2],
) -> Result<Work> {
    katz(Pull(graph, csc), params, columns)
}

fn katz_ooc_stream(
    input: EdgeSweep<'_>,
    params: Katz,
    columns: &mut [ResultBuffer<f32>; 2],
) -> Result<Work> {
    katz(Stream::new(input), params, columns)
}

fn hits_cpu_rayon(
    graph: &CsrGraph,
    csc: &IncomingCscIndex,
    params: Iteration,
    columns: &mut [ResultBuffer<f32>; 3],
) -> Result<Work> {
    hits(Pull(graph, csc), params, columns)
}

fn hits_ooc_stream(
    input: EdgeSweep<'_>,
    params: Iteration,
    columns: &mut [ResultBuffer<f32>; 3],
) -> Result<Work> {
    hits(Stream::new(input), params, columns)
}

fn norm_squared(values: &[f32]) -> f64 {
    values
        .par_iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum()
}

fn update(
    current: &mut ResultBuffer<f32>,
    next: &mut ResultBuffer<f32>,
    scale: f32,
    shift: f32,
) -> f32 {
    let diff = next
        .par_iter_mut()
        .zip(current.par_iter())
        .map(|(x, &prev)| {
            *x = scale * *x + shift;
            (*x - prev).abs()
        })
        .sum();
    std::mem::swap(current, next);
    diff
}

fn iterate(params: Iteration, mut step: impl FnMut() -> Result<f32>) -> Result<Work> {
    let mut work = Work::default();
    for _ in 0..params.max_iters.max(1) {
        work.residual_l1 = step()?;
        work.iterations += 1;
        if work.residual_l1 <= params.tol {
            break;
        }
    }
    Ok(work)
}

fn eigenvector(
    input: impl Products,
    params: Iteration,
    [current, next]: &mut [ResultBuffer<f32>; 2],
) -> Result<Work> {
    let init = 1. / (current.len() as f32).sqrt();
    current.fill(init);
    iterate(params, || {
        input.incoming(current, next)?;
        let norm = norm_squared(next);
        if norm <= 1e-24 {
            current.fill(0.);
            return Ok(0.);
        }
        Ok(update(current, next, norm.sqrt().recip() as f32, 0.))
    })
}

fn katz(
    input: impl Products,
    params: Katz,
    [current, next]: &mut [ResultBuffer<f32>; 2],
) -> Result<Work> {
    let work = iterate(params.iteration, || {
        input.incoming(current, next)?;
        // Apply the affine transform once per destination, after the last page.
        Ok(update(current, next, params.alpha, params.beta))
    })?;
    let norm = norm_squared(current);
    if norm > 1e-24 && norm.is_finite() {
        let scale = norm.sqrt().recip() as f32;
        current.par_iter_mut().for_each(|x| *x *= scale);
    }
    Ok(work)
}

fn normalized_update(current: &mut ResultBuffer<f32>, next: &mut ResultBuffer<f32>) -> f32 {
    let norm = norm_squared(next);
    if norm > 1e-24 && norm.is_finite() {
        update(current, next, norm.sqrt().recip() as f32, 0.)
    } else {
        next.fill(0.);
        update(current, next, 1., 0.)
    }
}

fn hits(
    input: impl Products,
    params: Iteration,
    [hubs, authorities, scratch]: &mut [ResultBuffer<f32>; 3],
) -> Result<Work> {
    let init = 1. / (hubs.len() as f32).sqrt();
    hubs.fill(init);
    authorities.fill(init);
    iterate(params, || {
        input.incoming(hubs, scratch)?;
        let diff_a = normalized_update(authorities, scratch);
        // The previous authorities are dead after the L1 reduction.
        input.outgoing(authorities, scratch)?;
        Ok(diff_a + normalized_update(hubs, scratch))
    })
}
