//! Power iterations over a shared incoming index or an ordered edge stream.
//! One temporary column suffices for both half-steps of HITS.
use tg_core::{CsrGraph, IncomingCscIndex, Result, catalog::EdgeSweep};
use tg_model::BackingKind;

pub const CONTRACT_VERSION: u16 = 1;

#[derive(Clone, Copy)]
pub struct Iteration {
    pub max_iters: u32,
    pub tol: f32,
}

#[derive(Clone, Copy)]
pub struct Katz {
    pub iteration: Iteration,
    pub alpha: f32,
    pub beta: f32,
}

#[derive(Default)]
pub struct Work {
    pub iterations: u32,
    pub residual_l1: f32,
}

pub type PullRun<P, const N: usize> =
    fn(&CsrGraph, &IncomingCscIndex, P, &mut [Vec<f32>; N]) -> Result<Work>;
pub type StreamRun<P, const N: usize> = fn(EdgeSweep<'_>, P, &mut [Vec<f32>; N]) -> Result<Work>;

/// Zeroed equal-length columns. Swap whole columns without resizing.
/// The last slot is scratch. Results are `[scores]` or `[hubs, authorities]`.
#[derive(Clone, Copy)]
pub enum Entry<P, const N: usize> {
    Pull(PullRun<P, N>),
    Stream(StreamRun<P, N>),
}

#[derive(Clone, Copy)]
pub struct Kernel<P, const N: usize> {
    pub contract_version: u16,
    pub name: &'static str,
    pub entry: Entry<P, N>,
}

impl<P, const N: usize> Kernel<P, N> {
    pub fn backing(&self) -> BackingKind {
        match self.entry {
            Entry::Pull(_) => BackingKind::InMemory,
            Entry::Stream(_) => BackingKind::DiskScanned,
        }
    }
}
