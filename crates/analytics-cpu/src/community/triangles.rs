//! Both CPU paths use the same sorted forward-row intersection.
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use tg_backend::{
    TriangleResult,
    triangles::{Dag, Intersection, stream, summary},
};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

fn intersect(a: &[u32], b: &[u32], mut hit: impl FnMut(u32)) -> u64 {
    let (mut i, mut j, mut shared) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                hit(a[i]);
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    shared
}

pub fn compute_triangles_cpu_rayon(graph: &CsrGraph) -> Result<TriangleResult> {
    let n = graph.num_nodes;
    let dag = Dag::new(graph)?;
    let budget = graph.resource_budget();
    let output = budget.reserve_output::<[u32; 3]>(n)?;
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(n)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    counts.resize_with(n, || AtomicU64::new(0));
    (0..n).into_par_iter().for_each(|u| {
        let a = dag.row(u);
        if a.len() < 2 {
            return;
        }
        let mut local = 0;
        for &v in a {
            let shared = intersect(a, dag.row(v as usize), |w| {
                counts[w as usize].fetch_add(1, Relaxed);
            });
            if shared > 0 {
                counts[v as usize].fetch_add(shared, Relaxed);
                local += shared;
            }
        }
        if local > 0 {
            counts[u].fetch_add(local, Relaxed);
        }
    });
    summary(
        counts.into_iter().map(AtomicU64::into_inner).collect(),
        &dag.degrees,
        output,
    )
}

/// Immediate sorted-row intersection for both paged and partitioned inputs.
pub struct CpuIntersection;
impl Intersection for CpuIntersection {
    fn push(&mut self, (u, v): (u32, u32), a: &[u32], b: &[u32], counts: &mut [u64]) -> Result<()> {
        let shared = intersect(a, b, |w| counts[w as usize] += 1);
        counts[u as usize] += shared;
        counts[v as usize] += shared;
        Ok(())
    }
    fn finish(&mut self, _: &mut [u64]) -> Result<()> {
        Ok(())
    }
}

pub(crate) fn compute_triangles_ooc_stream(catalog: &DiskGraphCatalog) -> Result<TriangleResult> {
    stream(catalog, |_, _| Ok(CpuIntersection))
}
