//! Sorted forward-row wedge intersection for resident DAG and out-of-core streaming triangles.
//! All memory admission, DAG projection, and result reservations live in `tg-runtime` / `tg-backend`.

use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use tg_backend::{
    Implementation,
    community::{CONTRACT_VERSION, Entry, Kernel},
    triangles::{Dag, Intersection},
};
use tg_core::Result;

pub(crate) const TRIANGLES_CSR: Implementation = Implementation::Community(Kernel {
    name: "triangles_cpu_rayon",
    contract_version: CONTRACT_VERSION,
    entry: Entry::TrianglesCsr(triangles_cpu_rayon),
});

pub(crate) const TRIANGLES_STREAM: Implementation = Implementation::Community(Kernel {
    name: "triangles_ooc_stream",
    contract_version: CONTRACT_VERSION,
    entry: Entry::TrianglesStream(make_cpu_intersection),
});

fn make_cpu_intersection() -> Box<dyn Intersection> {
    Box::new(CpuIntersection)
}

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

/// Pure parallel wedge-intersection kernel over a degree-ordered forward `Dag` and pre-zeroed `counts`.
pub fn triangles_cpu_rayon(dag: &Dag, counts: &[AtomicU64]) {
    (0..counts.len()).into_par_iter().for_each(|u| {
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
