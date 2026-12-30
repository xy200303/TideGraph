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

// A segment owns neighbor updates. Only the caller commits the sum to u.
// Preserve the cheap sequential path for short rows.
const SEGMENT: usize = 4096;
fn reduce_row(row: &[u32], visit: impl Fn(&[u32]) -> u64 + Sync + Send) -> u64 {
    if row.len() <= SEGMENT {
        visit(row)
    } else {
        row.par_chunks(SEGMENT).map(visit).sum()
    }
}

fn source(dag: &Dag, counts: &[AtomicU64], u: usize, mask: Option<&mut [u64; 64]>) {
    let a = dag.row(u);
    if a.len() < 2 {
        return;
    }
    let lo = a[0];
    let hi = a[a.len() - 1];
    let bits = mask
        .filter(|_| a.len() >= 128 && hi - lo < 4096)
        .map(|words| {
            words.fill(0);
            for &v in a {
                let id = (v - lo) as usize;
                words[id / 64] |= 1u64 << (id % 64);
            }
            &*words
        });
    let local = reduce_row(a, |segment| {
        let mut sum = 0;
        for &v in segment {
            let row = dag.row(v as usize);
            let hit = |w: u32| {
                counts[w as usize].fetch_add(1, Relaxed);
            };
            let shared = if let Some(words) = bits {
                let mut matches = 0;
                let start = row.partition_point(|&w| w < lo);
                for &w in &row[start..] {
                    if w > hi {
                        break;
                    }
                    let id = (w - lo) as usize;
                    if words[id / 64] & (1u64 << (id % 64)) != 0 {
                        hit(w);
                        matches += 1;
                    }
                }
                matches
            } else {
                intersect(a, row, hit)
            };
            if shared != 0 {
                counts[v as usize].fetch_add(shared, Relaxed);
                sum += shared;
            }
        }
        sum
    });
    if local > 0 {
        counts[u].fetch_add(local, Relaxed);
    }
}

/// Group adjacent CSR rows by edge count. A boundary inside a row is
/// rounded up to its end; a long source can still split its inner work.
pub fn triangles_cpu_rayon(dag: &Dag, counts: &[AtomicU64], masks: &mut [[u64; 64]]) {
    if masks.is_empty() {
        (0..counts.len())
            .into_par_iter()
            .for_each(|u| source(dag, counts, u, None));
        return;
    }
    let stride = dag.indices.len().div_ceil(masks.len());
    let boundary =
        |i: usize| dag.indptr[..counts.len()].partition_point(|&p| p < i.saturating_mul(stride));
    masks.par_iter_mut().enumerate().for_each(|(i, mask)| {
        for u in boundary(i)..boundary(i + 1) {
            source(dag, counts, u, Some(mask));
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_row_has_three_segments_and_one_reduction() {
        let data: Vec<u32> = (0..(2 * SEGMENT + 1) as u32).collect();
        let segments = AtomicU64::new(0);
        let sum = reduce_row(&data, |chunk| {
            segments.fetch_add(1, Relaxed);
            chunk.iter().copied().map(u64::from).sum()
        });
        assert_eq!(segments.load(Relaxed), 3);
        assert_eq!(sum, (data.len() * (data.len() - 1) / 2) as u64);
        assert_eq!(reduce_row(&[], |part| part.len() as u64), 0);
    }

    #[test]
    fn bitmap_and_ordered_intersection_agree_across_empty_rows() -> Result<()> {
        let edges: Vec<_> = (0..160u32)
            .flat_map(|u| (u + 1..160).map(move |v| (u, v, 1.)))
            .collect();
        let graph = tg_core::CsrGraph::from_edges(Some(164), &edges, false)?;
        let dag = Dag::new(&graph)?;
        let counts = |scratch: &mut [[u64; 64]]| {
            let out: Vec<_> = (0..164).map(|_| AtomicU64::new(0)).collect();
            triangles_cpu_rayon(&dag, &out, scratch);
            out.into_iter()
                .map(AtomicU64::into_inner)
                .collect::<Vec<_>>()
        };
        let reference = counts(&mut []);
        assert!(reference[..160].iter().all(|&v| v == 159 * 158 / 2));
        assert_eq!(reference, counts(&mut [[u64::MAX; 64]; 7]));
        Ok(())
    }
}
