//! CPU-only sparse-layout experiments. No production dependencies.
//! Each sample includes a full deterministic lookup or scan. Construction
//! and repeat scans are separate so the conversion cost stays visible.
use std::{hint::black_box, time::Instant};

fn measure<T>(mut run: impl FnMut() -> T) -> (u128, u128) {
    for _ in 0..3 {
        black_box(run());
    }
    let mut ns = [0; 31];
    for t in &mut ns {
        let start = Instant::now();
        black_box(run());
        *t = start.elapsed().as_nanos();
    }
    ns.sort_unstable();
    (ns[15], ns[29])
}

struct SparseIndex {
    domain: usize,
    ids: Vec<u32>,
    indptr: Vec<usize>,
}

impl SparseIndex {
    fn new(ptr: &[usize]) -> Self {
        let mut ids = Vec::new();
        let mut indptr = vec![0];
        for (i, row) in ptr.windows(2).enumerate() {
            if row[0] < row[1] {
                ids.push(i as u32);
                indptr.push(row[1]);
            }
        }
        Self {
            domain: ptr.len() - 1,
            ids,
            indptr,
        }
    }
    fn range(&self, id: usize) -> std::ops::Range<usize> {
        assert!(id < self.domain);
        match self.ids.binary_search(&(id as u32)) {
            Ok(i) => self.indptr[i]..self.indptr[i + 1],
            Err(i) => self.indptr[i]..self.indptr[i],
        }
    }
}

fn sparse(name: &str, n: usize, stride: usize) {
    let mut rows = vec![0usize; n + 1];
    let mut cols = vec![0usize; n + 1];
    if stride != 0 {
        for i in (0..n).step_by(stride) {
            rows[i + 1] += 2;
            cols[(n - 1 - i) + 1] += 2;
        }
    }
    for (layout, mut ptr) in [("DCSR", rows), ("DCSC", cols)] {
        for i in 0..n {
            ptr[i + 1] += ptr[i];
        }
        let compact = SparseIndex::new(&ptr);
        for i in 0..n {
            assert_eq!(compact.range(i), ptr[i]..ptr[i + 1]);
        }
        let build = measure(|| SparseIndex::new(black_box(&ptr)));
        let dense = measure(|| {
            (0..n)
                .map(|i| {
                    let p = black_box(&ptr);
                    p[i + 1] - p[i]
                })
                .sum::<usize>()
        });
        let lookup = measure(|| {
            (0..n)
                .map(|i| black_box(&compact).range(i).len())
                .sum::<usize>()
        });
        let bytes = compact.ids.capacity() * 4 + compact.indptr.capacity() * size_of::<usize>();
        println!(
            "{layout} {name} index_bytes={}/{} build_ns={build:?} base_ns={dense:?} lookup_ns={lookup:?}",
            bytes,
            ptr.len() * size_of::<usize>()
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    dst: u32,
    weight: u32,
}

struct Sell {
    permutation: Vec<usize>,
    starts: Vec<usize>,
    lengths: Vec<usize>,
    slots: Vec<Slot>,
    lanes: usize,
}
impl Sell {
    fn new(rows: &[Vec<Slot>], lanes: usize, window: usize) -> Self {
        let mut permutation: Vec<_> = (0..rows.len()).collect();
        for chunk in permutation.chunks_mut(window) {
            chunk.sort_by_key(|&i| std::cmp::Reverse(rows[i].len()));
        }
        let mut slots = Vec::new();
        let mut starts = vec![0];
        for slice in permutation.chunks(lanes) {
            let width = slice
                .iter()
                .map(|&i| rows[i].len())
                .max()
                .unwrap_or_default();
            for col in 0..width {
                for lane in 0..lanes {
                    slots.push(
                        slice
                            .get(lane)
                            .and_then(|&i| rows[i].get(col))
                            .copied()
                            .unwrap_or(Slot {
                                dst: u32::MAX,
                                weight: 0,
                            }),
                    );
                }
            }
            starts.push(slots.len());
        }
        Self {
            permutation,
            starts,
            slots,
            lanes,
            lengths: rows.iter().map(Vec::len).collect(),
        }
    }
    fn visit(&self, mut emit: impl FnMut(usize, Slot)) {
        for (pos, &row) in self.permutation.iter().enumerate() {
            let begin = self.starts[pos / self.lanes] + pos % self.lanes;
            for col in 0..self.lengths[row] {
                emit(row, self.slots[begin + col * self.lanes]);
            }
        }
    }
}
fn sell(name: &str, lengths: &[usize]) {
    let rows: Vec<Vec<_>> = lengths
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            (0..n)
                .map(|j| Slot {
                    dst: (j / 2) as u32,
                    weight: (i + j + 1) as u32,
                })
                .collect()
        })
        .collect();
    let base = Sell::new(&rows, 2, 1);
    let sorted = Sell::new(&rows, 2, 4);
    if name == "fixture" {
        assert_eq!((base.slots.len(), sorted.slots.len()), (16, 10));
    }
    for layout in [&base, &sorted] {
        let mut restored = vec![Vec::new(); rows.len()];
        layout.visit(|id, slot| restored[id].push(slot));
        assert_eq!(rows, restored);
    }
    let scan = |layout: &Sell, passes: usize| {
        let mut totals = vec![0u64; rows.len()];
        for _ in 0..passes {
            layout.visit(|id, slot| totals[id] += u64::from(slot.weight));
        }
        totals
    };
    let convert = measure(|| Sell::new(black_box(&rows), 2, 4));
    let memory = (sorted.permutation.len() + sorted.starts.len() + sorted.lengths.len())
        * size_of::<usize>()
        + sorted.slots.len() * size_of::<Slot>();
    println!(
        "SELL {name} slots={}/{} payload_bytes={memory} permutation_bytes={} build_ns={convert:?}",
        sorted.slots.len(),
        base.slots.len(),
        sorted.permutation.len() * size_of::<usize>()
    );
    for count in [1, 16] {
        let plain = measure(|| scan(&base, count));
        let run = measure(|| scan(&sorted, count));
        let total = measure(|| scan(&Sell::new(&rows, 2, 4), count));
        println!(
            "SELL {name} iterations={count} unsorted_ns={plain:?} sorted_ns={run:?} with_conversion_ns={total:?}"
        );
    }
}
fn main() {
    println!("CPU, 3 warmups, 31 samples, (p50,p95)");
    for (name, stride) in [("empty", 0), ("hypersparse", 1024), ("full", 1)] {
        sparse(name, 65536, stride);
    }
    sell("fixture", &[1, 4, 1, 4]);
    sell("tail", &[0, 2, 3, 0, 5]);
    sell("skew", &[1, 32, 1, 32].repeat(2048));
}
