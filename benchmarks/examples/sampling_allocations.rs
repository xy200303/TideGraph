//! Count successful Rust heap calls independently of the timing measurements.
//! Run as a standalone executable, with no other workload in the process.
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tidegraph::{CsrGraph, Graph, Result, SampleOptions};

#[macro_use]
mod support;
install_global_allocator!(super::track, super::untrack);

static CALLS: AtomicUsize = AtomicUsize::new(0);

fn track(_: usize) {
    CALLS.fetch_add(1, Relaxed);
}

fn untrack(_: usize) {}

const NODES: usize = 65537;
const DEGREES: [usize; 5] = [64, 1024, 4095, 16384, 65536];
const REPEATS: usize = 10;

fn main() -> Result<()> {
    let mut runs = Vec::with_capacity(DEGREES.len());
    let mut least = usize::MAX;
    let mut most = 0;
    for degree in DEGREES {
        let edges: Vec<_> = (1..=degree as u32).map(|u| (u, 0, 1.0)).collect();
        let graph = Graph::from_csr(CsrGraph::from_edges(Some(NODES), &edges, true)?);
        let options = SampleOptions {
            random_seed: 31,
            ..Default::default()
        };
        let before = CALLS.load(Relaxed);
        let sampler = graph.neighbor_sampler(options)?;
        let binding = CALLS.load(Relaxed) - before;
        let mut calls = [0; REPEATS + 1];
        for count in &mut calls {
            let before = CALLS.load(Relaxed);
            let batch = sampler.sample(&[0])?;
            *count = CALLS.load(Relaxed) - before;
            assert_eq!(batch.node_ids.len(), degree + 1);
            assert!(batch.node_ids.iter().copied().eq(0..=degree as i64));
            assert_eq!(batch.seed_positions, [0]);
            assert_eq!(batch.hop_indptr, [0, degree as i64]);
            assert_eq!(batch.weights.len(), degree);
            assert!(batch.weights.iter().all(|&w| w == 1.0));
            assert_eq!(batch.edge_index.len(), degree * 2);
            assert!(
                batch.edge_index[..degree]
                    .iter()
                    .copied()
                    .eq(1..=degree as i64)
            );
            assert!(batch.edge_index[degree..].iter().all(|&v| v == 0));
            assert_eq!(batch.payload_bytes(), 32 + 28 * degree);
        }
        for &count in &calls[1..] {
            least = least.min(count);
            most = most.max(count);
        }
        runs.push(json!({
            "incoming_edges": degree,
            "bind_calls": binding,
            "first_sample_calls": calls[0],
            "warm_sample_calls": calls[1..],
            "payload_bytes": 32 + 28 * degree,
        }));
    }
    println!(
        "{}",
        json!({
            "scope": "Rust global allocator, alloc + alloc_zeroed + realloc, single-process incoming star",
            "nodes": NODES,
            "runs": runs,
        })
    );
    // A new heap operation for each edge would add 65,472 calls.
    assert!(
        least > 0 && most - least < DEGREES[0],
        "check allocation growth"
    );
    Ok(())
}
