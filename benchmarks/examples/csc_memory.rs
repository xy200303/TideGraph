//! Build, pin and reclaim one derived incoming index under a fixed worker quota.
//! Run outside the production workspace. Checks and evictions are untimed.
use serde_json::json;
use std::{hint::black_box, sync::Arc, time::Instant};
use tidegraph::{CsrGraph, IncomingCscIndex, Resource::Host, ResourceBudget, Result};

const N: usize = 65_537;
const REPEATS: usize = 31;
const WARM_READS: usize = 1_000;

fn check(csr: &CsrGraph, index: &IncomingCscIndex) {
    assert_eq!(index.indptr.len(), N + 1);
    assert_eq!(index.indptr[0], 0);
    assert_eq!(index.indptr[N], csr.indices.len());
    assert_eq!(index.srcs.len(), csr.indices.len());
    assert_eq!(index.edge_ids.len(), csr.indices.len());
    let mut seen = vec![false; csr.indices.len()];
    for v in 0..N {
        let column = index.indptr[v]..index.indptr[v + 1];
        assert_eq!(column.len(), index.in_degrees[v] as usize);
        for k in column {
            let u = index.srcs[k] as usize;
            let pos = index.edge_ids[k];
            assert!(!std::mem::replace(&mut seen[pos], true));
            assert!((csr.indptr[u]..csr.indptr[u + 1]).contains(&(pos as i64)));
            assert_eq!(csr.indices[pos] as usize, v);
        }
    }
    assert!(seen.into_iter().all(|v| v));
}

fn main() -> Result<()> {
    let edges: Vec<_> = (1..N as u32)
        .map(|u| (u, u & (u - 1), 1.0))
        .chain((1..=N as u32 / 2).map(|v| (0, v, 1.0)))
        .collect();
    let csr = CsrGraph::from_edges(Some(N), &edges, true)?;
    drop(edges);
    let entries = csr.indices.len();
    let base = csr.estimated_heap_bytes();
    let bytes = csr.incoming_csc_bytes()?;
    assert_eq!(
        bytes,
        (N + entries) * (4 + size_of::<usize>()) + size_of::<usize>()
    );
    let cap = ((base + bytes) * 5).div_ceil(4);
    let budget = ResourceBudget::new("csc", [(Host, cap)]);
    let csr = csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?;
    let mut cold_ns = Vec::with_capacity(REPEATS);
    let mut warm_total_ns = Vec::with_capacity(REPEATS);
    for run in 0..=REPEATS {
        assert!(csr.cached_incoming_csc().is_none());
        let start = Instant::now();
        let pinned = csr.incoming_csc()?;
        let build_ns = start.elapsed().as_nanos() as u64;
        check(&csr, &pinned);
        assert_eq!(pinned.storage_bytes(), bytes);
        assert_eq!(budget.release_idle_csc(bytes)?, 0);
        let start = Instant::now();
        for _ in 0..WARM_READS {
            let current = black_box(&csr).incoming_csc()?;
            assert!(Arc::ptr_eq(&current, &pinned));
        }
        let reuse_ns = start.elapsed().as_nanos() as u64;
        if run > 0 {
            cold_ns.push(build_ns);
            warm_total_ns.push(reuse_ns);
        }
        let old = Arc::downgrade(&pinned);
        drop(pinned);
        // A required allocation competes for the same RAM as the idle layout.
        let claim = budget.reserve(&[(Host, bytes)])?;
        assert!(old.upgrade().is_none());
        assert!(csr.cached_incoming_csc().is_none());
        drop(claim);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    }
    drop(csr);
    let usage = budget.usage(Host)?;
    assert_eq!(usage.reserved_bytes, 0);
    assert_eq!(usage.peak_bytes, base + bytes);
    let report = json!({
        "os":std::env::consts::OS, "arch":std::env::consts::ARCH,
        "debug_assertions":cfg!(debug_assertions),
        "nodes":N, "stored_entries":entries, "repeats":REPEATS,
        "warm_reads_per_sample":WARM_READS, "watermark_pct":usage.watermark_pct,
        "csr_bytes":base, "csc_bytes":bytes, "quota_bytes":cap,
        "peak_reserved_bytes":usage.peak_bytes,"final_reserved_bytes":usage.reserved_bytes,
        "cold_build_ns":cold_ns, "warm_total_ns":warm_total_ns
    });
    println!("{report}");
    Ok(())
}
