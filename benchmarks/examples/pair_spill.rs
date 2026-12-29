//! One process per skewed Top-K run. The readback is outside the measured interval.
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
use tidegraph::{
    BuildOpts, CancellationToken, Engine, Error, ExecutionPlanner, NeighborPolicy,
    Resource::{Host, Scratch},
    ResourceBudget, Result, ScoredRows, TopKSource,
};

#[macro_use]
mod support;
use support::rss;
install_global_allocator!(super::track, super::untrack);

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static LARGEST: AtomicUsize = AtomicUsize::new(0);
fn track(bytes: usize) {
    PEAK.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
    LARGEST.fetch_max(bytes, Relaxed);
}
fn untrack(bytes: usize) {
    LIVE.fetch_sub(bytes, Relaxed);
}

struct Owned(PathBuf);
impl Drop for Owned {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
const K: usize = 9;
const TILE: usize = 1024;
const CAP: usize = 20 << 20;
fn select(rows: &mut ScoredRows<'_>) -> Result<()> {
    for u in rows.source_range() {
        for v in 0..K + usize::from(u < K) {
            if u != v {
                rows.offer(u, v, if u < v { 0.75 } else { 0.5 })?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    let policy = match mode.as_str() {
        "union" => NeighborPolicy::Union,
        "mutual" => NeighborPolicy::Mutual,
        _ => return Err(Error::InvalidArgument("expected union or mutual".into())),
    };
    let nodes = args
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| matches!(n, 32_801 | 131_101))
        .ok_or_else(|| Error::InvalidArgument("expected 32801 or 131101 nodes".into()))?;
    let dir = std::env::temp_dir().join(format!("tg-pair-bench-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let owned = Owned(dir);
    let dest = owned.0.join("graph");
    let opts = BuildOpts::new(K, 0.)
        .with_tile_nodes(TILE)
        .with_neighbors(policy)
        .with_out_dir(&dest)
        .with_disk_scanned_output(true);
    let budget = ResourceBudget::new("pair-spill", [(Host, CAP), (Scratch(0), 256 << 20)]);
    let planner = ExecutionPlanner::new(budget.clone());
    let src = TopKSource::Scores {
        num_nodes: nodes,
        read: &select,
    };
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    LARGEST.store(0, Relaxed);
    let start = Instant::now();
    let result =
        planner.build_top_k_stream(src, &opts, Some(Engine::Cpu), &CancellationToken::default())?;
    let elapsed = start.elapsed();
    let heap = PEAK.load(Relaxed);
    let largest = LARGEST.load(Relaxed);
    let rss = rss::peak_working_set_bytes();
    let host = budget.usage(Host)?;
    let scratch = budget.usage(Scratch(0))?;
    assert_eq!(scratch.reserved_bytes, 0);
    assert_eq!(scratch.peak_bytes, result.plan.scratch_bytes()?);
    assert_eq!(host.peak_bytes, result.plan.peak_host_bytes);
    assert!(host.peak_bytes <= host.usable_bytes(CAP));
    assert!(heap <= host.usable_bytes(CAP));
    assert!(largest < nodes * K * 12);
    assert_eq!(result.plan.pair_sort_bytes, nodes * K * 12 + 4096);
    assert_eq!(result.pair_bucket_peak_entries, (nodes + TILE) * K);
    assert!(!dest.join("pairs").exists());

    // The first K+1 vertices form a clique. Other vertices connect only
    // to the K hubs in union mode and remain isolated in mutual mode.
    let union = policy == NeighborPolicy::Union;
    let catalog = result
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("missing disk catalog".into()))?;
    let mut seen = 0;
    for index in 0..catalog.num_chunks {
        let tile = catalog.read_chunk(index)?;
        assert_eq!(tile.start_node, seen);
        for u in tile.start_node..tile.start_node + tile.num_nodes {
            let (ids, weights) = tile.neighbors_of_global(u);
            let degree = match (union, u) {
                (true, u) if u < K => nodes - 1,
                (true, _) => K,
                (false, u) if u <= K => K,
                _ => 0,
            };
            assert_eq!((ids.len(), weights.len()), (degree, degree));
            for (i, (&v, &weight)) in ids.iter().zip(weights).enumerate() {
                assert_eq!(v as usize, i + usize::from(i >= u));
                assert_eq!(weight, if (v as usize).max(u) <= K { 0.75 } else { 0.5 });
            }
            seen += 1;
        }
    }
    assert_eq!(seen, nodes);
    let entries = if union {
        K * (2 * nodes - K - 1)
    } else {
        K * (K + 1)
    };
    assert_eq!(result.graph.num_edges(), entries);
    assert_eq!(result.graph.logical_num_edges(), entries / 2);
    println!(
        "{}",
        json!({
           "policy":mode,"nodes":nodes,"top_k":K,"tile_nodes":TILE,"entries":entries,
           "pair_bucket_peak_entries":result.pair_bucket_peak_entries,
           "host_limit_bytes":CAP,"usable_bytes":host.usable_bytes(CAP),
           "reserved_peak_bytes":host.peak_bytes,"pair_sort_bytes":result.plan.pair_sort_bytes,
           "peak_heap_bytes":heap,"largest_allocation_bytes":largest,"peak_rss_bytes":rss,
           "build_us":elapsed.as_micros(),"verified_rows":seen
        })
    );
    Ok(())
}
