//! Release micro-benchmark measuring `implicit_ppr` dynamic workspace peak, output retention,
//! large-buffer allocation counts (`>= 4 KiB`), capacity growth probes, and median latency across:
//! 1. `N >> M` (`N = 65,536, M = 1,024`) — 1 round vs 25 rounds (reused `z_scaled` vs tight-budget fused, resident vs disk-sharded, plus `all_reduce_hook` overhead).
//! 2. `M >> N` (`N = 1,024, M = 131,072`) — 1 round vs 25 rounds (automatic fused gather eliminating `z_scaled`).

use std::{
    alloc::{GlobalAlloc, Layout, System},
    io::Write,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use tidegraph::{
    self as tg, BipartiteFeatureSet, CancellationToken, Engine, ExecutionPlanner, FeatureFormat,
    FeatureLoadOpts, FeatureSet, ImplicitPprResult, ImplicitPprStats, LoadMode, Resource,
    ResourceBudget, Result,
};

struct CountingAlloc;

static TOTAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static LARGE_ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        if layout.size() >= 4096 {
            LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        if new_size >= 4096 {
            LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn raw_limit_for_usable(usable_bytes: usize) -> usize {
    (usable_bytes * 5).div_ceil(4)
}

fn build_bipartite(
    num_nodes: usize,
    num_entities: usize,
    deg: usize,
) -> Result<BipartiteFeatureSet> {
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    let mut indices = Vec::with_capacity(num_nodes * deg);
    indptr.push(0);
    for u in 0..num_nodes {
        if u % 32 != 0 {
            let mut row = Vec::with_capacity(deg);
            for j in 0..deg {
                let eid = ((u * 2654435761 + j * 40503) % num_entities) as u32;
                row.push(eid);
            }
            row.sort_unstable();
            row.dedup();
            indices.extend_from_slice(&row);
        }
        indptr.push(indices.len() as i64);
    }
    let idf: Vec<f32> = (0..num_entities)
        .map(|e| 1.0 + ((e % 31) as f32) * 0.05)
        .collect();
    BipartiteFeatureSet::new(num_nodes, num_entities, indptr, indices, idf, None, None)
}

struct Sample {
    p50_us: u128,
    total_allocs: usize,
    large_allocs: usize,
    res: ImplicitPprResult,
    stats: ImplicitPprStats,
}

fn measure<F>(runs: usize, mut f: F) -> Result<Sample>
where
    F: FnMut() -> Result<(ImplicitPprResult, ImplicitPprStats)>,
{
    let mut times = Vec::with_capacity(runs);
    let mut last_total = 0usize;
    let mut last_large = 0usize;
    let mut last = None;
    for _ in 0..runs {
        drop(last.take());
        let t_before = TOTAL_ALLOCS.load(Ordering::Relaxed);
        let l_before = LARGE_ALLOCS.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let out = f()?;
        let elapsed = t0.elapsed().as_micros();
        let t_after = TOTAL_ALLOCS.load(Ordering::Relaxed);
        let l_after = LARGE_ALLOCS.load(Ordering::Relaxed);
        times.push(elapsed);
        last_total = t_after.saturating_sub(t_before);
        last_large = l_after.saturating_sub(l_before);
        last = Some(out);
    }
    times.sort_unstable();
    let (res, stats) =
        last.ok_or_else(|| tg::Error::InvalidArgument("runs must be >= 1".into()))?;
    Ok(Sample {
        p50_us: times[runs / 2],
        total_allocs: last_total,
        large_allocs: last_large,
        res,
        stats,
    })
}

fn run_case(
    label: &str,
    fs: &FeatureSet,
    budget: &ResourceBudget,
    base_bytes: usize,
    seeds: &[u32],
    iters: u32,
) -> Result<()> {
    let cancel = CancellationToken::default();
    let s = measure(7, || {
        fs.implicit_ppr_with_stats(seeds, 0.85, iters, 0.0, Engine::Cpu, &cancel)
    })?;
    let ws_peak = budget
        .usage(Resource::Host)?
        .peak_bytes
        .saturating_sub(base_bytes);
    let out_held = budget
        .usage(Resource::Host)?
        .reserved_bytes
        .saturating_sub(base_bytes);
    println!(
        "{label}(iters={}): p50_ms={:.3} ws_peak_B={ws_peak} out_held_B={out_held} large_allocs={} total_allocs={} growths={} steady_growths={} reused_z={} dbl_buf={}",
        s.res.iterations,
        s.p50_us as f64 / 1000.0,
        s.large_allocs,
        s.total_allocs,
        s.stats.capacity_growths,
        s.stats.steady_state_growths,
        s.stats.reused_z_scaled,
        s.stats.double_buffered_shards,
    );
    drop(s);
    Ok(())
}

fn main() -> Result<()> {
    let seeds = [0u32, 7, 42, 511];

    // 1. N >> M: N = 65,536, M = 1,024, deg = 8 (~507k incidences)
    let bi_tall = build_bipartite(65_536, 1_024, 8)?;
    let tall_nnz = bi_tall.indices.len();
    let tall_base = bi_tall.estimated_heap_bytes();
    let tall_budget = ResourceBudget::new("eval-tall", [(Resource::Host, 128 << 20)]);
    let fs_tall = FeatureSet::from_raw(
        bi_tall.retain_import_quota(tall_budget.reserve(&[(Resource::Host, tall_base)])?)?,
    );
    println!("=== Dataset A (N >> M): N=65536, M=1024, nnz={tall_nnz} ===");
    run_case(
        "tall_resident_reused",
        &fs_tall,
        &tall_budget,
        tall_base,
        &seeds,
        1,
    )?;
    run_case(
        "tall_resident_reused",
        &fs_tall,
        &tall_budget,
        tall_base,
        &seeds,
        25,
    )?;

    // Exact tight budget (`12*N + 8*M`) forces fused gather (`reused_z_scaled = false`)
    let tall_min_ws = (3 * 65_536 + 2 * 1_024) * size_of::<f32>();
    let bi_tall_tight = build_bipartite(65_536, 1_024, 8)?;
    let tight_budget = ResourceBudget::new(
        "eval-tall-tight",
        [(
            Resource::Host,
            raw_limit_for_usable(tall_base + tall_min_ws),
        )],
    );
    let fs_tall_tight = FeatureSet::from_raw(
        bi_tall_tight.retain_import_quota(tight_budget.reserve(&[(Resource::Host, tall_base)])?)?,
    );
    run_case(
        "tall_resident_fused_tight",
        &fs_tall_tight,
        &tight_budget,
        tall_base,
        &seeds,
        25,
    )?;

    // Measure `all_reduce_hook` single-column callback overhead over 25 rounds
    let hook_cancel = CancellationToken::default();
    let mut hook_calls = 0usize;
    let hook_sample = measure(7, || {
        let mut cb = |z: &mut [f32]| -> Result<()> {
            hook_calls += 1;
            let _ = z.first().copied().unwrap_or(0.0);
            Ok(())
        };
        fs_tall.implicit_ppr_with_hook(
            &seeds,
            0.85,
            25,
            0.0,
            Engine::Cpu,
            &hook_cancel,
            Some(&mut cb),
        )
    })?;
    println!(
        "tall_resident_with_hook(iters={}): p50_ms={:.3} large_allocs={} growths={} steady_growths={} hook_calls_total={hook_calls}",
        hook_sample.res.iterations,
        hook_sample.p50_us as f64 / 1000.0,
        hook_sample.large_allocs,
        hook_sample.stats.capacity_growths,
        hook_sample.stats.steady_state_growths,
    );
    drop(hook_sample);

    // 2. M >> N: N = 1,024, M = 131,072, deg = 16 (~16k incidences < M)
    let bi_wide = build_bipartite(1_024, 131_072, 16)?;
    let wide_nnz = bi_wide.indices.len();
    let wide_base = bi_wide.estimated_heap_bytes();
    let wide_budget = ResourceBudget::new("eval-wide", [(Resource::Host, 128 << 20)]);
    let fs_wide = FeatureSet::from_raw(
        bi_wide.retain_import_quota(wide_budget.reserve(&[(Resource::Host, wide_base)])?)?,
    );
    println!("=== Dataset B (M >> N): N=1024, M=131072, nnz={wide_nnz} ===");
    run_case(
        "wide_resident_fused",
        &fs_wide,
        &wide_budget,
        wide_base,
        &seeds,
        1,
    )?;
    run_case(
        "wide_resident_fused",
        &fs_wide,
        &wide_budget,
        wide_base,
        &seeds,
        25,
    )?;

    // 3. DiskSharded streaming (N = 16,384, M = 1,024, tile_nodes = 4,096 -> 4 shards)
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_root =
        std::env::temp_dir().join(format!("tg_ippr_eval_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&tmp_root)?;
    let csv_path = tmp_root.join("disk_eval.csv");
    let cache_dir = tmp_root.join("disk_cache");
    {
        let mut f = std::fs::File::create(&csv_path)?;
        writeln!(f, "node,features")?;
        for u in 0..16_384u32 {
            if u % 32 == 0 {
                writeln!(f, "n{u},")?;
            } else {
                writeln!(
                    f,
                    "n{u},f{}|f{}|f{}|f{}",
                    u % 256,
                    256 + (u * 7) % 256,
                    512 + (u * 13) % 256,
                    768 + (u * 29) % 256
                )?;
            }
        }
    }
    let disk_budget = ResourceBudget::new(
        "eval-disk",
        [
            (Resource::Host, 128 << 20),
            (Resource::Scratch(0), 128 << 20),
        ],
    );
    let planner = ExecutionPlanner::new(disk_budget.clone());
    let fs_disk = planner.load_features(
        &csv_path,
        FeatureFormat::Csv,
        &FeatureLoadOpts::new()
            .with_mode(LoadMode::Lazy)
            .with_tile_nodes(4_096)
            .with_cache_dir(&cache_dir),
    )?;
    let disk_base = disk_budget.usage(Resource::Host)?.reserved_bytes;
    println!(
        "=== Dataset C (DiskSharded): N={}, M={} (4 shards) ===",
        fs_disk.num_nodes(),
        fs_disk.num_features()
    );
    run_case(
        "disk_sharded_pingpong",
        &fs_disk,
        &disk_budget,
        disk_base,
        &seeds,
        1,
    )?;
    run_case(
        "disk_sharded_pingpong",
        &fs_disk,
        &disk_budget,
        disk_base,
        &seeds,
        15,
    )?;
    drop(fs_disk);
    let _ = std::fs::remove_dir_all(&tmp_root);

    Ok(())
}
