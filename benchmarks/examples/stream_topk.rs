//! End-to-end directed Top-K over scored rows, file vectors, sparse features and edge rules.
//! The counting allocator belongs only to this standalone executable.
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};
use tidegraph::{
    BuildOpts, CancellationToken, Engine, Error, ExecutionPlanner,
    Resource::{Host, Scratch},
    ResourceBudget, Result, ScoredRows, TopKSource,
};

const ROWS: usize = 1_000_000;
const K: usize = 32;
const BLOCK: usize = 8192;
const CAP: usize = 128 << 20;
const EDGES: usize = ROWS * K;

#[macro_use]
mod support;
install_global_allocator!(super::track, super::untrack);

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static LARGEST: AtomicUsize = AtomicUsize::new(0);
static FULL_ARRAYS: AtomicUsize = AtomicUsize::new(0);

fn track(bytes: usize) {
    let now = LIVE.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(now, Relaxed);
    LARGEST.fetch_max(bytes, Relaxed);
    // concat_tiles allocates these final arrays at their exact sizes.
    if bytes == (ROWS + 1) * 8 || bytes == EDGES * 4 {
        FULL_ARRAYS.fetch_add(1, Relaxed);
    }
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

fn candidates(block: &mut ScoredRows<'_>) -> Result<()> {
    for u in block.source_range() {
        block.offer(u, u, 1.)?;
        block.offer(u, (u + K + 2) % ROWS, 0.05)?;
        block.offer(u, (u + K + 1) % ROWS, 0.25)?;
        block.offer(u, (u + 1) % ROWS, 0.125)?;
        for step in (1..=K).rev() {
            block.offer(u, (u + step) % ROWS, 0.875)?;
        }
    }
    Ok(())
}

const RULE_GROUPS: usize = 25_000;
const GROUPS: usize = 128;
const REAL_ROWS: usize = 8193;

fn case() -> Result<String> {
    let case = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "scores".to_owned());
    match case.as_str() {
        "scores" | "cosine" | "jaccard" | "rule_bucket" => Ok(case),
        _ => Err(Error::InvalidArgument(
            "expected scores, cosine, jaccard or rule_bucket".into(),
        )),
    }
}

use support::rss::peak_working_set_bytes;

fn main() -> Result<()> {
    use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
    use tidegraph::{FeatureLoadOpts, SimilarityMode, load_features_csv};
    let case = case()?;
    let scored = case == "scores";
    let rule = case == "rule_bucket";
    let large = scored || rule;
    let nodes = if large { ROWS } else { REAL_ROWS };
    let tile_nodes = if large { BLOCK } else { 512 };
    let edges = nodes * K;
    let root = std::env::temp_dir().join(format!("tg-topk-audit-{}", std::process::id()));
    fs::create_dir(&root)?;
    let owned = Owned(root);
    let opts = BuildOpts::new(K, 0.1)
        .with_tile_nodes(tile_nodes)
        .with_disk_scanned_output(true)
        .with_out_dir(owned.0.join("graph"));
    let budget = ResourceBudget::new("stream-audit", [(Host, CAP), (Scratch(0), 600 << 20)]);
    let planner = ExecutionPlanner::new(Arc::clone(&budget));
    let file = owned.0.join("vectors.f32");
    let read_vectors = |first: usize, out: &mut [f32]| -> Result<usize> {
        let mut input = fs::File::open(&file)?;
        input.seek(SeekFrom::Start((first * GROUPS * 4) as u64))?;
        let mut buf = [0u8; 16384];
        for part in out.chunks_mut(buf.len() / 4) {
            let bytes = &mut buf[..part.len() * 4];
            input.read_exact(bytes)?;
            for (dst, src) in part.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*src);
            }
        }
        Ok(out.len())
    };
    let features;
    let table;
    let spec;
    let source = match case.as_str() {
        "rule_bucket" => {
            use tidegraph::{CandidateBlocking, EdgeKernelSpec, KernelExpr, NodeFeatureTable};
            table = NodeFeatureTable::new(nodes).with_i64_col(
                "group",
                (0..nodes).map(|u| (u % RULE_GROUPS) as i64).collect(),
            )?;
            spec = EdgeKernelSpec::new(KernelExpr::constant(1.))
                .with_top_k(K)
                .with_threshold_tau(0.1)
                .with_tile_nodes(tile_nodes)
                .with_blocking(CandidateBlocking::BucketBy {
                    col: "group".to_owned(),
                });
            TopKSource::Rule {
                nodes: &table,
                spec: &spec,
            }
        }
        "cosine" => {
            let mut data = BufWriter::new(fs::File::create_new(&file)?);
            for u in 0..nodes {
                let mut row = [0; GROUPS * 4];
                let start = (u % GROUPS) * 4;
                row[start..start + 4].copy_from_slice(&2f32.to_le_bytes());
                data.write_all(&row)?;
            }
            data.flush()?;
            TopKSource::Cosine {
                num_nodes: nodes,
                dim: GROUPS,
                read: &read_vectors,
            }
        }
        "jaccard" => {
            let path = owned.0.join("features.csv");
            let mut data = BufWriter::new(fs::File::create_new(&path)?);
            writeln!(data, "id,features")?;
            for u in 0..nodes {
                writeln!(data, "v{u},class{}", u % GROUPS)?;
            }
            data.flush()?;
            drop(data);
            let input = FeatureLoadOpts::new()
                .with_mode(tidegraph::LoadMode::Lazy)
                .with_header(true)
                .with_columns("id", "features")
                .with_weighted_idf(false)
                .with_tile_nodes(768)
                .with_cache_dir(owned.0.join("shards"));
            features = load_features_csv(&path, &input)?;
            assert_eq!(
                (features.num_nodes(), features.num_features()),
                (nodes, GROUPS)
            );
            TopKSource::Features {
                features: &features,
                mode: SimilarityMode::Exact,
            }
        }
        _ => TopKSource::Scores {
            num_nodes: nodes,
            read: &candidates,
        },
    };
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    LARGEST.store(0, Relaxed);
    FULL_ARRAYS.store(0, Relaxed);
    let work = tidegraph::RuleWork::current();
    let start = Instant::now();
    let execution = planner.build_top_k_stream(
        source,
        &opts,
        Some(Engine::Cpu),
        &CancellationToken::default(),
    )?;
    let elapsed = start.elapsed();
    let work = work.since();
    assert_eq!(work.expressions_compiled, u64::from(rule));
    let heap_peak = PEAK.load(Relaxed);
    let largest = LARGEST.load(Relaxed);
    let full_arrays = FULL_ARRAYS.load(Relaxed);
    let peak_rss = peak_working_set_bytes();
    let usage = budget.usage(Host)?;
    let disk = budget.usage(Scratch(0))?;
    assert_eq!(disk.reserved_bytes, 0);
    assert_eq!(disk.peak_bytes, execution.plan.scratch_bytes()?);
    let allowance = usage.usable_bytes(CAP);
    assert_eq!(usage.peak_bytes, execution.plan.peak_host_bytes);
    assert!(usage.peak_bytes <= allowance);
    assert!(heap_peak <= allowance);
    if large {
        assert!(largest < EDGES * 4);
        assert_eq!(full_arrays, 0);
    }
    assert_eq!(execution.written_tiles, nodes.div_ceil(tile_nodes));
    assert_eq!(execution.largest_tile_edges, tile_nodes * K);
    let catalog = execution
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("expected disk result".into()))?;
    assert_eq!(
        (catalog.num_nodes, catalog.num_edges, catalog.directed),
        (nodes, edges, true)
    );
    assert!(Arc::ptr_eq(catalog.resource_budget(), &budget));
    let mut verified = 0usize;
    for i in 0..catalog.num_chunks {
        let tile = catalog.read_chunk(i)?;
        assert_eq!(tile.start_node * K, verified);
        for u in tile.start_node..tile.start_node + tile.num_nodes {
            let (indices, weights) = tile.neighbors_of_global(u);
            assert_eq!(indices.len(), K);
            let wrapped = (u + K + 1).saturating_sub(ROWS);
            for (j, &target) in indices.iter().enumerate() {
                let expected = if !scored {
                    let groups = if rule { RULE_GROUPS } else { GROUPS };
                    let first = u % groups + j * groups;
                    if first >= u { first + groups } else { first }
                } else if j < wrapped {
                    j
                } else {
                    u + 1 + (j - wrapped)
                };
                assert_eq!(target as usize, expected);
                assert_eq!(weights[j], if scored { 0.875 } else { 1.0 });
            }
            verified += indices.len();
        }
    }
    assert_eq!(verified, edges);
    drop(catalog);
    let report = json!({
        "peak_rss_bytes":peak_rss,"os":std::env::consts::OS,"arch":std::env::consts::ARCH,
        "case":case,"debug_assertions":cfg!(debug_assertions),"plan":execution.plan,
        "limit_bytes":CAP,"watermark_pct":usage.watermark_pct,"usable_bytes":allowance,
        "scratch_limit_bytes":disk.limit_bytes,"peak_scratch_reserved_bytes":disk.peak_bytes,
        "build_ms":elapsed.as_secs_f64()*1000.0,
        "heap_start_bytes":before,"peak_live_heap_bytes":heap_peak,
        "largest_allocation_bytes":largest,"full_size_array_allocations":large.then_some(full_arrays),
        "compiled_expressions":work.expressions_compiled,
        "full_csr_bytes":nodes*12+8+edges*8,"peak_reserved_bytes":usage.peak_bytes,
        "tiles":execution.written_tiles,"largest_tile_edges":execution.largest_tile_edges,
        "input_candidates":scored.then_some(ROWS*(K+4)),"verified_edges":verified
    });
    drop(execution);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    drop(owned);
    println!("{report}");
    Ok(())
}
