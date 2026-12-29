//! Run one measured build. The parent prepares inputs, isolates each run,
//! and checks the sampled rows independently after this child exits.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};
use tidegraph::{
    BuildOpts, CancellationToken, Engine, Error, ExecutionPlanner, ExecutionWork, FeatureLoadOpts,
    Resource::{Host, Scratch},
    ResourceBudget, Result, SimilarityMode, TopKSource, load_features_csv,
};

#[path = "support/rss.rs"]
mod rss;

const DIM: usize = 10;
const K: usize = 32;
const TILE: usize = 2048;
const HOST_BYTES: usize = 32 << 20;
const SCRATCH_BYTES: usize = 256 << 20;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let invalid = || {
        Error::InvalidArgument(
            "usage: terrain_topk cosine|jaccard input_dir output_dir rows".into(),
        )
    };
    let case = args.next().ok_or_else(invalid)?;
    let input = PathBuf::from(args.next().ok_or_else(invalid)?);
    let output = PathBuf::from(args.next().ok_or_else(invalid)?);
    let nodes = args
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| (TILE + 1..=581_012).contains(&n))
        .ok_or_else(invalid)?;
    if args.next().is_some() {
        return Err(invalid());
    }
    std::fs::create_dir(&output)?;
    let start = Instant::now();
    let reads = AtomicUsize::new(0);
    let read = |first: usize, out: &mut [f32]| -> Result<usize> {
        let mut file = File::open(input.join("terrain.f32"))?;
        file.seek(SeekFrom::Start((first * DIM * 4) as u64))?;
        file.read_exact(bytemuck::cast_slice_mut(out))?;
        if cfg!(target_endian = "big") {
            for value in out.iter_mut() {
                *value = f32::from_bits(value.to_bits().swap_bytes());
            }
        }
        reads.fetch_add(out.len() * 4, Relaxed);
        Ok(out.len())
    };
    let features;
    let (source, threshold, vocabulary) = match case.as_str() {
        "cosine" => {
            assert_eq!(
                std::fs::metadata(input.join("terrain.f32"))?.len(),
                (nodes * DIM * 4) as u64
            );
            (
                TopKSource::Cosine {
                    num_nodes: nodes,
                    dim: DIM,
                    read: &read,
                },
                0.80,
                0,
            )
        }
        "jaccard" => {
            let options = FeatureLoadOpts::new()
                .with_mode(tidegraph::LoadMode::Lazy)
                .with_header(true)
                .with_columns("id", "features")
                .with_weighted_idf(false)
                .with_tile_nodes(TILE)
                .with_cache_dir(output.join("shards"));
            features = load_features_csv(&input.join("terrain.csv"), &options)?;
            assert_eq!(features.num_nodes(), nodes);
            (
                TopKSource::Features {
                    features: &features,
                    mode: SimilarityMode::Exact,
                },
                0.5,
                features.num_features(),
            )
        }
        _ => return Err(invalid()),
    };
    let preprocess_ms = start.elapsed().as_secs_f64() * 1000.;
    let opts = BuildOpts::new(K, threshold)
        .with_tile_nodes(TILE)
        .with_disk_scanned_output(true)
        .with_out_dir(output.join("graph"));
    let budget = ResourceBudget::new("terrain", [(Host, HOST_BYTES), (Scratch(0), SCRATCH_BYTES)]);
    let planner = ExecutionPlanner::new(Arc::clone(&budget));
    let before = ExecutionWork::current();
    let start = Instant::now();
    let execution = planner.build_top_k_stream(
        source,
        &opts,
        Some(Engine::Cpu),
        &CancellationToken::default(),
    )?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    let work = before.since();
    let peak = rss::peak_working_set_bytes();
    let host = budget.usage(Host)?;
    let scratch = budget.usage(Scratch(0))?;
    assert_eq!(work.full_materializations, 0);
    assert_eq!(scratch.reserved_bytes, 0);
    assert_eq!(scratch.peak_bytes, execution.plan.scratch_bytes()?);
    assert_eq!(host.peak_bytes, execution.plan.peak_host_bytes);
    let catalog = execution
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("expected a GraphAr catalog".into()))?;
    assert!(catalog.directed);
    assert_eq!(catalog.num_nodes, nodes);
    let mut fingerprint = Sha256::new();
    let mut visited = 0;
    let mut edges = 0;
    let mut samples = Vec::new();
    for i in 0..catalog.num_chunks {
        let tile = catalog.read_chunk(i)?;
        for u in tile.start_node..tile.start_node + tile.num_nodes {
            let (indices, weights) = tile.neighbors_of_global(u);
            assert_eq!(u, visited);
            assert!(indices.len() <= K && indices.windows(2).all(|v| v[0] < v[1]));
            assert!(
                indices
                    .iter()
                    .all(|&v| (v as usize) < nodes && v as usize != u)
            );
            assert!(weights.iter().all(|s| (threshold..=1.).contains(s)));
            assert_eq!(indices.len(), weights.len());
            fingerprint.update((indices.len() as u32).to_le_bytes());
            for (&v, &w) in indices.iter().zip(weights) {
                fingerprint.update(v.to_le_bytes());
                fingerprint.update(w.to_le_bytes());
            }
            if matches!(u, 0 | 1 | 2047 | 2048) || u == nodes - 1 || u.is_multiple_of(nodes / 12) {
                samples.push(json!({"source":u, "targets":indices, "scores":weights}));
            }
            visited += 1;
            edges += indices.len();
        }
    }
    assert_eq!((visited, edges), (nodes, catalog.num_edges));
    let report = json!({
        "case":case,"os":std::env::consts::OS,"arch":std::env::consts::ARCH,
        "debug_assertions":cfg!(debug_assertions),"verified_rows":visited, "verified_edges":edges,
        "threshold":threshold, "vocabulary":vocabulary, "replayed_bytes":reads.load(Relaxed),
        "preprocess_ms":preprocess_ms, "build_ms":elapsed_ms, "peak_working_set_bytes":peak,
        "host_limit_bytes":HOST_BYTES, "usable_host_bytes":host.usable_bytes(HOST_BYTES),
        "host_reserved_peak_bytes":host.peak_bytes, "scratch_reserved_peak_bytes":scratch.peak_bytes,
        "scratch_limit_bytes":SCRATCH_BYTES, "plan":execution.plan,
        "input_peak_bytes":execution.local_input_peak_bytes, "heap_peak_bytes":execution.local_heap_peak_bytes,
        "kernel_peak_bytes":execution.local_kernel_peak_bytes, "output_peak_bytes":execution.local_tile_peak_bytes,
        "written_tiles":execution.written_tiles, "checkpoint_hits":execution.checkpoint_hits,
        "full_materializations":work.full_materializations,"result_sha256":fingerprint.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "samples":samples
    });
    drop(catalog);
    drop(execution);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    println!("{report}");
    Ok(())
}
