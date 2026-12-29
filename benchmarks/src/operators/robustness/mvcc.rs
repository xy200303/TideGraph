//! Concurrent `SpaceManager` MVCC watermark isolation, compaction, and LRU hibernation stress.

use crate::datasets::next_u64;
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tidegraph::{self as tg, ContextSubgraphOpts, DeltaEdgeRecord, Error, SpaceManager};

#[derive(Serialize)]
pub struct MvccStressEval {
    pub base_nodes: usize,
    pub base_edges: usize,
    pub delta_batches: usize,
    pub total_delta_mutations: usize,
    pub reader_threads: usize,
    pub total_concurrent_reads: usize,
    pub stale_watermark_violations: usize,
    pub read_p50_us: f64,
    pub read_p95_us: f64,
    pub read_p99_us: f64,
    pub write_batch_avg_us: f64,
    pub compaction_ms: f64,
    pub reindexed_holes: bool,
    pub nodes_before_compact: usize,
    pub nodes_after_compact: usize,
}

pub fn eval_mvcc_concurrent_stress(tmp_dir: &std::path::Path) -> tg::Result<MvccStressEval> {
    // Base CSR with intentional high-ID sparse hole (`0..10_000` active + vertex `49_999` sparse outlier)
    let mut rng = 0x51A9_5ACE_u64;
    let active_base = 10_000_usize;
    let mut base_edges = Vec::with_capacity(80_000);
    for i in 0..80_000_i64 {
        let u = (next_u64(&mut rng) as usize % active_base) as u32;
        let v = (next_u64(&mut rng) as usize % active_base) as u32;
        if u != v {
            base_edges.push((u, v, 1.0_f32, 1_u16, i + 1));
        }
    }
    // Sparse high-ID vertex 49_999 that will be tombstoned during delta stream so hole reclamation shrinks 50,000 -> ~10,000!
    base_edges.push((0, 49_999, 1.0, 1, 90_000));
    let base_csr = tg::CsrGraph::from_typed_edges(Some(50_000), &base_edges, None, true)?;
    let base_e_count = base_csr.num_edges();

    let mgr = SpaceManager::new(tmp_dir.join("mvcc_bench_cache"), None, 8, 60_000);
    mgr.mount_space("stress_space", base_csr, 100, None, None)?;
    let space = mgr.get_or_wake_space("stress_space")?;

    let stop = Arc::new(AtomicBool::new(false));
    let reader_threads = 6_usize;
    let mut handles = Vec::with_capacity(reader_threads);

    for tid in 0..reader_threads {
        let sp = Arc::clone(&space);
        let stop_flag = Arc::clone(&stop);
        handles.push(std::thread::spawn(
            move || -> tg::Result<(Vec<f64>, usize)> {
                let mut latencies_us = Vec::with_capacity(4_096);
                let mut violations = 0_usize;
                let mut last_seen_seq = 100_i64;
                let anchor = ((tid * 137) % active_base) as u32;
                while !stop_flag.load(Ordering::Relaxed) {
                    let t0 = Instant::now();
                    let snap = sp.load();
                    if snap.applied_seq < last_seen_seq {
                        violations += 1; // monotonic Read-Your-Writes check
                    }
                    last_seen_seq = snap.applied_seq;
                    let ctx = tg::context_subgraph_snapshot(
                        &snap,
                        &ContextSubgraphOpts {
                            anchors: vec![(anchor, 1.0)],
                            max_nodes: 16,
                            max_edges: 32,
                            max_hops: 2,
                            bridge_anchors: false,
                            ..ContextSubgraphOpts::default()
                        },
                    )?;
                    if ctx.nodes.is_empty() {
                        violations += 1;
                    }
                    latencies_us.push(t0.elapsed().as_secs_f64() * 1.0e6);
                }
                Ok((latencies_us, violations))
            },
        ));
    }

    // Writer applies 80 batches x 100 mutations = 8,000 live delta mutations while 6 readers hammer lock-free snapshots:
    let delta_batches = 80_usize;
    let batch_size = 100_usize;
    let mut write_us_sum = 0.0_f64;
    for b in 1..=delta_batches {
        let seq = 100 + b as i64;
        let mut upserts = Vec::with_capacity(batch_size);
        for k in 0..batch_size {
            let u = ((b * 97 + k * 13) % active_base) as u32;
            let v = ((b * 53 + k * 29 + 1) % active_base) as u32;
            upserts.push(DeltaEdgeRecord {
                src: u,
                dst: v,
                weight: 1.5,
                timestamp_ms: Some(1_700_000_000 + seq),
                edge_type: 2,
                edge_seq_id: seq * 1000 + k as i64,
            });
        }
        let removes: &[(u32, u32)] = if b == delta_batches {
            &[(0, 49_999)] // tombstone sparse high-ID outlier on final batch!
        } else {
            &[]
        };
        let tw = Instant::now();
        space.apply_delta(seq, &upserts, removes, &[], None)?;
        write_us_sum += tw.elapsed().as_secs_f64() * 1.0e6;
    }

    stop.store(true, Ordering::Relaxed);
    let mut all_lat = Vec::new();
    let mut total_violations = 0_usize;
    for h in handles {
        let (lat, v) = h
            .join()
            .map_err(|_| Error::Runtime("MVCC reader thread panicked".into()))??;
        all_lat.extend(lat);
        total_violations += v;
    }
    if all_lat.is_empty() {
        let t0 = Instant::now();
        let snap = space.load();
        let _ = tg::context_subgraph_snapshot(
            &snap,
            &ContextSubgraphOpts {
                anchors: vec![(0, 1.0)],
                max_nodes: 16,
                ..ContextSubgraphOpts::default()
            },
        );
        all_lat.push(t0.elapsed().as_secs_f64() * 1.0e6);
    }
    all_lat.sort_by(|a, b| a.total_cmp(b));
    let n_reads = all_lat.len();
    let p50 = all_lat[n_reads / 2];
    let p95 = all_lat[(n_reads * 95 / 100).min(n_reads - 1)];
    let p99 = all_lat[(n_reads * 99 / 100).min(n_reads - 1)];

    let nodes_before = space.load().effective_num_nodes;
    let tc = Instant::now();
    let (compacted, reindexed_holes) = space.compact(true, 0.20, 4, None, None)?;
    let compaction_ms = tc.elapsed().as_secs_f64() * 1000.0;

    Ok(MvccStressEval {
        base_nodes: 50_000,
        base_edges: base_e_count,
        delta_batches,
        total_delta_mutations: delta_batches * batch_size + 1,
        reader_threads,
        total_concurrent_reads: n_reads,
        stale_watermark_violations: total_violations,
        read_p50_us: p50,
        read_p95_us: p95,
        read_p99_us: p99,
        write_batch_avg_us: write_us_sum / (delta_batches as f64),
        compaction_ms,
        reindexed_holes,
        nodes_before_compact: nodes_before,
        nodes_after_compact: compacted.effective_num_nodes,
    })
}
