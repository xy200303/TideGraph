//! Admission only. No graph, page faults from a payload, eviction or disk I/O.
//! Durations are wall time divided by the aggregate operation count.
use serde_json::{Value, json};
use std::hint::black_box;
use std::sync::{Arc, Barrier};
use std::time::Instant;
use tidegraph::{Error, Headroom, Resource::Host, ResourceBudget, Result};

const SAMPLES: usize = 31;
const WARMUP: usize = 3;
const GROUP: usize = 16;
const REQUEST_BYTES: usize = 4096;

#[derive(Clone, Copy, Debug)]
enum Operation {
    Control,
    Probe,
    Reserve,
    Measured,
    Separate,
    Grouped,
}

fn run(op: Operation, budget: &Arc<ResourceBudget>, iterations: usize) -> Result<()> {
    // Same peak and lifetime: sixteen 4 KiB slots used together and
    // released at the phase boundary. Only the admission granularity changes.
    if matches!(op, Operation::Separate | Operation::Grouped) {
        for _ in 0..iterations / GROUP {
            let sizes = black_box([REQUEST_BYTES; GROUP]);
            if matches!(op, Operation::Separate) {
                let mut tickets: [Option<tidegraph::Reservation>; GROUP] =
                    std::array::from_fn(|_| None);
                for (ticket, bytes) in tickets.iter_mut().zip(sizes) {
                    *ticket =
                        Some(budget.reserve_measured(&[(Host, bytes)], Headroom::measure_host)?);
                }
                black_box(&tickets);
            } else {
                let mut remaining = sizes.iter().sum::<usize>();
                let ticket =
                    budget.reserve_measured(&[(Host, remaining)], Headroom::measure_host)?;
                for bytes in sizes {
                    remaining = remaining
                        .checked_sub(black_box(bytes))
                        .ok_or_else(|| Error::Internal("phase exceeded".into()))?;
                }
                black_box(remaining);
                drop(ticket);
            }
        }
        return Ok(());
    }
    for _ in 0..iterations {
        let bytes = black_box(REQUEST_BYTES);
        match op {
            Operation::Separate | Operation::Grouped => {
                return Err(Error::Internal("invalid group".into()));
            }
            Operation::Control => {
                black_box(bytes);
            }
            Operation::Probe => {
                black_box(Headroom::measure_host());
            }
            Operation::Reserve => drop(black_box(budget.reserve(&[(Host, bytes)])?)),
            Operation::Measured => drop(black_box(
                budget.reserve_measured(&[(Host, bytes)], Headroom::measure_host)?,
            )),
        }
    }
    Ok(())
}

fn measure(op: Operation, threads: usize, shared: bool) -> Result<Value> {
    let make = || ResourceBudget::new("bench", [(Host, 1 << 30)]);
    let common = make();
    let budgets = (0..threads)
        .map(|_| if shared { common.clone() } else { make() })
        .collect::<Vec<_>>();
    let iterations = if matches!(op, Operation::Separate | Operation::Grouped) {
        2048
    } else if matches!(op, Operation::Measured | Operation::Probe) {
        1000
    } else {
        20_000
    };
    let barrier = Barrier::new(threads + 1);
    let mut samples = Vec::with_capacity(SAMPLES);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for budget in &budgets {
            let gate = &barrier;
            handles.push(scope.spawn(move || {
                // Keep rendezvous paired even after a failed probe.
                let mut result = Ok(());
                for _ in 0..WARMUP + SAMPLES {
                    gate.wait();
                    if result.is_ok() {
                        result = run(op, budget, iterations);
                    }
                    gate.wait();
                }
                result
            }));
        }
        for round in 0..WARMUP + SAMPLES {
            let start = Instant::now();
            barrier.wait();
            barrier.wait();
            if round >= WARMUP {
                samples.push(start.elapsed().as_secs_f64() * 1e9 / (threads * iterations) as f64);
            }
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| Error::Runtime("benchmark worker panicked".into()))??;
        }
        Ok(())
    })?;
    for budget in &budgets {
        let usage = budget.usage(Host)?;
        if matches!(op, Operation::Separate | Operation::Grouped)
            && !(GROUP * REQUEST_BYTES..=threads * GROUP * REQUEST_BYTES)
                .contains(&usage.peak_bytes)
        {
            return Err(Error::Internal("unexpected peak reservation".into()));
        }
        if usage.reserved_bytes != 0 {
            return Err(Error::Internal("leaked host reservation".into()));
        }
    }
    let mut sorted = samples.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    Ok(
        json!({"operation":format!("{op:?}"),"threads":threads,"shared":shared,
        "ops_per_thread": iterations, "median_ns_per_op":sorted[SAMPLES/2],
        "p95_ns_per_op":sorted[(SAMPLES*95).div_ceil(100)-1], "samples_ns_per_op":samples}),
    )
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut results = Vec::new();
    for op in [
        Operation::Control,
        Operation::Probe,
        Operation::Reserve,
        Operation::Measured,
        Operation::Separate,
        Operation::Grouped,
    ] {
        results.push(measure(op, 1, true)?);
        if !matches!(op, Operation::Control | Operation::Probe) {
            results.push(measure(op, 4, false)?);
            results.push(measure(op, 4, true)?);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
            "logical_cpus":std::thread::available_parallelism()?.get(),
            "debug_assertions":cfg!(debug_assertions), "request_bytes":REQUEST_BYTES,
            "group_slots":GROUP, "warmup": WARMUP, "samples":SAMPLES, "results":results,
        }))?
    );
    Ok(())
}
