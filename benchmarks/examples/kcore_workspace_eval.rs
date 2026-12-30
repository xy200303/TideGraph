//! Reproducible release-mode workspace and latency measurement for resident `k_core_cpu`.
//!
//! Compares actual-degree dynamic `WorkspaceBuckets` against the `min(N - 1, |E|)` upper bound
//! across generous fast-path and exact tight-budget ceilings, reporting p50/p95 latency,
//! TideGraph `ResourceBudget` peak/output bytes, and OS process peak RSS / PeakWorkingSet64.

use serde_json::json;
use std::{process::Command, time::Instant};
use tidegraph::{CsrGraph, Engine, Error, Graph, Resource::Host, ResourceBudget, Result};

fn os_peak_rss_bytes() -> Option<u64> {
    let pid = std::process::id();
    if cfg!(windows) {
        let out = Command::new("pwsh")
            .args([
                "-NoProfile",
                "-Command",
                &format!("(Get-Process -Id {pid}).PeakWorkingSet64"),
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    } else if cfg!(target_os = "linux") {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    } else {
        None
    }
}

fn eval_case(
    name: &str,
    n: usize,
    edges: &[(u32, u32, f32)],
    max_simple_deg: usize,
    tight: bool,
) -> Result<serde_json::Value> {
    let warmups = 3usize;
    let samples = 31usize;
    let exact_ws_bytes = (4 * n + max_simple_deg + 1) * size_of::<u32>();
    let old_bound_deg = n.saturating_sub(1).min(edges.len());
    let old_bound_ws_bytes = (4 * n + old_bound_deg + 1) * size_of::<u32>();
    let output_bytes = n * size_of::<u32>();

    let csr = CsrGraph::from_edges(Some(n), edges, false)?;
    let base = csr.estimated_heap_bytes();
    let free = if tight { exact_ws_bytes } else { 64 << 20 };
    let budget = ResourceBudget::new(name, [(Host, ((base + free) * 5).div_ceil(4))]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);

    let mut times_ms = Vec::with_capacity(samples);
    let mut retained_during_live = 0usize;
    for round in 0..(warmups + samples) {
        let t0 = Instant::now();
        let cores = g.k_core_on(Engine::Cpu)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        if cores.len() != n {
            return Err(Error::Internal("unexpected core length".into()));
        }
        retained_during_live = budget.usage(Host)?.reserved_bytes - base;
        drop(cores);
        if round >= warmups {
            times_ms.push(elapsed_ms);
        }
    }
    times_ms.sort_unstable_by(f64::total_cmp);
    let p50_ms = times_ms[(times_ms.len() * 50).div_ceil(100) - 1];
    let p95_ms = times_ms[(times_ms.len() * 95).div_ceil(100) - 1];
    let usage = budget.usage(Host)?;
    let tg_peak_delta = usage.peak_bytes - base;
    let after_drop = usage.reserved_bytes - base;

    Ok(json!({
        "case": name,
        "nodes": n,
        "edges": edges.len(),
        "tight_budget": tight,
        "max_simple_degree": max_simple_deg,
        "tg_graph_base_bytes": base,
        "old_upper_bound_workspace_bytes": old_bound_ws_bytes,
        "tg_workspace_peak_delta_bytes": tg_peak_delta,
        "saved_workspace_bytes": old_bound_ws_bytes.saturating_sub(tg_peak_delta),
        "tg_output_retained_bytes": retained_during_live,
        "expected_output_bytes": output_bytes,
        "tg_after_drop_delta_bytes": after_drop,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
    }))
}

fn main() -> Result<()> {
    let chain_1k: Vec<_> = (1..1024u32).map(|u| (u - 1, u, 1.0)).collect();
    let chain_100k: Vec<_> = (1..100_000u32).map(|u| (u - 1, u, 1.0)).collect();

    let hub_n = 100_000usize;
    let hub_deg = 2048u32;
    let mut skewed_100k = Vec::with_capacity(hub_n);
    for v in 1..=hub_deg {
        skewed_100k.push((0, v, 1.0));
    }
    for u in 2..hub_n as u32 {
        skewed_100k.push((u - 1, u, 1.0));
    }

    let cases = vec![
        eval_case("chain_1024_tight", 1024, &chain_1k, 2, true)?,
        eval_case("chain_100k_fast", 100_000, &chain_100k, 2, false)?,
        eval_case("chain_100k_tight", 100_000, &chain_100k, 2, true)?,
        eval_case(
            "skewed_hub_100k_fast",
            hub_n,
            &skewed_100k,
            hub_deg as usize,
            false,
        )?,
        eval_case(
            "skewed_hub_100k_tight",
            hub_n,
            &skewed_100k,
            hub_deg as usize,
            true,
        )?,
    ];
    let payload = json!({
        "process_peak_rss_bytes": os_peak_rss_bytes(),
        "cases": cases,
    });
    println!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}
