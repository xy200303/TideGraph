//! Cross-version executable. Only the public API shared with tag v0.5.7 is used.
use std::{hint::black_box, time::Instant};
use tidegraph as tg;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let case = std::env::args().nth(1).ok_or("missing case")?;
    let n = 65_536u32;
    let mut edges = Vec::with_capacity(n as usize * 4);
    for u in 0..n {
        for step in [1, 23, 1031, 8191] {
            let v = if case == "sparse" {
                (u & !63) + (u + step) % 64
            } else {
                (u + step) % n
            };
            edges.push((u, v, 1.0));
        }
    }
    let graph = tg::import_edges(Some(n as usize), &edges, true)?;
    drop(edges);
    for _ in 0..34 {
        let t = Instant::now();
        let (elapsed, digest) = match case.as_str() {
            "bfs" | "sparse" => {
                let d = black_box(graph.bfs_on(0, tg::Engine::Cpu)?);
                let elapsed = t.elapsed();
                let reached = d.iter().filter(|&&x| x != u32::MAX).count();
                assert_eq!(reached, if case == "sparse" { 64 } else { n as usize });
                (elapsed, checksum(d.iter().copied()))
            }
            "sssp" => {
                let d = black_box(graph.sssp_on(0, 1.0, tg::Engine::Cpu)?);
                let elapsed = t.elapsed();
                assert!(d.iter().all(|x| x.is_finite() && x.fract() == 0.0));
                (elapsed, checksum(d.iter().map(|&x| x as u32)))
            }
            "scc" => {
                let labels = black_box(graph.scc_on(tg::Engine::Cpu)?);
                let elapsed = t.elapsed();
                assert_eq!(labels.len(), n as usize);
                assert!(labels.iter().all(|&x| x == labels[0]));
                (elapsed, 1)
            }
            other => return Err(format!("unknown case {other}").into()),
        };
        #[cfg(tg_usage)]
        let peak = graph
            .resource_budget()
            .usage(tg::Resource::Host)?
            .peak_bytes;
        #[cfg(not(tg_usage))]
        let peak = 0usize;
        println!("{} {digest} {peak}", elapsed.as_nanos());
    }
    // Let the parent sample peak working set after all allocations.
    std::io::stdin().read_line(&mut String::new())?;
    Ok(())
}

fn checksum(values: impl Iterator<Item = u32>) -> u64 {
    values.fold(0u64, |acc, v| {
        acc.wrapping_mul(31).wrapping_add(u64::from(v))
    })
}
