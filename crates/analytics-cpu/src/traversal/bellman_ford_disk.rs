//! Out-of-Core chunk-streamed Bellman-Ford shortest paths over [`DiskGraphCatalog`].

use tg_backend::BellmanFordResult;
use tg_core::{DiskGraphCatalog, Error, Result};

/// Out-of-Core Bellman-Ford streaming passes over [`DiskGraphCatalog`] (`< 1 MB` topology RAM).
pub fn compute_bellman_ford_ooc_stream(
    catalog: &DiskGraphCatalog,
    source: u32,
) -> Result<BellmanFordResult> {
    let ws = catalog.workspace();
    let n = catalog.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "bellman_ford source {} >= num_nodes {}",
            source, n
        )));
    }
    let mut dist64 = ws.alloc_filled(n, f64::INFINITY)?;
    let mut pred = ws.alloc_filled(n, u32::MAX)?;
    dist64[source as usize] = 0.0;

    for pass in 0..=n {
        let mut any_relaxed = false;
        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let u = chunk.start_node + local_u;
                let du = dist64[u];
                if !du.is_finite() {
                    continue;
                }
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for pos in s..e {
                    let w = chunk.weights[pos];
                    if !w.is_finite() {
                        return Err(Error::InvalidArgument(
                            "bellman_ford encountered non-finite edge weight".into(),
                        ));
                    }
                    let v = chunk.indices[pos] as usize;
                    let cand = du + (w as f64);
                    let tol = 1e-11 * (1.0 + dist64[v].abs().min(1e18));
                    if cand < dist64[v] - tol {
                        dist64[v] = cand;
                        pred[v] = u as u32;
                        any_relaxed = true;
                    }
                }
            }
            Ok(())
        })?;

        if !any_relaxed {
            pred[source as usize] = u32::MAX;
            let distances = ws
                .collect(dist64.iter().copied().map(|d| {
                    if d.is_finite() {
                        d as f32
                    } else {
                        f32::INFINITY
                    }
                }))?
                .into_column();
            return Ok(BellmanFordResult {
                has_negative_cycle: false,
                distances,
                predecessors: pred.into_column(),
            });
        }
        if pass == n {
            return Ok(BellmanFordResult {
                has_negative_cycle: true,
                distances: Default::default(),
                predecessors: Default::default(),
            });
        }
    }

    Ok(BellmanFordResult {
        has_negative_cycle: true,
        distances: Default::default(),
        predecessors: Default::default(),
    })
}
