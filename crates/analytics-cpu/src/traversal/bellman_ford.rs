//! Resident Queue-Bellman-Ford (SPFA + $N$-step negative-cycle reachability) over [`CsrGraph`].

use tg_backend::BellmanFordResult;
use tg_core::{CsrGraph, Error, Result};

// ============================================================================
// 1. BELLMAN-FORD SHORTEST PATHS & NEGATIVE-CYCLE DETECTION (`bellman_ford`)
// ============================================================================

pub(crate) fn has_predecessor_cycle(
    pred: &[u32],
    visit_stamp: &mut [u32],
    cur_stamp: &mut u32,
) -> bool {
    let n = pred.len();
    for start in 0..n {
        if pred[start] == u32::MAX || visit_stamp[start] != 0 {
            continue;
        }
        *cur_stamp = cur_stamp.wrapping_add(1).max(1);
        let stamp = *cur_stamp;
        let mut curr = start;
        while curr < n && pred[curr] != u32::MAX {
            if visit_stamp[curr] == stamp {
                return true;
            }
            if visit_stamp[curr] != 0 {
                break;
            }
            visit_stamp[curr] = stamp;
            curr = pred[curr] as usize;
        }
    }
    false
}

/// Queue-optimized Bellman-Ford (SPFA + periodic $O(N)$ predecessor-cycle check) supporting
/// negative edge weights and exact reachable negative-cycle detection.
pub fn compute_bellman_ford_cpu(graph: &CsrGraph, source: u32) -> Result<BellmanFordResult> {
    let ws = graph.workspace();
    let n = graph.num_nodes;
    if (source as usize) >= n {
        return Err(Error::InvalidArgument(format!(
            "bellman_ford source {} >= num_nodes {}",
            source, n
        )));
    }

    let mut dist64 = ws.alloc_filled(n, f64::INFINITY)?;
    let mut pred = ws.alloc_filled(n, u32::MAX)?;
    let mut in_queue = ws.alloc_filled(n, false)?;
    let mut relax_count = ws.alloc_filled(n, 0_usize)?;
    let mut visit_stamp = ws.alloc_filled(n, 0_u32)?;
    let mut cur_stamp = 0_u32;
    let mut queue = ws.deque(n)?;

    dist64[source as usize] = 0.0;
    in_queue[source as usize] = true;
    queue.push_back(source)?;

    let mut pops_since_check = 0_usize;
    let check_interval = n.max(64);

    while let Some(u_u32) = queue.pop_front() {
        let u = u_u32 as usize;
        in_queue[u] = false;
        let du = dist64[u];
        if !du.is_finite() {
            continue;
        }

        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        for pos in s..e {
            let w_f32 = graph.weights[pos];
            if !w_f32.is_finite() {
                return Err(Error::InvalidArgument(
                    "bellman_ford encountered non-finite edge weight".into(),
                ));
            }
            let v_u32 = graph.indices[pos];
            let v = v_u32 as usize;
            let cand = du + (w_f32 as f64);
            let tol = 1e-11 * (1.0 + dist64[v].abs().min(1e18));
            if cand < dist64[v] - tol {
                if v == u {
                    return Ok(BellmanFordResult {
                        has_negative_cycle: true,
                        distances: Default::default(),
                        predecessors: Default::default(),
                    });
                }
                dist64[v] = cand;
                pred[v] = u_u32;
                relax_count[v] += 1;
                if relax_count[v] >= n {
                    return Ok(BellmanFordResult {
                        has_negative_cycle: true,
                        distances: Default::default(),
                        predecessors: Default::default(),
                    });
                }
                if !in_queue[v] {
                    in_queue[v] = true;
                    // SLF (Small Label First) heuristic speeds up sparse graphs:
                    if let Some(&front) = queue.front()
                        && cand < dist64[front as usize]
                    {
                        queue.push_front(v_u32)?;
                    } else {
                        queue.push_back(v_u32)?;
                    }
                }
            }
        }

        pops_since_check += 1;
        if pops_since_check >= check_interval {
            pops_since_check = 0;
            visit_stamp.fill(0);
            if has_predecessor_cycle(&pred, &mut visit_stamp, &mut cur_stamp) {
                return Ok(BellmanFordResult {
                    has_negative_cycle: true,
                    distances: Default::default(),
                    predecessors: Default::default(),
                });
            }
        }
    }

    // Source never has a predecessor on the shortest-path tree unless a negative cycle reached it:
    if pred[source as usize] != u32::MAX {
        if dist64[source as usize] < -1e-11 {
            return Ok(BellmanFordResult {
                has_negative_cycle: true,
                distances: Default::default(),
                predecessors: Default::default(),
            });
        }
        pred[source as usize] = u32::MAX;
    }

    let distances = ws
        .collect(dist64.iter().copied().map(|d| {
            if d.is_finite() {
                d as f32
            } else {
                f32::INFINITY
            }
        }))?
        .into_column();

    Ok(BellmanFordResult {
        has_negative_cycle: false,
        distances,
        predecessors: pred.into_column(),
    })
}
