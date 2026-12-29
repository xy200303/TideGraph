use super::observation::SimpleErgmGraph;
use super::rng::FastRng;
use ahash::AHashSet;
use tg_core::{Error, Result, Workspace, WorkspaceBuffer};

#[derive(Clone, Copy)]
pub(super) struct DyadRecord {
    pub(super) u: u32,
    pub(super) v: u32,
    pub(super) is_edge: bool,
}

pub(super) fn enumerate_or_sample_dyads(
    g: &SimpleErgmGraph,
    ws: &Workspace,
    use_full_dyads: bool,
    target_neg_samples: usize,
    seed: u64,
) -> Result<WorkspaceBuffer<DyadRecord>> {
    ws.check_cancelled()?;
    let n = g.num_nodes;
    let total_dyads = usize::try_from(g.total_dyads())
        .map_err(|_| Error::InvalidArgument("ERGM dyad count overflow".into()))?;

    if use_full_dyads {
        let mut all = ws.with_capacity::<DyadRecord>(total_dyads)?;
        let mut step = 0_usize;
        if g.directed {
            for u in 0..n {
                for v in 0..n {
                    if u == v {
                        continue;
                    }
                    if (step & 4095) == 0 {
                        ws.check_cancelled()?;
                    }
                    step += 1;
                    all.push(DyadRecord {
                        u: u as u32,
                        v: v as u32,
                        is_edge: g.has_edge(u, v),
                    })?;
                }
            }
        } else {
            for u in 0..n {
                for v in (u + 1)..n {
                    if (step & 4095) == 0 {
                        ws.check_cancelled()?;
                    }
                    step += 1;
                    all.push(DyadRecord {
                        u: u as u32,
                        v: v as u32,
                        is_edge: g.has_edge(u, v),
                    })?;
                }
            }
        }
        return Ok(all);
    }

    let total_sampled = g
        .pos_edges
        .len()
        .checked_add(target_neg_samples)
        .ok_or_else(|| Error::InvalidArgument("ERGM sampled dyad count overflow".into()))?;
    let mut sampled = ws.with_capacity::<DyadRecord>(total_sampled)?;
    for (idx, &(u, v)) in g.pos_edges.iter().enumerate() {
        if (idx & 4095) == 0 {
            ws.check_cancelled()?;
        }
        sampled.push(DyadRecord {
            u,
            v,
            is_edge: true,
        })?;
    }

    // Reserve transient hash-set bucket footprint under `ws` and release it as soon as sampling ends.
    let _seen_guard = ws.with_capacity::<[u8; 16]>(target_neg_samples)?;
    let mut seen_neg = AHashSet::new();
    seen_neg
        .try_reserve(target_neg_samples)
        .map_err(|e| Error::Runtime(format!("workspace allocation failed: {e}")))?;

    let mut rng = FastRng::from_seed(seed, 0xCC01);
    let max_trials = target_neg_samples.saturating_mul(24).max(4096);
    let mut trials = 0_usize;

    while seen_neg.len() < target_neg_samples && trials < max_trials {
        if (trials & 4095) == 0 {
            ws.check_cancelled()?;
        }
        trials += 1;
        let u = rng.gen_index(n);
        let mut v = rng.gen_index(n - 1);
        if v >= u {
            v += 1;
        }
        let (a, b) = if g.directed || u < v { (u, v) } else { (v, u) };
        if g.has_edge(a, b) {
            continue;
        }
        let pair = (a as u32, b as u32);
        if seen_neg.insert(pair) {
            sampled.push(DyadRecord {
                u: pair.0,
                v: pair.1,
                is_edge: false,
            })?;
        }
    }

    // Complete the random sample without favoring the first remaining rows.
    if seen_neg.len() < target_neg_samples {
        let mut remaining = total_dyads - g.pos_edges.len() - seen_neg.len();
        let mut step = 0_usize;
        'outer: for u in 0..n {
            let v_start = if g.directed { 0 } else { u + 1 };
            for v in v_start..n {
                if (step & 4095) == 0 {
                    ws.check_cancelled()?;
                }
                step += 1;
                if u == v || g.has_edge(u, v) {
                    continue;
                }
                let pair = (u as u32, v as u32);
                if seen_neg.contains(&pair) {
                    continue;
                }
                let pick = rng.gen_index(remaining) < target_neg_samples - seen_neg.len();
                remaining -= 1;
                if pick {
                    seen_neg.insert(pair);
                    sampled.push(DyadRecord {
                        u: pair.0,
                        v: pair.1,
                        is_edge: false,
                    })?;
                    if seen_neg.len() >= target_neg_samples {
                        break 'outer;
                    }
                }
            }
        }
    }

    Ok(sampled)
}
