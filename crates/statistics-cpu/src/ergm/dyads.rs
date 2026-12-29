use super::observation::SimpleErgmGraph;
use super::rng::FastRng;
use ahash::AHashSet;

#[derive(Clone, Copy)]
pub(super) struct DyadRecord {
    pub(super) u: u32,
    pub(super) v: u32,
    pub(super) is_edge: bool,
}

pub(super) fn enumerate_or_sample_dyads(
    g: &SimpleErgmGraph,
    use_full_dyads: bool,
    target_neg_samples: usize,
    seed: u64,
) -> Vec<DyadRecord> {
    let n = g.num_nodes;
    let total_dyads = g.total_dyads() as usize;

    if use_full_dyads {
        let mut all = Vec::with_capacity(total_dyads);
        if g.directed {
            for u in 0..n {
                for v in 0..n {
                    if u == v {
                        continue;
                    }
                    all.push(DyadRecord {
                        u: u as u32,
                        v: v as u32,
                        is_edge: g.has_edge(u, v),
                    });
                }
            }
        } else {
            for u in 0..n {
                for v in (u + 1)..n {
                    all.push(DyadRecord {
                        u: u as u32,
                        v: v as u32,
                        is_edge: g.has_edge(u, v),
                    });
                }
            }
        }
        return all;
    }

    let mut sampled = Vec::with_capacity(g.pos_edges.len() + target_neg_samples);
    for &(u, v) in &g.pos_edges {
        sampled.push(DyadRecord {
            u,
            v,
            is_edge: true,
        });
    }

    // Sample `target_neg_samples` distinct non-edges uniformly without replacement
    let mut seen_neg = AHashSet::with_capacity(target_neg_samples);
    let mut rng = FastRng::from_seed(seed, 0xCC01);
    let max_trials = target_neg_samples.saturating_mul(24).max(4096);
    let mut trials = 0_usize;

    while seen_neg.len() < target_neg_samples && trials < max_trials {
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
            });
        }
    }

    // Complete the random sample without favoring the first remaining rows.
    // Each unseen non-edge has the same conditional inclusion probability.
    if seen_neg.len() < target_neg_samples {
        let mut remaining = total_dyads - g.pos_edges.len() - seen_neg.len();
        'outer: for u in 0..n {
            let v_start = if g.directed { 0 } else { u + 1 };
            for v in v_start..n {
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
                    });
                    if seen_neg.len() >= target_neg_samples {
                        break 'outer;
                    }
                }
            }
        }
    }

    sampled
}
