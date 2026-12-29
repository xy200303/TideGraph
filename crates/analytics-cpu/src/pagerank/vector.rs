//! Personalized restart reuses the accumulator to encode seed multiplicity.
use super::{solve, uniform};
use tg_backend::{PageRankParams, PageRankWork, pagerank::RankRows};
use tg_core::{CancellationToken, Result};

pub(super) fn pagerank_flat_ooc_stream(
    rows: RankRows<'_>,
    params: PageRankParams,
    cancel: &CancellationToken,
    scores: &mut [f32],
    contributions: &mut [f64],
    seeds: Option<&[u32]>,
) -> Result<PageRankWork> {
    let nodes = scores.len();
    let Some(seeds) = seeds else {
        return solve(nodes, rows, params, cancel, scores, contributions, uniform);
    };
    apply_mass(contributions, seeds, 1.0);
    for (score, value) in scores.iter_mut().zip(contributions.iter_mut()) {
        *score = *value as f32;
        *value = 0.0;
    }
    solve(
        nodes,
        rows,
        params,
        cancel,
        scores,
        contributions,
        |mass, _, values| {
            apply_mass(values, seeds, mass);
            0.0
        },
    )
}

fn apply_mass(values: &mut [f64], seeds: &[u32], mass: f64) {
    let share = mass / seeds.len() as f64;
    for &seed in seeds {
        values[seed as usize] += share;
    }
}
