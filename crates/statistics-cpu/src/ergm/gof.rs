use super::linear::sigmoid_stable;
use super::observation::{SimpleErgmGraph, sorted_intersect_count};
use super::rng::FastRng;
use super::state::DynamicErgmGraph;
use super::terms::prepare_terms;
use rayon::prelude::*;
use tg_core::{CsrGraph, Error, Result};
use tg_statistics::{ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmTerm};

struct GofSnapshot {
    model_stats: Vec<f64>,
    deg_or_out: Vec<f64>,
    in_deg: Vec<f64>,
    esp: Vec<f64>,
    dist: Vec<f64>,
}

struct GofBfsScratch {
    bfs_dist: Vec<u32>,
    bfs_queue: Vec<u32>,
}

impl GofBfsScratch {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            bfs_dist: vec![u32::MAX; num_nodes],
            bfs_queue: Vec::with_capacity(num_nodes),
        }
    }
}

struct GofHistSpec<'a> {
    max_deg: usize,
    max_esp: usize,
    max_dist: usize,
    pivots: &'a [u32],
    dist_scale: f64,
}

fn eval_gof_snapshot(
    dyn_g: &DynamicErgmGraph,
    model_stats: &[f64],
    spec: &GofHistSpec<'_>,
    scratch: &mut GofBfsScratch,
) -> GofSnapshot {
    let n = dyn_g.num_nodes;
    let mut deg_or_out = vec![0.0_f64; spec.max_deg + 1];
    for u in 0..n {
        deg_or_out[dyn_g.out_nbrs[u].len().min(spec.max_deg)] += 1.0;
    }

    let mut in_deg = if dyn_g.directed {
        let mut h = vec![0.0_f64; spec.max_deg + 1];
        for u in 0..n {
            h[dyn_g.in_nbrs[u].len().min(spec.max_deg)] += 1.0;
        }
        h
    } else {
        Vec::new()
    };
    let _ = &mut in_deg;

    let mut esp = vec![0.0_f64; spec.max_esp + 1];
    for &(u, v) in &dyn_g.active_edges {
        let sp = if dyn_g.directed {
            sorted_intersect_count(&dyn_g.out_nbrs[u as usize], &dyn_g.in_nbrs[v as usize])
        } else {
            sorted_intersect_count(&dyn_g.out_nbrs[u as usize], &dyn_g.out_nbrs[v as usize])
        };
        esp[sp.min(spec.max_esp)] += 1.0;
    }

    let dist = if spec.pivots.is_empty() {
        Vec::new()
    } else {
        let mut raw_counts = vec![0_u64; spec.max_dist + 1];
        for &src_u32 in spec.pivots {
            let src = src_u32 as usize;
            scratch.bfs_dist[src] = 0;
            scratch.bfs_queue.clear();
            scratch.bfs_queue.push(src_u32);
            let mut head = 0_usize;
            while head < scratch.bfs_queue.len() {
                let u = scratch.bfs_queue[head] as usize;
                head += 1;
                let next_d = scratch.bfs_dist[u] + 1;
                for &v_u32 in &dyn_g.out_nbrs[u] {
                    let v = v_u32 as usize;
                    if scratch.bfs_dist[v] == u32::MAX {
                        scratch.bfs_dist[v] = next_d;
                        scratch.bfs_queue.push(v_u32);
                        let slot = ((next_d as usize) - 1).min(spec.max_dist - 1);
                        raw_counts[slot] += 1;
                    }
                }
            }
            let visited_targets = scratch.bfs_queue.len().saturating_sub(1);
            let unreach_from_src = (n - 1).saturating_sub(visited_targets);
            raw_counts[spec.max_dist] += unreach_from_src as u64;
            for &visited_u in &scratch.bfs_queue {
                scratch.bfs_dist[visited_u as usize] = u32::MAX;
            }
        }
        raw_counts
            .into_iter()
            .map(|c| (c as f64) * spec.dist_scale)
            .collect()
    };

    GofSnapshot {
        model_stats: model_stats.to_vec(),
        deg_or_out,
        in_deg,
        esp,
        dist,
    }
}

#[inline]
fn quantile_sorted_f64(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize_gof_bin(
    category: &str,
    label: String,
    bin_index: u32,
    observed: f64,
    draws: &mut [f64],
) -> ErgmGofBin {
    let s_cnt = draws.len().max(1);
    let s_f = s_cnt as f64;
    let sim_mean = draws.iter().sum::<f64>() / s_f;
    let var = draws
        .iter()
        .map(|&v| {
            let d = v - sim_mean;
            d * d
        })
        .sum::<f64>()
        / ((s_cnt.saturating_sub(1)).max(1) as f64);
    let sim_sd = var.max(0.0).sqrt();

    let le_cnt = draws.iter().filter(|&&v| v <= observed + 1e-12).count() as f64;
    let ge_cnt = draws.iter().filter(|&&v| v + 1e-12 >= observed).count() as f64;
    let p_value = (2.0 * (le_cnt / s_f).min(ge_cnt / s_f)).clamp(0.0, 1.0);

    draws.sort_by(|a, b| a.total_cmp(b));
    let sim_min = draws[0];
    let sim_max = draws[s_cnt - 1];
    let sim_q025 = quantile_sorted_f64(draws, 0.025);
    let sim_median = quantile_sorted_f64(draws, 0.50);
    let sim_q975 = quantile_sorted_f64(draws, 0.975);

    let diff = sim_mean - observed;
    let z_score = if diff.abs() <= 1e-12 {
        0.0
    } else if sim_sd > 1e-12 {
        diff / sim_sd
    } else if diff > 0.0 {
        100.0
    } else {
        -100.0
    };

    ErgmGofBin {
        category: category.to_string(),
        label,
        bin_index,
        observed,
        sim_mean,
        sim_sd,
        sim_min,
        sim_q025,
        sim_median,
        sim_q975,
        sim_max,
        z_score,
        p_value,
    }
}

fn append_trimmed_hist_bins<F>(
    out_bins: &mut Vec<ErgmGofBin>,
    category: &str,
    prefix: &str,
    cap: usize,
    obs_hist: &[f64],
    sim_snaps: &[GofSnapshot],
    extract: F,
) where
    F: Fn(&GofSnapshot) -> &[f64],
{
    let mut highest_active = 0_usize;
    for k in 0..=cap {
        let any_sim = sim_snaps.iter().any(|s| extract(s)[k] > 0.0);
        if obs_hist[k] > 0.0 || any_sim {
            highest_active = k;
        }
    }
    let last_bin = if highest_active >= cap {
        cap
    } else {
        (highest_active + 1).min(cap - 1)
    };
    let mut col_buf = vec![0.0_f64; sim_snaps.len()];
    for k in 0..=last_bin {
        for (i, snap) in sim_snaps.iter().enumerate() {
            col_buf[i] = extract(snap)[k];
        }
        let label = if k == cap {
            format!("{prefix}>={cap}")
        } else {
            format!("{prefix}={k}")
        };
        out_bins.push(summarize_gof_bin(
            category,
            label,
            k as u32,
            obs_hist[k],
            &mut col_buf,
        ));
    }
}

/// Evaluate ERGM Goodness-of-Fit diagnostics (`ergm_gof`, Hunter-Goodreau-Handcock 2008) by
/// comparing observed network structure against `opts.nsim` parallel Tie-No-Tie (`TNT`) MCMC
/// simulated networks across model terms, degree distribution, edgewise shared partners (`ESP`),
/// and geodesic shortest-path distances.
pub fn compute_ergm_gof_cpu(graph: &CsrGraph, opts: &ErgmGofOpts) -> Result<ErgmGofResult> {
    if opts.theta.len() != opts.terms.len() {
        return Err(Error::InvalidArgument(format!(
            "ergm_gof theta length ({}) must match terms length ({})",
            opts.theta.len(),
            opts.terms.len()
        )));
    }
    if opts.theta.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "ergm_gof theta must not contain NaN or Inf".into(),
        ));
    }
    if opts.nsim < 2 {
        return Err(Error::InvalidArgument(format!(
            "ergm_gof requires nsim >= 2 (got {})",
            opts.nsim
        )));
    }

    let (prepared, needs_gwesp) = prepare_terms(
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let n = graph.num_nodes;
    let simple = SimpleErgmGraph::from_csr(graph, needs_gwesp);
    let total_dyads = simple.total_dyads();
    let obs_model_stats = simple.observed_stats(&prepared);

    let max_deg = opts
        .max_degree_bin
        .clamp(1, 256)
        .min(n.saturating_sub(1).max(1));
    let max_esp = opts
        .max_esp_bin
        .clamp(1, 256)
        .min(n.saturating_sub(2).max(1));
    let max_dist = opts
        .max_distance_bin
        .clamp(1, 128)
        .min(n.saturating_sub(1).max(1));

    let pivots: Vec<u32> = if !opts.include_distance {
        Vec::new()
    } else {
        let target_k = if opts.distance_pivots > 0 {
            opts.distance_pivots.min(n)
        } else if n <= 512 {
            n
        } else {
            128.min(n)
        };
        if target_k == n {
            (0..n as u32).collect()
        } else {
            (0..target_k).map(|i| ((i * n) / target_k) as u32).collect()
        }
    };
    let dist_scale = if pivots.is_empty() {
        0.0
    } else {
        (total_dyads as f64) / ((pivots.len() * (n - 1)) as f64)
    };

    let hist_spec = GofHistSpec {
        max_deg,
        max_esp,
        max_dist,
        pivots: &pivots,
        dist_scale,
    };

    let dyn_obs = DynamicErgmGraph::from_simple(&simple);
    let mut obs_scratch = GofBfsScratch::new(n);
    let obs_snap = eval_gof_snapshot(&dyn_obs, &obs_model_stats, &hist_spec, &mut obs_scratch);

    let chains = opts.mcmc_chains.clamp(1, 32).min(opts.nsim);
    let base_per_chain = opts.nsim / chains;
    let rem_chains = opts.nsim % chains;
    let eff_interval = opts.interval.max(n);
    let eff_burn_in = opts.burn_in.max((total_dyads as usize).min(25_000));
    let init_density = opts
        .terms
        .iter()
        .position(|t| matches!(t, ErgmTerm::Edges))
        .map(|idx| sigmoid_stable(opts.theta[idx]).clamp(0.001, 0.5))
        .unwrap_or_else(|| {
            ((simple.pos_edges.len() as f64) / (total_dyads.max(1) as f64)).clamp(0.005, 0.5)
        });

    let chain_snaps: Vec<Vec<GofSnapshot>> = (0..chains)
        .into_par_iter()
        .map(|cid| {
            let my_count = base_per_chain + usize::from(cid < rem_chains);
            let mut rng = FastRng::from_seed(opts.seed, 0x60F0_0001_u64.wrapping_add(cid as u64));
            let mut dyn_g = if opts.start_from_observed || cid % 2 == 0 {
                DynamicErgmGraph::from_simple(&simple)
            } else {
                DynamicErgmGraph::from_bernoulli(n, graph.directed, init_density, &mut rng)
            };
            let mut cur_stats = dyn_g.compute_full_stats(&prepared);
            let mut scratch_x = vec![0.0_f64; prepared.len()];
            let mut bfs_scratch = GofBfsScratch::new(n);

            dyn_g.run_tnt_steps(
                &prepared,
                &opts.theta,
                eff_burn_in,
                &mut cur_stats,
                &mut scratch_x,
                &mut rng,
            );

            let mut out = Vec::with_capacity(my_count);
            for _ in 0..my_count {
                dyn_g.run_tnt_steps(
                    &prepared,
                    &opts.theta,
                    eff_interval,
                    &mut cur_stats,
                    &mut scratch_x,
                    &mut rng,
                );
                out.push(eval_gof_snapshot(
                    &dyn_g,
                    &cur_stats,
                    &hist_spec,
                    &mut bfs_scratch,
                ));
            }
            out
        })
        .collect();

    let mut sim_snaps = Vec::with_capacity(opts.nsim);
    for batch in chain_snaps {
        sim_snaps.extend(batch);
    }

    let mut bins = Vec::new();
    let mut col_buf = vec![0.0_f64; sim_snaps.len()];

    // 1. Model sufficient statistics
    let mut max_model_abs_t_ratio = 0.0_f64;
    for (k, term) in opts.terms.iter().enumerate() {
        for (i, snap) in sim_snaps.iter().enumerate() {
            col_buf[i] = snap.model_stats[k];
        }
        let b = summarize_gof_bin(
            "model",
            term.label(),
            k as u32,
            obs_snap.model_stats[k],
            &mut col_buf,
        );
        max_model_abs_t_ratio = max_model_abs_t_ratio.max(b.z_score.abs());
        bins.push(b);
    }

    // 2. Degree / Out-degree & In-degree distributions
    if graph.directed {
        append_trimmed_hist_bins(
            &mut bins,
            "out_degree",
            "odeg",
            max_deg,
            &obs_snap.deg_or_out,
            &sim_snaps,
            |s| &s.deg_or_out,
        );
        append_trimmed_hist_bins(
            &mut bins,
            "in_degree",
            "ideg",
            max_deg,
            &obs_snap.in_deg,
            &sim_snaps,
            |s| &s.in_deg,
        );
    } else {
        append_trimmed_hist_bins(
            &mut bins,
            "degree",
            "deg",
            max_deg,
            &obs_snap.deg_or_out,
            &sim_snaps,
            |s| &s.deg_or_out,
        );
    }

    // 3. Edgewise Shared Partners (ESP)
    append_trimmed_hist_bins(
        &mut bins,
        "esp",
        "esp",
        max_esp,
        &obs_snap.esp,
        &sim_snaps,
        |s| &s.esp,
    );

    // 4. Geodesic shortest-path distances (`1..=max_dist` + `unreachable`)
    if !pivots.is_empty() {
        let mut highest_dist_slot = 0_usize;
        for slot in 0..max_dist {
            let any_sim = sim_snaps.iter().any(|s| s.dist[slot] > 0.0);
            if obs_snap.dist[slot] > 0.0 || any_sim {
                highest_dist_slot = slot;
            }
        }
        let last_slot = if highest_dist_slot + 1 >= max_dist {
            max_dist - 1
        } else {
            (highest_dist_slot + 1).min(max_dist - 1)
        };
        for slot in 0..=last_slot {
            let d_val = slot + 1;
            for (i, snap) in sim_snaps.iter().enumerate() {
                col_buf[i] = snap.dist[slot];
            }
            let label = if d_val == max_dist && highest_dist_slot + 1 >= max_dist {
                format!("dist>={max_dist}")
            } else {
                format!("dist={d_val}")
            };
            bins.push(summarize_gof_bin(
                "distance",
                label,
                d_val as u32,
                obs_snap.dist[slot],
                &mut col_buf,
            ));
        }
        for (i, snap) in sim_snaps.iter().enumerate() {
            col_buf[i] = snap.dist[max_dist];
        }
        bins.push(summarize_gof_bin(
            "distance",
            "unreachable".to_string(),
            u32::MAX,
            obs_snap.dist[max_dist],
            &mut col_buf,
        ));
    }

    let mut aux_total = 0_usize;
    let mut aux_pass = 0_usize;
    let mut min_p_value = 1.0_f64;
    for b in &bins {
        if b.category != "model" {
            aux_total += 1;
            if b.p_value >= 0.05 {
                aux_pass += 1;
            }
            min_p_value = min_p_value.min(b.p_value);
        }
    }
    let pass_rate_05 = if aux_total > 0 {
        (aux_pass as f64) / (aux_total as f64)
    } else {
        1.0
    };

    let dist_note = if pivots.is_empty() {
        "distance skipped".to_string()
    } else if pivots.len() == n {
        format!("exact all-{n}-source geodesic BFS")
    } else {
        format!("stratified {}-pivot unbiased geodesic BFS", pivots.len())
    };

    Ok(ErgmGofResult {
        nsim: sim_snaps.len(),
        burn_in: eff_burn_in,
        interval: eff_interval,
        num_nodes: n,
        num_edges: simple.pos_edges.len(),
        is_directed: graph.directed,
        is_approximate: true,
        precision_note: format!(
            "Multi-chain Tie-No-Tie MCMC Goodness-of-Fit ({} chains, {} draws, {dist_note})",
            chains,
            sim_snaps.len()
        ),
        max_model_abs_t_ratio,
        min_p_value,
        pass_rate_05,
        bins,
    })
}
