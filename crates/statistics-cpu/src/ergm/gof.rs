use super::linear::sigmoid_stable;
use super::observation::{SimpleErgmGraph, sorted_intersect_count};
use super::rng::FastRng;
use super::state::DynamicErgmGraph;
use super::terms::prepare_terms;
use rayon::prelude::*;
use tg_core::{CsrGraph, Error, Result, Workspace, WorkspaceBuffer};
use tg_statistics::{ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmTerm};

struct GofBfsScratch {
    bfs_dist: WorkspaceBuffer<u32>,
    bfs_queue: WorkspaceBuffer<u32>,
}

impl GofBfsScratch {
    fn new(ws: &Workspace, num_nodes: usize) -> Result<Self> {
        Ok(Self {
            bfs_dist: ws.alloc_filled::<u32>(num_nodes, u32::MAX)?,
            bfs_queue: ws.with_capacity::<u32>(num_nodes)?,
        })
    }
}

#[derive(Clone, Copy)]
struct GofLayout {
    p: usize,
    deg_offset: usize,
    deg_len: usize,
    in_deg_offset: usize,
    in_deg_len: usize,
    esp_offset: usize,
    esp_len: usize,
    dist_offset: usize,
    dist_len: usize,
    stride: usize,
}

impl GofLayout {
    fn new(
        p: usize,
        directed: bool,
        max_deg: usize,
        max_esp: usize,
        has_dist: bool,
        max_dist: usize,
    ) -> Self {
        let deg_offset = p;
        let deg_len = max_deg + 1;
        let in_deg_offset = deg_offset + deg_len;
        let in_deg_len = if directed { max_deg + 1 } else { 0 };
        let esp_offset = in_deg_offset + in_deg_len;
        let esp_len = max_esp + 1;
        let dist_offset = esp_offset + esp_len;
        let dist_len = if has_dist { max_dist + 1 } else { 0 };
        let stride = dist_offset + dist_len;
        Self {
            p,
            deg_offset,
            deg_len,
            in_deg_offset,
            in_deg_len,
            esp_offset,
            esp_len,
            dist_offset,
            dist_len,
            stride,
        }
    }
}

struct GofHistSpec<'a> {
    max_deg: usize,
    max_esp: usize,
    max_dist: usize,
    pivots: &'a [u32],
    dist_scale: f64,
    layout: GofLayout,
}

fn eval_gof_snapshot_into(
    ws: &Workspace,
    dyn_g: &DynamicErgmGraph,
    model_stats: &[f64],
    spec: &GofHistSpec<'_>,
    scratch: &mut GofBfsScratch,
    out_row: &mut [f64],
) -> Result<()> {
    ws.check_cancelled()?;
    out_row.fill(0.0);
    let n = dyn_g.num_nodes;
    let layout = spec.layout;
    out_row[..layout.p].copy_from_slice(model_stats);

    let deg_slice = &mut out_row[layout.deg_offset..layout.deg_offset + layout.deg_len];
    for u in 0..n {
        deg_slice[dyn_g.out_nbrs[u].len().min(spec.max_deg)] += 1.0;
    }

    if dyn_g.directed {
        let in_slice = &mut out_row[layout.in_deg_offset..layout.in_deg_offset + layout.in_deg_len];
        for u in 0..n {
            in_slice[dyn_g.in_nbrs[u].len().min(spec.max_deg)] += 1.0;
        }
    }

    let esp_slice = &mut out_row[layout.esp_offset..layout.esp_offset + layout.esp_len];
    for &(u, v) in dyn_g.active_edges.iter() {
        let sp = if dyn_g.directed {
            sorted_intersect_count(&dyn_g.out_nbrs[u as usize], &dyn_g.in_nbrs[v as usize])
        } else {
            sorted_intersect_count(&dyn_g.out_nbrs[u as usize], &dyn_g.out_nbrs[v as usize])
        };
        esp_slice[sp.min(spec.max_esp)] += 1.0;
    }

    if !spec.pivots.is_empty() {
        let mut raw_counts = ws.alloc_filled(spec.max_dist + 1, 0_u64)?;
        for (p_idx, &src_u32) in spec.pivots.iter().enumerate() {
            if (p_idx & 15) == 0 {
                ws.check_cancelled()?;
            }
            let src = src_u32 as usize;
            scratch.bfs_dist[src] = 0;
            scratch.bfs_queue.clear();
            scratch.bfs_queue.push(src_u32)?;
            let mut head = 0_usize;
            while head < scratch.bfs_queue.len() {
                let u = scratch.bfs_queue[head] as usize;
                head += 1;
                let next_d = scratch.bfs_dist[u] + 1;
                for &v_u32 in &dyn_g.out_nbrs[u] {
                    let v = v_u32 as usize;
                    if scratch.bfs_dist[v] == u32::MAX {
                        scratch.bfs_dist[v] = next_d;
                        scratch.bfs_queue.push(v_u32)?;
                        let slot = ((next_d as usize) - 1).min(spec.max_dist - 1);
                        raw_counts[slot] += 1;
                    }
                }
            }
            let visited_targets = scratch.bfs_queue.len().saturating_sub(1);
            let unreach_from_src = (n - 1).saturating_sub(visited_targets);
            raw_counts[spec.max_dist] += unreach_from_src as u64;
            for &visited_u in scratch.bfs_queue.iter() {
                scratch.bfs_dist[visited_u as usize] = u32::MAX;
            }
        }
        let dist_slice = &mut out_row[layout.dist_offset..layout.dist_offset + layout.dist_len];
        for (dst, c) in dist_slice.iter_mut().zip(raw_counts.iter().copied()) {
            *dst = (c as f64) * spec.dist_scale;
        }
    }

    Ok(())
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

#[allow(clippy::too_many_arguments)]
fn append_trimmed_hist_bins(
    out_bins: &mut WorkspaceBuffer<ErgmGofBin>,
    category: &str,
    prefix: &str,
    cap: usize,
    obs_hist: &[f64],
    sim_rows: &[f64],
    nsim: usize,
    stride: usize,
    offset: usize,
    col_buf: &mut [f64],
) -> Result<()> {
    let mut highest_active = 0_usize;
    for k in 0..=cap {
        let any_sim = (0..nsim).any(|i| sim_rows[i * stride + offset + k] > 0.0);
        if obs_hist[k] > 0.0 || any_sim {
            highest_active = k;
        }
    }
    let last_bin = if highest_active >= cap {
        cap
    } else {
        (highest_active + 1).min(cap - 1)
    };
    for k in 0..=last_bin {
        for i in 0..nsim {
            col_buf[i] = sim_rows[i * stride + offset + k];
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
            &mut col_buf[..nsim],
        ))?;
    }
    Ok(())
}

/// Evaluate ERGM Goodness-of-Fit diagnostics (`ergm_gof`, Hunter-Goodreau-Handcock 2008) by
/// comparing observed network structure against `opts.nsim` parallel Tie-No-Tie (`TNT`) MCMC
/// simulated networks across model terms, degree distribution, edgewise shared partners (`ESP`),
/// and geodesic shortest-path distances.
pub fn compute_ergm_gof_cpu(
    graph: &CsrGraph,
    ws: &Workspace,
    opts: &ErgmGofOpts,
) -> Result<ErgmGofResult> {
    ws.check_cancelled()?;
    opts.validate_shape(graph.num_nodes, graph.directed)?;

    let (prepared, needs_gwesp) = prepare_terms(
        ws,
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let n = graph.num_nodes;
    let simple = SimpleErgmGraph::from_csr(graph, ws, needs_gwesp)?;
    let total_dyads = simple.total_dyads();
    let obs_model_stats = simple.observed_stats(ws, &prepared)?;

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

    let pivots = if !opts.include_distance {
        ws.buffer::<u32>()?
    } else {
        let target_k = if opts.distance_pivots > 0 {
            opts.distance_pivots.min(n)
        } else if n <= 512 {
            n
        } else {
            128.min(n)
        };
        let mut buf = ws.with_capacity::<u32>(target_k)?;
        if target_k == n {
            for u in 0..n as u32 {
                buf.push(u)?;
            }
        } else {
            for i in 0..target_k {
                buf.push(((i * n) / target_k) as u32)?;
            }
        }
        buf
    };
    let dist_scale = if pivots.is_empty() {
        0.0
    } else {
        (total_dyads as f64) / ((pivots.len() * (n - 1)) as f64)
    };

    let layout = GofLayout::new(
        prepared.len(),
        graph.directed,
        max_deg,
        max_esp,
        !pivots.is_empty(),
        max_dist,
    );
    let hist_spec = GofHistSpec {
        max_deg,
        max_esp,
        max_dist,
        pivots: pivots.as_slice(),
        dist_scale,
        layout,
    };

    let mut obs_row = ws.alloc_filled::<f64>(layout.stride, 0.0)?;
    {
        let dyn_obs = DynamicErgmGraph::from_simple(ws, &simple)?;
        let mut obs_scratch = GofBfsScratch::new(ws, n)?;
        eval_gof_snapshot_into(
            ws,
            &dyn_obs,
            &obs_model_stats,
            &hist_spec,
            &mut obs_scratch,
            obs_row.as_mut_slice(),
        )?;
    }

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

    let total_sim_elems = opts
        .nsim
        .checked_mul(layout.stride)
        .ok_or_else(|| Error::InvalidArgument("ERGM GOF snapshot buffer overflow".into()))?;
    let mut sim_rows = ws.alloc_filled::<f64>(total_sim_elems, 0.0)?;

    // Partition `sim_rows` into disjoint per-chain mutable slices of `my_count * layout.stride`.
    let mut chain_counts = ws.with_capacity(chains)?;
    for cid in 0..chains {
        chain_counts.push(base_per_chain + usize::from(cid < rem_chains))?;
    }

    let mut completed = ws.alloc_filled(chains, false)?;
    let mut wave_width = chains;
    while completed.iter().any(|&done| !done) {
        ws.check_cancelled()?;
        let mut pending = ws.with_capacity(chains)?;
        let mut rest = sim_rows.as_mut_slice();
        for (cid, &cnt) in chain_counts.iter().enumerate() {
            let elems = cnt * layout.stride;
            let (mine, tail) = rest.split_at_mut(elems);
            rest = tail;
            if !completed[cid] {
                pending.push((cid, cnt, mine))?;
            }
        }
        let batch_len = wave_width.min(pending.len());
        if batch_len == 0 {
            break;
        }

        let mut results = ws.parallel(pending[..batch_len].par_iter_mut().map(
            |(cid_ref, cnt_ref, chain_dst)| {
                let cid = *cid_ref;
                let my_count = *cnt_ref;
                let chain_dst: &mut [f64] = chain_dst;
                let run = (|| -> Result<()> {
                    ws.check_cancelled()?;
                    let mut rng =
                        FastRng::from_seed(opts.seed, 0x60F0_0001_u64.wrapping_add(cid as u64));
                    let mut dyn_g = if opts.start_from_observed || cid % 2 == 0 {
                        DynamicErgmGraph::from_simple(ws, &simple)?
                    } else {
                        DynamicErgmGraph::from_bernoulli(
                            ws,
                            n,
                            graph.directed,
                            init_density,
                            &mut rng,
                        )?
                    };
                    let mut cur_stats = dyn_g.compute_full_stats(ws, &prepared)?;
                    let mut scratch_x = ws.alloc_filled(prepared.len(), 0.0_f64)?;
                    let mut bfs_scratch = GofBfsScratch::new(ws, n)?;

                    dyn_g.run_tnt_steps(
                        ws,
                        &prepared,
                        &opts.theta,
                        eff_burn_in,
                        &mut cur_stats,
                        &mut scratch_x,
                        &mut rng,
                    )?;
                    dyn_g.shrink_excess_at_boundary()?;

                    for draw_idx in 0..my_count {
                        dyn_g.run_tnt_steps(
                            ws,
                            &prepared,
                            &opts.theta,
                            eff_interval,
                            &mut cur_stats,
                            &mut scratch_x,
                            &mut rng,
                        )?;
                        if (draw_idx & 15) == 15 {
                            dyn_g.shrink_excess_at_boundary()?;
                        }
                        let dst_row = &mut chain_dst
                            [draw_idx * layout.stride..(draw_idx + 1) * layout.stride];
                        eval_gof_snapshot_into(
                            ws,
                            &dyn_g,
                            &cur_stats,
                            &hist_spec,
                            &mut bfs_scratch,
                            dst_row,
                        )?;
                    }
                    Ok(())
                })();
                (cid, run)
            },
        ))?;

        let mut budget_err: Option<Error> = None;
        for (cid, res) in results.drain() {
            match res {
                Ok(()) => completed[cid] = true,
                Err(err @ Error::BudgetExceeded { .. }) => {
                    if budget_err.is_none() {
                        budget_err = Some(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        if let Some(err) = budget_err {
            if batch_len <= 1 {
                return Err(err);
            }
            wave_width = (batch_len / 2).max(1);
        }
    }

    ws.check_cancelled()?;
    let nsim = opts.nsim;
    let mut bins = ws.buffer()?;
    let mut col_buf = ws.alloc_filled::<f64>(nsim, 0.0)?;

    // 1. Model sufficient statistics
    let mut max_model_abs_t_ratio = 0.0_f64;
    for (k, term) in opts.terms.iter().enumerate() {
        for i in 0..nsim {
            col_buf[i] = sim_rows[i * layout.stride + k];
        }
        let b = summarize_gof_bin(
            "model",
            term.label(),
            k as u32,
            obs_row[k],
            col_buf.as_mut_slice(),
        );
        max_model_abs_t_ratio = max_model_abs_t_ratio.max(b.z_score.abs());
        bins.push(b)?;
    }

    // 2. Degree / Out-degree & In-degree distributions
    let obs_deg = &obs_row[layout.deg_offset..layout.deg_offset + layout.deg_len];
    if graph.directed {
        append_trimmed_hist_bins(
            &mut bins,
            "out_degree",
            "odeg",
            max_deg,
            obs_deg,
            sim_rows.as_slice(),
            nsim,
            layout.stride,
            layout.deg_offset,
            col_buf.as_mut_slice(),
        )?;
        let obs_in_deg = &obs_row[layout.in_deg_offset..layout.in_deg_offset + layout.in_deg_len];
        append_trimmed_hist_bins(
            &mut bins,
            "in_degree",
            "ideg",
            max_deg,
            obs_in_deg,
            sim_rows.as_slice(),
            nsim,
            layout.stride,
            layout.in_deg_offset,
            col_buf.as_mut_slice(),
        )?;
    } else {
        append_trimmed_hist_bins(
            &mut bins,
            "degree",
            "deg",
            max_deg,
            obs_deg,
            sim_rows.as_slice(),
            nsim,
            layout.stride,
            layout.deg_offset,
            col_buf.as_mut_slice(),
        )?;
    }

    // 3. Edgewise Shared Partners (ESP)
    let obs_esp = &obs_row[layout.esp_offset..layout.esp_offset + layout.esp_len];
    append_trimmed_hist_bins(
        &mut bins,
        "esp",
        "esp",
        max_esp,
        obs_esp,
        sim_rows.as_slice(),
        nsim,
        layout.stride,
        layout.esp_offset,
        col_buf.as_mut_slice(),
    )?;

    // 4. Geodesic shortest-path distances (`1..=max_dist` + `unreachable`)
    if !pivots.is_empty() {
        let obs_dist = &obs_row[layout.dist_offset..layout.dist_offset + layout.dist_len];
        let mut highest_dist_slot = 0_usize;
        for slot in 0..max_dist {
            let any_sim =
                (0..nsim).any(|i| sim_rows[i * layout.stride + layout.dist_offset + slot] > 0.0);
            if obs_dist[slot] > 0.0 || any_sim {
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
            for i in 0..nsim {
                col_buf[i] = sim_rows[i * layout.stride + layout.dist_offset + slot];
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
                obs_dist[slot],
                col_buf.as_mut_slice(),
            ))?;
        }
        for i in 0..nsim {
            col_buf[i] = sim_rows[i * layout.stride + layout.dist_offset + max_dist];
        }
        bins.push(summarize_gof_bin(
            "distance",
            "unreachable".to_string(),
            u32::MAX,
            obs_dist[max_dist],
            col_buf.as_mut_slice(),
        ))?;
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
        nsim,
        burn_in: eff_burn_in,
        interval: eff_interval,
        num_nodes: n,
        num_edges: simple.pos_edges.len(),
        is_directed: graph.directed,
        is_approximate: true,
        precision_note: format!(
            "Multi-chain Tie-No-Tie MCMC Goodness-of-Fit ({chains} chains, {nsim} draws, {dist_note})"
        ),
        max_model_abs_t_ratio,
        min_p_value,
        pass_rate_05,
        bins: bins.into_column(),
    })
}
