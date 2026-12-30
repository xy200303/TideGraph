use super::observation::{SimpleErgmGraph, sorted_intersect_count};
use super::rng::FastRng;
use super::terms::PreparedTerm;
use tg_core::{Error, Result, Workspace, WorkspaceBuffer, workspace::WorkspaceRows};

pub(super) struct DynamicErgmGraph {
    pub(super) num_nodes: usize,
    pub(super) directed: bool,
    pub(super) out_nbrs: WorkspaceRows,
    pub(super) in_nbrs: WorkspaceRows,
    /// Active canonical edges (`u < v` if undirected, `u != v` if directed) for $O(1)$ random edge draw.
    pub(super) active_edges: WorkspaceBuffer<(u32, u32)>,
}

impl DynamicErgmGraph {
    fn empty(
        ws: &Workspace,
        num_nodes: usize,
        directed: bool,
        initial_edge_cap: usize,
    ) -> Result<Self> {
        ws.check_cancelled()?;
        let entries = if directed {
            initial_edge_cap
        } else {
            initial_edge_cap
                .checked_mul(2)
                .ok_or_else(|| Error::InvalidArgument("ERGM edge count overflow".into()))?
        };
        let out_nbrs = ws.adjacency_rows(num_nodes, entries)?;
        let in_nbrs = if directed {
            ws.adjacency_rows(num_nodes, entries)?
        } else {
            ws.adjacency_rows(0, 0)?
        };
        let active_edges = ws.with_capacity(initial_edge_cap)?;
        Ok(Self {
            num_nodes,
            directed,
            out_nbrs,
            in_nbrs,
            active_edges,
        })
    }

    pub(super) fn from_simple(ws: &Workspace, g: &SimpleErgmGraph) -> Result<Self> {
        let mut dyn_g = Self::empty(ws, g.num_nodes, g.directed, g.pos_edges.len())?;
        for u in 0..g.num_nodes {
            if (u & 4095) == 0 {
                ws.check_cancelled()?;
            }
            dyn_g.out_nbrs.extend(u, g.out_nbrs(u))?;
            if g.directed {
                dyn_g.in_nbrs.extend(u, g.in_nbrs(u))?;
            }
        }
        for (idx, &(u, v)) in g.pos_edges.iter().enumerate() {
            if (idx & 4095) == 0 {
                ws.check_cancelled()?;
            }
            dyn_g.active_edges.push((u, v))?;
        }
        Ok(dyn_g)
    }

    pub(super) fn from_bernoulli(
        ws: &Workspace,
        num_nodes: usize,
        directed: bool,
        density: f64,
        rng: &mut FastRng,
    ) -> Result<Self> {
        let p = density.clamp(0.0, 0.85);
        let total = if directed {
            num_nodes * (num_nodes - 1)
        } else {
            num_nodes * (num_nodes - 1) / 2
        };
        let target_m = if p <= 0.0 {
            0
        } else {
            ((total as f64) * p).round() as usize
        };
        let mut dyn_g = Self::empty(ws, num_nodes, directed, target_m)?;
        if p <= 0.0 {
            return Ok(dyn_g);
        }
        if p < 0.25 && total > 512 {
            let mut tries = 0_usize;
            while dyn_g.active_edges.len() < target_m && tries < target_m * 4 {
                if (tries & 4095) == 0 {
                    ws.check_cancelled()?;
                }
                tries += 1;
                let u = rng.gen_index(num_nodes);
                let mut v = rng.gen_index(num_nodes - 1);
                if v >= u {
                    v += 1;
                }
                let (a, b) = if directed || u < v { (u, v) } else { (v, u) };
                if !dyn_g.has_canonical_edge(a as u32, b as u32) {
                    dyn_g.insert_canonical_edge(a as u32, b as u32)?;
                }
            }
        } else {
            let mut step = 0_usize;
            for u in 0..num_nodes {
                let v_start = if directed { 0 } else { u + 1 };
                for v in v_start..num_nodes {
                    if (step & 4095) == 0 {
                        ws.check_cancelled()?;
                    }
                    step += 1;
                    if u != v && rng.next_f64() < p {
                        dyn_g.insert_canonical_edge(u as u32, v as u32)?;
                    }
                }
            }
        }
        Ok(dyn_g)
    }

    #[inline]
    pub(super) fn total_dyads(&self) -> usize {
        if self.directed {
            self.num_nodes * (self.num_nodes - 1)
        } else {
            self.num_nodes * (self.num_nodes - 1) / 2
        }
    }

    #[inline]
    fn has_dir_edge(&self, u: usize, v: usize) -> bool {
        self.out_nbrs[u].binary_search(&(v as u32)).is_ok()
    }

    #[inline]
    fn has_canonical_edge(&self, u: u32, v: u32) -> bool {
        self.has_dir_edge(u as usize, v as usize)
    }

    /// Release excess per-chain edge capacity back to `Workspace` at draw/batch boundaries
    /// after dense burn-in transients settle to a sparser stationary regime.
    pub(super) fn shrink_excess_at_boundary(&mut self) -> Result<()> {
        let live = self.active_edges.len();
        if self.active_edges.capacity() > live.max(32).saturating_mul(4) {
            self.active_edges.shrink_to_fit()?;
        }
        self.out_nbrs.trim_spare()?;
        self.in_nbrs.trim_spare()
    }

    fn insert_canonical_edge(&mut self, u: u32, v: u32) -> Result<()> {
        let ui = u as usize;
        let vi = v as usize;
        let Err(forward) = self.out_nbrs[ui].binary_search(&v) else {
            return Ok(());
        };
        let reverse = if self.directed {
            &self.in_nbrs[vi]
        } else {
            &self.out_nbrs[vi]
        };
        let Err(backward) = reverse.binary_search(&u) else {
            return Err(Error::Internal("inconsistent ERGM adjacency".into()));
        };
        // No logical mutation until all three capacities have been acquired.
        self.active_edges.try_reserve(1)?;
        self.out_nbrs.prepare_insert(ui)?;
        if self.directed {
            self.in_nbrs.prepare_insert(vi)?;
        } else {
            self.out_nbrs.prepare_insert(vi)?;
        }
        self.active_edges.push((u, v))?;
        self.out_nbrs.insert_reserved(ui, forward, v)?;
        if self.directed {
            self.in_nbrs.insert_reserved(vi, backward, u)?;
        } else {
            self.out_nbrs.insert_reserved(vi, backward, u)?;
        }
        Ok(())
    }

    // TNT samples an active edge by position, so removal needs no additional hash index.
    fn remove_canonical_edge(&mut self, idx: usize) {
        let (u, v) = self.active_edges[idx];
        let last_idx = self.active_edges.len() - 1;
        if idx != last_idx {
            let moved = self.active_edges[last_idx];
            self.active_edges[idx] = moved;
        }
        self.active_edges.truncate(last_idx);

        let ui = u as usize;
        let vi = v as usize;
        if let Ok(pos) = self.out_nbrs[ui].binary_search(&v) {
            self.out_nbrs.remove(ui, pos);
        }
        if self.directed {
            if let Ok(pos) = self.in_nbrs[vi].binary_search(&u) {
                self.in_nbrs.remove(vi, pos);
            }
        } else if let Ok(pos) = self.out_nbrs[vi].binary_search(&u) {
            self.out_nbrs.remove(vi, pos);
        }
    }

    /// Evaluate full sufficient statistics $g(y)$ from scratch (used at chain start).
    pub(super) fn compute_full_stats(
        &self,
        ws: &Workspace,
        terms: &[PreparedTerm],
    ) -> Result<WorkspaceBuffer<f64>> {
        let n = self.num_nodes;
        ws.collect(terms.iter().map(|term| {
            match term {
                PreparedTerm::Edges => self.active_edges.len() as f64,
                PreparedTerm::Mutual => self
                    .active_edges
                    .iter()
                    .filter(|&&(u, v)| u < v && self.has_canonical_edge(v, u))
                    .count() as f64,
                PreparedTerm::TwoStar | PreparedTerm::OutStar2 => {
                    self.out_nbrs
                        .iter()
                        .map(|r| {
                            let d = r.len() as u64;
                            if d >= 2 { d * (d - 1) / 2 } else { 0 }
                        })
                        .sum::<u64>() as f64
                }
                PreparedTerm::InStar2 => self
                    .in_nbrs
                    .iter()
                    .map(|r| {
                        let d = r.len() as u64;
                        if d >= 2 { d * (d - 1) / 2 } else { 0 }
                    })
                    .sum::<u64>() as f64,
                PreparedTerm::TwoPath => {
                    let mutual_pairs = self
                        .active_edges
                        .iter()
                        .filter(|&&(u, v)| u < v && self.has_canonical_edge(v, u))
                        .count() as u64;
                    let prod: u64 = (0..n)
                        .map(|u| (self.in_nbrs[u].len() as u64) * (self.out_nbrs[u].len() as u64))
                        .sum();
                    prod.saturating_sub(2 * mutual_pairs) as f64
                }
                PreparedTerm::Triangles => {
                    if self.directed {
                        self.active_edges
                            .iter()
                            .map(|&(u, v)| {
                                sorted_intersect_count(
                                    &self.out_nbrs[u as usize],
                                    &self.in_nbrs[v as usize],
                                )
                            })
                            .sum::<usize>() as f64
                    } else {
                        (self
                            .active_edges
                            .iter()
                            .map(|&(u, v)| {
                                sorted_intersect_count(
                                    &self.out_nbrs[u as usize],
                                    &self.out_nbrs[v as usize],
                                )
                            })
                            .sum::<usize>()
                            / 3) as f64
                    }
                }
                PreparedTerm::CyclicTriads => {
                    (self
                        .active_edges
                        .iter()
                        .map(|&(u, v)| {
                            sorted_intersect_count(
                                &self.in_nbrs[u as usize],
                                &self.out_nbrs[v as usize],
                            )
                        })
                        .sum::<usize>()
                        / 3) as f64
                }
                PreparedTerm::Gwdegree(lut) => {
                    if self.directed {
                        (0..n)
                            .map(|u| {
                                lut.psi(self.out_nbrs[u].len()) + lut.psi(self.in_nbrs[u].len())
                            })
                            .sum()
                    } else {
                        (0..n).map(|u| lut.psi(self.out_nbrs[u].len())).sum()
                    }
                }
                PreparedTerm::Gwesp(lut) => self
                    .active_edges
                    .iter()
                    .map(|&(u, v)| {
                        let sp = if self.directed {
                            sorted_intersect_count(
                                &self.out_nbrs[u as usize],
                                &self.in_nbrs[v as usize],
                            )
                        } else {
                            sorted_intersect_count(
                                &self.out_nbrs[u as usize],
                                &self.out_nbrs[v as usize],
                            )
                        };
                        lut.psi(sp)
                    })
                    .sum(),
                PreparedTerm::NodeMatch(cats) => self
                    .active_edges
                    .iter()
                    .filter(|&&(u, v)| cats[u as usize] == cats[v as usize])
                    .count() as f64,
                PreparedTerm::NodeCov(vals) => self
                    .active_edges
                    .iter()
                    .map(|&(u, v)| vals[u as usize] + vals[v as usize])
                    .sum(),
                PreparedTerm::NodeOutCov(vals) => self
                    .active_edges
                    .iter()
                    .map(|&(u, _)| vals[u as usize])
                    .sum(),
                PreparedTerm::NodeInCov(vals) => self
                    .active_edges
                    .iter()
                    .map(|&(_, v)| vals[v as usize])
                    .sum(),
                PreparedTerm::AbsDiff(vals) => self
                    .active_edges
                    .iter()
                    .map(|&(u, v)| (vals[u as usize] - vals[v as usize]).abs())
                    .sum(),
            }
        }))
    }

    /// Exact change statistic $\Delta g(y)_{i,j} = g(y^+_{i,j}) - g(y^-_{i,j})$ on dynamic state.
    #[inline]
    pub(super) fn eval_change_stats(
        &self,
        terms: &[PreparedTerm],
        i: usize,
        j: usize,
        is_present: bool,
        out_x: &mut [f64],
    ) {
        let y_ij = usize::from(is_present);
        for (col, term) in terms.iter().enumerate() {
            out_x[col] = match term {
                PreparedTerm::Edges => 1.0,
                PreparedTerm::Mutual => {
                    if self.has_dir_edge(j, i) {
                        1.0
                    } else {
                        0.0
                    }
                }
                PreparedTerm::TwoStar => {
                    (self.out_nbrs[i].len().saturating_sub(y_ij)
                        + self.out_nbrs[j].len().saturating_sub(y_ij)) as f64
                }
                PreparedTerm::OutStar2 => self.out_nbrs[i].len().saturating_sub(y_ij) as f64,
                PreparedTerm::InStar2 => self.in_nbrs[j].len().saturating_sub(y_ij) as f64,
                PreparedTerm::TwoPath => {
                    let y_ji = usize::from(self.has_dir_edge(j, i));
                    (self.in_nbrs[i].len().saturating_sub(y_ji)
                        + self.out_nbrs[j].len().saturating_sub(y_ji)) as f64
                }
                PreparedTerm::Triangles => {
                    if self.directed {
                        let otp = sorted_intersect_count(&self.out_nbrs[i], &self.in_nbrs[j]);
                        let osp = sorted_intersect_count(&self.out_nbrs[i], &self.out_nbrs[j]);
                        let isp = sorted_intersect_count(&self.in_nbrs[i], &self.in_nbrs[j]);
                        (otp + osp + isp) as f64
                    } else {
                        sorted_intersect_count(&self.out_nbrs[i], &self.out_nbrs[j]) as f64
                    }
                }
                PreparedTerm::CyclicTriads => {
                    sorted_intersect_count(&self.in_nbrs[i], &self.out_nbrs[j]) as f64
                }
                PreparedTerm::Gwdegree(lut) => {
                    if self.directed {
                        lut.pow(self.out_nbrs[i].len().saturating_sub(y_ij))
                            + lut.pow(self.in_nbrs[j].len().saturating_sub(y_ij))
                    } else {
                        lut.pow(self.out_nbrs[i].len().saturating_sub(y_ij))
                            + lut.pow(self.out_nbrs[j].len().saturating_sub(y_ij))
                    }
                }
                PreparedTerm::Gwesp(lut) => {
                    if !self.directed {
                        let a = &self.out_nbrs[i];
                        let b = &self.out_nbrs[j];
                        let mut pi = 0_usize;
                        let mut pj = 0_usize;
                        let mut k_ij = 0_usize;
                        let mut partner_delta = 0.0_f64;
                        while pi < a.len() && pj < b.len() {
                            let vi = a[pi];
                            let vj = b[pj];
                            if vi == vj {
                                k_ij += 1;
                                let w = vi as usize;
                                let s_iw = sorted_intersect_count(a, &self.out_nbrs[w])
                                    .saturating_sub(y_ij);
                                let s_jw = sorted_intersect_count(b, &self.out_nbrs[w])
                                    .saturating_sub(y_ij);
                                partner_delta += lut.pow(s_iw) + lut.pow(s_jw);
                                pi += 1;
                                pj += 1;
                            } else if vi < vj {
                                pi += 1;
                            } else {
                                pj += 1;
                            }
                        }
                        lut.psi(k_ij) + partner_delta
                    } else {
                        let k_otp = sorted_intersect_count(&self.out_nbrs[i], &self.in_nbrs[j]);
                        let mut delta = lut.psi(k_otp);

                        let oi = &self.out_nbrs[i];
                        let oj = &self.out_nbrs[j];
                        let mut pi = 0_usize;
                        let mut pj = 0_usize;
                        while pi < oi.len() && pj < oj.len() {
                            if oi[pi] == oj[pj] {
                                let k = oi[pi] as usize;
                                let s_ik = sorted_intersect_count(oi, &self.in_nbrs[k])
                                    .saturating_sub(y_ij);
                                delta += lut.pow(s_ik);
                                pi += 1;
                                pj += 1;
                            } else if oi[pi] < oj[pj] {
                                pi += 1;
                            } else {
                                pj += 1;
                            }
                        }

                        let ii = &self.in_nbrs[i];
                        let ij = &self.in_nbrs[j];
                        let mut qi = 0_usize;
                        let mut qj = 0_usize;
                        while qi < ii.len() && qj < ij.len() {
                            if ii[qi] == ij[qj] {
                                let k = ii[qi] as usize;
                                let s_kj = sorted_intersect_count(&self.out_nbrs[k], ij)
                                    .saturating_sub(y_ij);
                                delta += lut.pow(s_kj);
                                qi += 1;
                                qj += 1;
                            } else if ii[qi] < ij[qj] {
                                qi += 1;
                            } else {
                                qj += 1;
                            }
                        }
                        delta
                    }
                }
                PreparedTerm::NodeMatch(cats) => {
                    if cats[i] == cats[j] {
                        1.0
                    } else {
                        0.0
                    }
                }
                PreparedTerm::NodeCov(vals) => vals[i] + vals[j],
                PreparedTerm::NodeOutCov(vals) => vals[i],
                PreparedTerm::NodeInCov(vals) => vals[j],
                PreparedTerm::AbsDiff(vals) => (vals[i] - vals[j]).abs(),
            };
        }
    }

    /// Pick one absent canonical dyad uniformly from all $D - m$ non-edges.
    fn pick_uniform_non_edge(&self, rng: &mut FastRng) -> (u32, u32) {
        let d_total = self.total_dyads();
        let m = self.active_edges.len();
        let n = self.num_nodes;
        if m * 4 <= d_total * 3 {
            loop {
                let u = rng.gen_index(n);
                let mut v = rng.gen_index(n - 1);
                if v >= u {
                    v += 1;
                }
                let (a, b) = if self.directed || u < v {
                    (u as u32, v as u32)
                } else {
                    (v as u32, u as u32)
                };
                if !self.has_canonical_edge(a, b) {
                    return (a, b);
                }
            }
        } else {
            let target_k = rng.gen_index(d_total - m);
            let mut seen = 0_usize;
            for u in 0..n {
                let v_start = if self.directed { 0 } else { u + 1 };
                for v in v_start..n {
                    if u == v {
                        continue;
                    }
                    let (a, b) = (u as u32, v as u32);
                    if !self.has_canonical_edge(a, b) {
                        if seen == target_k {
                            return (a, b);
                        }
                        seen += 1;
                    }
                }
            }
            (0, 1)
        }
    }

    /// Execute `steps` exact detailed-balance Tie-No-Tie (`TNT`) Metropolis-Hastings proposals,
    /// maintaining `cur_stats` incrementally in $O(p)$ per accepted toggle and checking cancellation
    /// periodically without per-step budget lock contention.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_tnt_steps(
        &mut self,
        ws: &Workspace,
        terms: &[PreparedTerm],
        theta: &[f64],
        steps: usize,
        cur_stats: &mut [f64],
        scratch_x: &mut [f64],
        rng: &mut FastRng,
    ) -> Result<()> {
        ws.check_cancelled()?;
        let d_total = self.total_dyads();
        if d_total == 0 {
            return Ok(());
        }
        let p = theta.len();
        let p_add_prob = |m: usize| -> f64 {
            if m == 0 {
                1.0
            } else if m >= d_total {
                0.0
            } else {
                0.5
            }
        };

        for step in 0..steps {
            if (step & 1023) == 0 {
                ws.check_cancelled()?;
            }
            let m = self.active_edges.len();
            let p_add = p_add_prob(m);
            let propose_add = if p_add >= 1.0 {
                true
            } else if p_add <= 0.0 {
                false
            } else {
                rng.next_f64() < p_add
            };

            if propose_add {
                let (u, v) = self.pick_uniform_non_edge(rng);
                self.eval_change_stats(terms, u as usize, v as usize, false, scratch_x);
                let mut dot = 0.0_f64;
                for k in 0..p {
                    dot += theta[k] * scratch_x[k];
                }
                let p_del_rev = 1.0 - p_add_prob(m + 1);
                let hastings = (p_del_rev * ((d_total - m) as f64)) / (p_add * ((m + 1) as f64));
                let log_acc = dot + hastings.ln();
                if log_acc >= 0.0 || rng.next_f64().ln() < log_acc {
                    self.insert_canonical_edge(u, v)?;
                    for k in 0..p {
                        cur_stats[k] += scratch_x[k];
                    }
                }
            } else {
                let pick_idx = rng.gen_index(m);
                let (u, v) = self.active_edges[pick_idx];
                self.eval_change_stats(terms, u as usize, v as usize, true, scratch_x);
                let mut dot = 0.0_f64;
                for k in 0..p {
                    dot += theta[k] * scratch_x[k];
                }
                let p_del = 1.0 - p_add;
                let p_add_rev = p_add_prob(m - 1);
                let hastings = (p_add_rev * (m as f64)) / (p_del * ((d_total - m + 1) as f64));
                let log_acc = -dot + hastings.ln();
                if log_acc >= 0.0 || rng.next_f64().ln() < log_acc {
                    self.remove_canonical_edge(pick_idx);
                    for k in 0..p {
                        cur_stats[k] -= scratch_x[k];
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
