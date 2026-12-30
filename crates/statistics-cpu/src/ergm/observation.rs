use super::terms::PreparedTerm;
use rayon::prelude::*;
use tg_core::{CsrGraph, Result, Workspace, WorkspaceBuffer};

#[inline]
pub(super) fn sorted_intersect_count(a: &[u32], b: &[u32]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    if a[a.len() - 1] < b[0] || b[b.len() - 1] < a[0] {
        return 0;
    }
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut cnt = 0_usize;
    while i < a.len() && j < b.len() {
        let va = a[i];
        let vb = b[j];
        if va == vb {
            cnt += 1;
            i += 1;
            j += 1;
        } else if va < vb {
            i += 1;
        } else {
            j += 1;
        }
    }
    cnt
}

pub(super) struct SimpleErgmGraph {
    pub(super) num_nodes: usize,
    pub(super) directed: bool,
    /// Canonical observed edges: `(u < v)` if undirected, `(u != v)` if directed.
    pub(super) pos_edges: WorkspaceBuffer<(u32, u32)>,
    pub(super) out_indptr: WorkspaceBuffer<usize>,
    pub(super) out_indices: WorkspaceBuffer<u32>,
    pub(super) in_indptr: WorkspaceBuffer<usize>,
    pub(super) in_indices: WorkspaceBuffer<u32>,
    /// Precomputed shared-partner count per `out_indices` slot (`|N(u) ∩ N(v)|` or `|out(u) ∩ in(v)|`).
    pub(super) out_sp: WorkspaceBuffer<u32>,
    /// Precomputed OTP shared-partner count per `in_indices` slot for directed `GWESP`.
    pub(super) in_sp: WorkspaceBuffer<u32>,
}

fn dedup_sorted_pairs(slice: &mut [(u32, u32)]) -> usize {
    if slice.is_empty() {
        return 0;
    }
    let mut write = 1_usize;
    for read in 1..slice.len() {
        if slice[read] != slice[write - 1] {
            slice[write] = slice[read];
            write += 1;
        }
    }
    write
}

impl SimpleErgmGraph {
    pub(super) fn from_csr(
        graph: &CsrGraph,
        ws: &Workspace,
        precompute_gwesp: bool,
    ) -> Result<Self> {
        ws.check_cancelled()?;
        let n = graph.num_nodes;
        let directed = graph.directed;
        let mult = if directed { 1_usize } else { 2_usize };
        let mut raw_slots = 0_usize;
        for u in 0..n {
            if (u & 4095) == 0 {
                ws.check_cancelled()?;
            }
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let u32_u = u as u32;
            for pos in s..e {
                let v = graph.indices[pos];
                if (v as usize) < n && u32_u != v {
                    raw_slots = raw_slots.saturating_add(mult);
                }
            }
        }

        let mut dir_pairs = ws.with_capacity::<(u32, u32)>(raw_slots)?;
        for u in 0..n {
            if (u & 4095) == 0 {
                ws.check_cancelled()?;
            }
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let u32_u = u as u32;
            for pos in s..e {
                let v = graph.indices[pos];
                if (v as usize) >= n || u32_u == v {
                    continue;
                }
                dir_pairs.push((u32_u, v))?;
                if !directed {
                    dir_pairs.push((v, u32_u))?;
                }
            }
        }

        dir_pairs.as_mut_slice().par_sort_unstable();
        ws.check_cancelled()?;
        let unique_len = dedup_sorted_pairs(dir_pairs.as_mut_slice());
        dir_pairs.truncate(unique_len);
        dir_pairs.shrink_to_fit()?;

        let mut out_indptr = ws.alloc_filled::<usize>(n + 1, 0)?;
        let mut out_indices = ws.with_capacity::<u32>(unique_len)?;
        let pos_cap = if directed { unique_len } else { unique_len / 2 };
        let mut pos_edges = ws.with_capacity::<(u32, u32)>(pos_cap)?;

        for (idx, &(u, v)) in dir_pairs.iter().enumerate() {
            if (idx & 16383) == 0 {
                ws.check_cancelled()?;
            }
            out_indptr[u as usize + 1] += 1;
            out_indices.push(v)?;
            if directed || u < v {
                pos_edges.push((u, v))?;
            }
        }
        for u in 0..n {
            out_indptr[u + 1] += out_indptr[u];
        }

        let (in_indptr, in_indices) = if directed {
            let mut in_counts = ws.alloc_filled::<usize>(n + 1, 0)?;
            for &(_, v) in dir_pairs.iter() {
                in_counts[v as usize + 1] += 1;
            }
            for u in 0..n {
                in_counts[u + 1] += in_counts[u];
            }
            let mut cursor = ws.with_capacity::<usize>(n)?;
            cursor.extend_from_slice(&in_counts[..n])?;
            let mut in_idx = ws.alloc_filled::<u32>(unique_len, 0)?;
            for (idx, &(u, v)) in dir_pairs.iter().enumerate() {
                if (idx & 16383) == 0 {
                    ws.check_cancelled()?;
                }
                let slot = cursor[v as usize];
                in_idx[slot] = u;
                cursor[v as usize] = slot + 1;
            }
            drop(cursor);
            (in_counts, in_idx)
        } else {
            (ws.buffer::<usize>()?, ws.buffer::<u32>()?)
        };

        // Release temporary sorted pair list before allocating GWESP tables or solver design buffers.
        drop(dir_pairs);

        let mut g = Self {
            num_nodes: n,
            directed,
            pos_edges,
            out_indptr,
            out_indices,
            in_indptr,
            in_indices,
            out_sp: ws.buffer::<u32>()?,
            in_sp: ws.buffer::<u32>()?,
        };

        if precompute_gwesp {
            let m_slots = g.out_indices.len();
            let mut out_sp = ws.alloc_filled::<u32>(m_slots, 0)?;
            out_sp
                .as_mut_slice()
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(slot, dst)| -> Result<()> {
                    if (slot & 4095) == 0 {
                        ws.check_cancelled()?;
                    }
                    let u = match g.out_indptr.binary_search(&slot) {
                        Ok(mut idx) => {
                            while idx + 1 < g.out_indptr.len() && g.out_indptr[idx + 1] == slot {
                                idx += 1;
                            }
                            idx
                        }
                        Err(idx) => idx - 1,
                    };
                    let v = g.out_indices[slot] as usize;
                    let cnt = if g.directed {
                        sorted_intersect_count(g.out_nbrs(u), g.in_nbrs(v))
                    } else {
                        sorted_intersect_count(g.out_nbrs(u), g.out_nbrs(v))
                    };
                    *dst = cnt as u32;
                    Ok(())
                })?;

            let in_sp = if g.directed {
                let mut isp = ws.alloc_filled::<u32>(m_slots, 0)?;
                for u in 0..n {
                    if (u & 4095) == 0 {
                        ws.check_cancelled()?;
                    }
                    for pos in g.out_indptr[u]..g.out_indptr[u + 1] {
                        let v = g.out_indices[pos] as usize;
                        let sp = out_sp[pos];
                        let in_slice = g.in_nbrs(v);
                        if let Ok(rel) = in_slice.binary_search(&(u as u32)) {
                            isp[g.in_indptr[v] + rel] = sp;
                        }
                    }
                }
                isp
            } else {
                ws.buffer::<u32>()?
            };

            g.out_sp = out_sp;
            g.in_sp = in_sp;
        }

        Ok(g)
    }

    #[inline]
    pub(super) fn total_dyads(&self) -> u64 {
        let n = self.num_nodes as u64;
        if self.directed {
            n * (n - 1)
        } else {
            n * (n - 1) / 2
        }
    }

    #[inline]
    pub(super) fn out_nbrs(&self, u: usize) -> &[u32] {
        &self.out_indices[self.out_indptr[u]..self.out_indptr[u + 1]]
    }

    #[inline]
    pub(super) fn in_nbrs(&self, u: usize) -> &[u32] {
        if self.directed {
            &self.in_indices[self.in_indptr[u]..self.in_indptr[u + 1]]
        } else {
            self.out_nbrs(u)
        }
    }

    #[inline]
    pub(super) fn has_edge(&self, u: usize, v: usize) -> bool {
        self.out_nbrs(u).binary_search(&(v as u32)).is_ok()
    }

    /// Evaluate exact observed sufficient statistics $g(y_{\text{obs}}) \in \mathbb{R}^p$.
    pub(super) fn observed_stats(
        &self,
        ws: &Workspace,
        terms: &[PreparedTerm],
    ) -> Result<WorkspaceBuffer<f64>> {
        let n = self.num_nodes;
        let mut out = ws.with_capacity(terms.len())?;
        for term in terms {
            ws.check_cancelled()?;
            let val = match term {
                PreparedTerm::Edges => self.pos_edges.len() as f64,
                PreparedTerm::Mutual => {
                    let mut cnt = 0_u64;
                    for &(u, v) in self.pos_edges.iter() {
                        if u < v && self.has_edge(v as usize, u as usize) {
                            cnt += 1;
                        }
                    }
                    cnt as f64
                }
                PreparedTerm::TwoStar | PreparedTerm::OutStar2 => {
                    let mut sum = 0_u64;
                    for u in 0..n {
                        let d = self.out_nbrs(u).len() as u64;
                        if d >= 2 {
                            sum += d * (d - 1) / 2;
                        }
                    }
                    sum as f64
                }
                PreparedTerm::InStar2 => {
                    let mut sum = 0_u64;
                    for u in 0..n {
                        let d = self.in_nbrs(u).len() as u64;
                        if d >= 2 {
                            sum += d * (d - 1) / 2;
                        }
                    }
                    sum as f64
                }
                PreparedTerm::TwoPath => {
                    let mut mutual_pairs = 0_u64;
                    for &(u, v) in self.pos_edges.iter() {
                        if u < v && self.has_edge(v as usize, u as usize) {
                            mutual_pairs += 1;
                        }
                    }
                    let mut prod = 0_u64;
                    for u in 0..n {
                        prod += (self.in_nbrs(u).len() as u64) * (self.out_nbrs(u).len() as u64);
                    }
                    (prod.saturating_sub(2 * mutual_pairs)) as f64
                }
                PreparedTerm::Triangles => {
                    if self.directed {
                        let total = self
                            .pos_edges
                            .as_slice()
                            .par_iter()
                            .enumerate()
                            .try_fold(
                                || 0_usize,
                                |acc, (idx, &(u, v))| -> Result<usize> {
                                    if (idx & 4095) == 0 {
                                        ws.check_cancelled()?;
                                    }
                                    Ok(acc
                                        + sorted_intersect_count(
                                            self.out_nbrs(u as usize),
                                            self.in_nbrs(v as usize),
                                        ))
                                },
                            )
                            .try_reduce(|| 0_usize, |a, b| Ok(a + b))?;
                        total as f64
                    } else {
                        let sum3 = self
                            .pos_edges
                            .as_slice()
                            .par_iter()
                            .enumerate()
                            .try_fold(
                                || 0_usize,
                                |acc, (idx, &(u, v))| -> Result<usize> {
                                    if (idx & 4095) == 0 {
                                        ws.check_cancelled()?;
                                    }
                                    Ok(acc
                                        + sorted_intersect_count(
                                            self.out_nbrs(u as usize),
                                            self.out_nbrs(v as usize),
                                        ))
                                },
                            )
                            .try_reduce(|| 0_usize, |a, b| Ok(a + b))?;
                        (sum3 / 3) as f64
                    }
                }
                PreparedTerm::CyclicTriads => {
                    let sum3 = self
                        .pos_edges
                        .as_slice()
                        .par_iter()
                        .enumerate()
                        .try_fold(
                            || 0_usize,
                            |acc, (idx, &(u, v))| -> Result<usize> {
                                if (idx & 4095) == 0 {
                                    ws.check_cancelled()?;
                                }
                                Ok(acc
                                    + sorted_intersect_count(
                                        self.in_nbrs(u as usize),
                                        self.out_nbrs(v as usize),
                                    ))
                            },
                        )
                        .try_reduce(|| 0_usize, |a, b| Ok(a + b))?;
                    (sum3 / 3) as f64
                }
                PreparedTerm::Gwdegree(lut) => {
                    let mut acc = 0.0_f64;
                    if self.directed {
                        for u in 0..n {
                            acc += lut.psi(self.out_nbrs(u).len());
                            acc += lut.psi(self.in_nbrs(u).len());
                        }
                    } else {
                        for u in 0..n {
                            acc += lut.psi(self.out_nbrs(u).len());
                        }
                    }
                    acc
                }
                PreparedTerm::Gwesp(lut) => self
                    .out_sp
                    .iter()
                    .map(|&sp| {
                        let val = lut.psi(sp as usize);
                        if self.directed { val } else { 0.5 * val }
                    })
                    .sum::<f64>(),
                PreparedTerm::NodeMatch(cats) => self
                    .pos_edges
                    .iter()
                    .filter(|&&(u, v)| cats[u as usize] == cats[v as usize])
                    .count() as f64,
                PreparedTerm::NodeCov(vals) => self
                    .pos_edges
                    .iter()
                    .map(|&(u, v)| vals[u as usize] + vals[v as usize])
                    .sum(),
                PreparedTerm::NodeOutCov(vals) => {
                    self.pos_edges.iter().map(|&(u, _)| vals[u as usize]).sum()
                }
                PreparedTerm::NodeInCov(vals) => {
                    self.pos_edges.iter().map(|&(_, v)| vals[v as usize]).sum()
                }
                PreparedTerm::AbsDiff(vals) => self
                    .pos_edges
                    .iter()
                    .map(|&(u, v)| (vals[u as usize] - vals[v as usize]).abs())
                    .sum(),
            };
            out.push(val)?;
        }
        Ok(out)
    }

    /// Zero-allocation exact change statistic $\Delta g(y)_{i,j} = g(y^+_{i,j}) - g(y^-_{i,j})$.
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
        let y_ij_u32 = u32::from(is_present);

        for (col, term) in terms.iter().enumerate() {
            out_x[col] = match term {
                PreparedTerm::Edges => 1.0,
                PreparedTerm::Mutual => {
                    if self.has_edge(j, i) {
                        1.0
                    } else {
                        0.0
                    }
                }
                PreparedTerm::TwoStar => {
                    let di = self.out_nbrs(i).len().saturating_sub(y_ij);
                    let dj = self.out_nbrs(j).len().saturating_sub(y_ij);
                    (di + dj) as f64
                }
                PreparedTerm::OutStar2 => self.out_nbrs(i).len().saturating_sub(y_ij) as f64,
                PreparedTerm::InStar2 => self.in_nbrs(j).len().saturating_sub(y_ij) as f64,
                PreparedTerm::TwoPath => {
                    let y_ji = usize::from(self.has_edge(j, i));
                    (self.in_nbrs(i).len().saturating_sub(y_ji)
                        + self.out_nbrs(j).len().saturating_sub(y_ji)) as f64
                }
                PreparedTerm::Triangles => {
                    if self.directed {
                        let otp = sorted_intersect_count(self.out_nbrs(i), self.in_nbrs(j));
                        let osp = sorted_intersect_count(self.out_nbrs(i), self.out_nbrs(j));
                        let isp = sorted_intersect_count(self.in_nbrs(i), self.in_nbrs(j));
                        (otp + osp + isp) as f64
                    } else {
                        sorted_intersect_count(self.out_nbrs(i), self.out_nbrs(j)) as f64
                    }
                }
                PreparedTerm::CyclicTriads => {
                    sorted_intersect_count(self.in_nbrs(i), self.out_nbrs(j)) as f64
                }
                PreparedTerm::Gwdegree(lut) => {
                    if self.directed {
                        let dout_i = self.out_nbrs(i).len().saturating_sub(y_ij);
                        let din_j = self.in_nbrs(j).len().saturating_sub(y_ij);
                        lut.pow(dout_i) + lut.pow(din_j)
                    } else {
                        let di = self.out_nbrs(i).len().saturating_sub(y_ij);
                        let dj = self.out_nbrs(j).len().saturating_sub(y_ij);
                        lut.pow(di) + lut.pow(dj)
                    }
                }
                PreparedTerm::Gwesp(lut) => {
                    if !self.directed {
                        let mut pi = self.out_indptr[i];
                        let ei = self.out_indptr[i + 1];
                        let mut pj = self.out_indptr[j];
                        let ej = self.out_indptr[j + 1];
                        let mut k_ij = 0_usize;
                        let mut partner_delta = 0.0_f64;
                        while pi < ei && pj < ej {
                            let vi = self.out_indices[pi];
                            let vj = self.out_indices[pj];
                            if vi == vj {
                                k_ij += 1;
                                let s_iw = self.out_sp[pi].saturating_sub(y_ij_u32) as usize;
                                let s_jw = self.out_sp[pj].saturating_sub(y_ij_u32) as usize;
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
                        let k_otp = sorted_intersect_count(self.out_nbrs(i), self.in_nbrs(j));
                        let mut delta = lut.psi(k_otp);

                        let mut pi = self.out_indptr[i];
                        let ei = self.out_indptr[i + 1];
                        let mut pj = self.out_indptr[j];
                        let ej = self.out_indptr[j + 1];
                        while pi < ei && pj < ej {
                            let vi = self.out_indices[pi];
                            let vj = self.out_indices[pj];
                            if vi == vj {
                                let s_ik = self.out_sp[pi].saturating_sub(y_ij_u32) as usize;
                                delta += lut.pow(s_ik);
                                pi += 1;
                                pj += 1;
                            } else if vi < vj {
                                pi += 1;
                            } else {
                                pj += 1;
                            }
                        }

                        let mut qi = self.in_indptr[i];
                        let fi = self.in_indptr[i + 1];
                        let mut qj = self.in_indptr[j];
                        let fj = self.in_indptr[j + 1];
                        while qi < fi && qj < fj {
                            let ui = self.in_indices[qi];
                            let uj = self.in_indices[qj];
                            if ui == uj {
                                let s_kj = self.in_sp[qj].saturating_sub(y_ij_u32) as usize;
                                delta += lut.pow(s_kj);
                                qi += 1;
                                qj += 1;
                            } else if ui < uj {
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
}
