//! Native 64B-CSR Exponential Random Graph Model (`ERGM`) parameter estimation (`ergm_fit`)
//! and Tie-No-Tie (`TNT`) Markov chain graph simulation (`ergm_simulate`).
//!
//! Estimators implemented:
//! 1. **Exact Full-Dyad MPLE (`"exact_mple"`)**: Parallel sorted-CSR change-statistic evaluation
//!    over all $D = N(N-1)/2$ (undirected) or $N(N-1)$ (directed) dyads with `f64` damped
//!    Newton-Raphson / IRLS optimization.
//! 2. **Raftery Horvitz-Thompson Case-Control Sampled MPLE (`"sampled_mple"`)**: Retains 100% of
//!    observed edges $|E|$ (weight $1$) and uniformly samples $M = m |E|$ non-edges with exact
//!    inverse-probability Horvitz-Thompson weight $N_0 / M$ and Huber-White sandwich covariance,
//!    scaling in $O(|E| \cdot \bar{d})$ linear time to million-node networks with zero misspecification bias.
//! 3. **Parallel Multi-Chain Tie-No-Tie (`TNT`) MCMC-MLE (`"mcmc_mle"`)**: Warm-starts from MPLE,
//!    runs parallel detailed-balance TNT Metropolis-Hastings chains with Hummel-Hunter-Handcock
//!    partial-stepping Geyer-Thompson updates, and reports MCMC Fisher covariance, convergence
//!    $t$-ratios, degeneracy warnings, and path-sampled bridge log-likelihood.

use ahash::{AHashMap, AHashSet};
use rayon::prelude::*;
use tg_backend::{
    ErgmFitOpts, ErgmFitResult, ErgmGofBin, ErgmGofOpts, ErgmGofResult, ErgmMethod,
    ErgmSimulateOpts, ErgmTerm, ErgmTermEstimate,
};
use tg_core::{CsrGraph, Error, Result};

const FULL_MPLE_AUTO_MAX_DYADS: u64 = 500_000;
const CACHE_DYAD_MATRIX_MAX_ROWS: usize = 2_000_000;
const POW_LUT_LEN: usize = 512;

// ============================================================================
// DETERMINISTIC SPLITMIX64 / XOSHIRO PRNG & NORMAL P-VALUE HELPERS
// ============================================================================

#[derive(Clone, Copy)]
struct FastRng {
    s0: u64,
    s1: u64,
}

impl FastRng {
    fn from_seed(seed: u64, stream: u64) -> Self {
        let mut sm = seed
            .wrapping_add(stream.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0xD1B5_4A32_D192_ED03);
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut s0 = next_sm();
        let s1 = next_sm();
        if s0 == 0 && s1 == 0 {
            s0 = 1;
        }
        Self { s0, s1 }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let s0 = self.s0;
        let mut s1 = self.s1;
        let res = s0.wrapping_add(s1).rotate_left(17).wrapping_add(s0);
        s1 ^= s0;
        self.s0 = s0.rotate_left(49) ^ s1 ^ (s1 << 21);
        self.s1 = s1.rotate_left(28);
        res
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    fn gen_index(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            ((self.next_u64() as u128 * upper as u128) >> 64) as usize
        }
    }

    #[inline]
    fn next_exp1(&mut self) -> f64 {
        let u = self.next_f64().clamp(1e-15, 1.0 - 1e-15);
        -u.ln()
    }
}

/// High-accuracy complementary error function $\text{erfc}(x)$ (`x >= 0`, max rel error `< 1.5e-7`,
/// machine-accurate tail scaling) for two-sided Wald normal $p$-values.
#[inline]
fn erfc_nonneg(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() { 1.0 } else { 0.0 };
    }
    if x <= 0.0 {
        return 1.0;
    }
    // Karagiannidis-Lioumpas / Abramowitz-Stegun 7.1.26 rational Chebyshev approximation
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (poly * (-x * x).exp()).clamp(0.0, 1.0)
}

#[inline]
fn two_sided_normal_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 1.0;
    }
    erfc_nonneg(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
}

#[inline]
fn sigmoid_stable(eta: f64) -> f64 {
    if eta >= 0.0 {
        let z = (-eta).exp();
        1.0 / (1.0 + z)
    } else {
        let z = eta.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn softplus_stable(eta: f64) -> f64 {
    if eta > 32.0 {
        eta
    } else if eta < -32.0 {
        eta.exp()
    } else {
        eta.max(0.0) + (1.0 + (-eta.abs()).exp()).ln()
    }
}

// ============================================================================
// PREPARED ERGM TERMS & PRECOMPUTED GEOMETRIC DECAY TABLES
// ============================================================================

struct DecayLut {
    exp_decay: f64,
    base_q: f64, // 1 - exp(-decay)
    pows: Box<[f64; POW_LUT_LEN]>,
}

impl DecayLut {
    fn new(decay: f64) -> Self {
        let exp_decay = decay.exp();
        let base_q = if decay == 0.0 {
            0.0
        } else {
            1.0 - (-decay).exp()
        };
        let mut pows = Box::new([0.0_f64; POW_LUT_LEN]);
        pows[0] = 1.0;
        for k in 1..POW_LUT_LEN {
            pows[k] = if base_q == 0.0 {
                0.0
            } else {
                pows[k - 1] * base_q
            };
        }
        Self {
            exp_decay,
            base_q,
            pows,
        }
    }

    #[inline]
    fn pow(&self, k: usize) -> f64 {
        if k < POW_LUT_LEN {
            self.pows[k]
        } else if self.base_q == 0.0 {
            0.0
        } else {
            self.base_q.powi(k.min(i32::MAX as usize) as i32)
        }
    }

    /// $\psi(k; \alpha) = e^\alpha [1 - (1 - e^{-\alpha})^k]$ for $k \ge 1$, and $0.0$ for $k == 0$.
    #[inline]
    fn psi(&self, k: usize) -> f64 {
        if k == 0 {
            0.0
        } else {
            self.exp_decay * (1.0 - self.pow(k))
        }
    }
}

enum PreparedTerm {
    Edges,
    Mutual,
    TwoStar,
    OutStar2,
    InStar2,
    TwoPath,
    Triangles,
    CyclicTriads,
    Gwdegree(DecayLut),
    Gwesp(DecayLut),
    NodeMatch(Vec<u32>),
    NodeCov(Vec<f64>),
    NodeOutCov(Vec<f64>),
    NodeInCov(Vec<f64>),
    AbsDiff(Vec<f64>),
}

fn prepare_terms(
    terms: &[ErgmTerm],
    num_nodes: usize,
    directed: bool,
    graph_node_types: Option<&[u16]>,
) -> Result<(Vec<PreparedTerm>, bool)> {
    if num_nodes < 2 {
        return Err(Error::InvalidArgument(
            "ergm requires a graph with num_nodes >= 2".into(),
        ));
    }
    if terms.is_empty() {
        return Err(Error::InvalidArgument(
            "ergm terms list must contain at least one ErgmTerm".into(),
        ));
    }
    if terms.len() > 64 {
        return Err(Error::InvalidArgument(format!(
            "ergm supports at most 64 terms (got {})",
            terms.len()
        )));
    }

    let mut out = Vec::with_capacity(terms.len());
    let mut needs_gwesp = false;

    for term in terms {
        match term {
            ErgmTerm::Edges => out.push(PreparedTerm::Edges),
            ErgmTerm::Mutual => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'mutual' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::Mutual);
            }
            ErgmTerm::TwoStar => {
                if directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'two_star' is for undirected graphs; use 'ostar2', 'istar2', or 'twopath' on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::TwoStar);
            }
            ErgmTerm::OutStar2 => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'ostar2' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::OutStar2);
            }
            ErgmTerm::InStar2 => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'istar2' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::InStar2);
            }
            ErgmTerm::TwoPath => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'twopath' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::TwoPath);
            }
            ErgmTerm::Triangles => out.push(PreparedTerm::Triangles),
            ErgmTerm::CyclicTriads => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'ctriad' is only valid on directed graphs".into(),
                    ));
                }
                out.push(PreparedTerm::CyclicTriads);
            }
            ErgmTerm::Gwdegree { decay } => {
                if !decay.is_finite() || *decay < 0.0 || *decay > 20.0 {
                    return Err(Error::InvalidArgument(format!(
                        "gwdegree decay ({decay}) must be finite and in [0.0, 20.0]"
                    )));
                }
                out.push(PreparedTerm::Gwdegree(DecayLut::new(*decay)));
            }
            ErgmTerm::Gwesp { decay } => {
                if !decay.is_finite() || *decay < 0.0 || *decay > 20.0 {
                    return Err(Error::InvalidArgument(format!(
                        "gwesp decay ({decay}) must be finite and in [0.0, 20.0]"
                    )));
                }
                needs_gwesp = true;
                out.push(PreparedTerm::Gwesp(DecayLut::new(*decay)));
            }
            ErgmTerm::NodeMatch { values, .. } => {
                let cats: Vec<u32> = if let Some(v) = values {
                    if v.len() != num_nodes {
                        return Err(Error::InvalidArgument(format!(
                            "nodematch values length ({}) must equal num_nodes ({num_nodes})",
                            v.len()
                        )));
                    }
                    v.clone()
                } else if let Some(nt) = graph_node_types {
                    if nt.len() != num_nodes {
                        return Err(Error::InvalidArgument(format!(
                            "graph.node_types length ({}) does not match num_nodes ({num_nodes})",
                            nt.len()
                        )));
                    }
                    nt.iter().map(|&t| t as u32).collect()
                } else {
                    return Err(Error::InvalidArgument(
                        "nodematch term requires either explicit `values` or populated `graph.node_types`".into(),
                    ));
                };
                out.push(PreparedTerm::NodeMatch(cats));
            }
            ErgmTerm::NodeCov { values, .. } => {
                validate_f64_cov("nodecov", values, num_nodes)?;
                out.push(PreparedTerm::NodeCov(values.clone()));
            }
            ErgmTerm::NodeOutCov { values, .. } => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'nodeocov' is only valid on directed graphs (use 'nodecov' on undirected graphs)".into(),
                    ));
                }
                validate_f64_cov("nodeocov", values, num_nodes)?;
                out.push(PreparedTerm::NodeOutCov(values.clone()));
            }
            ErgmTerm::NodeInCov { values, .. } => {
                if !directed {
                    return Err(Error::InvalidArgument(
                        "ERGM term 'nodeicov' is only valid on directed graphs (use 'nodecov' on undirected graphs)".into(),
                    ));
                }
                validate_f64_cov("nodeicov", values, num_nodes)?;
                out.push(PreparedTerm::NodeInCov(values.clone()));
            }
            ErgmTerm::AbsDiff { values, .. } => {
                validate_f64_cov("absdiff", values, num_nodes)?;
                out.push(PreparedTerm::AbsDiff(values.clone()));
            }
        }
    }
    Ok((out, needs_gwesp))
}

fn validate_f64_cov(label: &str, values: &[f64], num_nodes: usize) -> Result<()> {
    if values.len() != num_nodes {
        return Err(Error::InvalidArgument(format!(
            "{label} values length ({}) must equal num_nodes ({num_nodes})",
            values.len()
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(format!(
            "{label} values must not contain NaN or Inf"
        )));
    }
    Ok(())
}

// ============================================================================
// SORTED-CSR SIMPLE BINARY GRAPH VIEW FOR O(1)-OVERHEAD MPLE & OBSERVED STATS
// ============================================================================

#[inline]
fn sorted_intersect_count(a: &[u32], b: &[u32]) -> usize {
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

struct SimpleErgmGraph {
    num_nodes: usize,
    directed: bool,
    /// Canonical observed edges: `(u < v)` if undirected, `(u != v)` if directed.
    pos_edges: Vec<(u32, u32)>,
    out_indptr: Vec<usize>,
    out_indices: Vec<u32>,
    in_indptr: Vec<usize>,
    in_indices: Vec<u32>,
    /// Precomputed shared-partner count per `out_indices` slot (`|N(u) ∩ N(v)|` or `|out(u) ∩ in(v)|`).
    out_sp: Vec<u32>,
    /// Precomputed OTP shared-partner count per `in_indices` slot for directed `GWESP`.
    in_sp: Vec<u32>,
}

impl SimpleErgmGraph {
    fn from_csr(graph: &CsrGraph, precompute_gwesp: bool) -> Self {
        let n = graph.num_nodes;
        let directed = graph.directed;
        let mut dir_pairs: Vec<(u32, u32)> = Vec::with_capacity(graph.num_edges() * 2);

        for u in 0..n {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let u32_u = u as u32;
            for pos in s..e {
                let v = graph.indices[pos];
                if (v as usize) >= n || u32_u == v {
                    continue;
                }
                dir_pairs.push((u32_u, v));
                if !directed {
                    dir_pairs.push((v, u32_u));
                }
            }
        }

        dir_pairs.par_sort_unstable();
        dir_pairs.dedup();

        let mut out_indptr = vec![0_usize; n + 1];
        let mut out_indices = Vec::with_capacity(dir_pairs.len());
        let mut pos_edges = Vec::with_capacity(if directed {
            dir_pairs.len()
        } else {
            dir_pairs.len() / 2
        });

        for &(u, v) in &dir_pairs {
            out_indptr[u as usize + 1] += 1;
            out_indices.push(v);
            if directed || u < v {
                pos_edges.push((u, v));
            }
        }
        for u in 0..n {
            out_indptr[u + 1] += out_indptr[u];
        }

        let (in_indptr, in_indices) = if directed {
            let mut in_counts = vec![0_usize; n + 1];
            for &(_, v) in &dir_pairs {
                in_counts[v as usize + 1] += 1;
            }
            for u in 0..n {
                in_counts[u + 1] += in_counts[u];
            }
            let mut cursor = in_counts[..n].to_vec();
            let mut in_idx = vec![0_u32; dir_pairs.len()];
            for &(u, v) in &dir_pairs {
                let slot = cursor[v as usize];
                in_idx[slot] = u;
                cursor[v as usize] = slot + 1;
            }
            // Because `dir_pairs` is sorted ascending by `u`, `in_idx` rows are already sorted ascending!
            (in_counts, in_idx)
        } else {
            (Vec::new(), Vec::new())
        };

        let mut g = Self {
            num_nodes: n,
            directed,
            pos_edges,
            out_indptr,
            out_indices,
            in_indptr,
            in_indices,
            out_sp: Vec::new(),
            in_sp: Vec::new(),
        };

        if precompute_gwesp {
            let m_slots = g.out_indices.len();
            let mut out_sp = vec![0_u32; m_slots];
            out_sp.par_iter_mut().enumerate().for_each(|(slot, dst)| {
                // Binary search row `u` owning `slot`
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
            });

            let in_sp = if g.directed {
                let mut isp = vec![0_u32; m_slots];
                for u in 0..n {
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
                Vec::new()
            };

            g.out_sp = out_sp;
            g.in_sp = in_sp;
        }

        g
    }

    #[inline]
    fn total_dyads(&self) -> u64 {
        let n = self.num_nodes as u64;
        if self.directed {
            n * (n - 1)
        } else {
            n * (n - 1) / 2
        }
    }

    #[inline]
    fn out_nbrs(&self, u: usize) -> &[u32] {
        &self.out_indices[self.out_indptr[u]..self.out_indptr[u + 1]]
    }

    #[inline]
    fn in_nbrs(&self, u: usize) -> &[u32] {
        if self.directed {
            &self.in_indices[self.in_indptr[u]..self.in_indptr[u + 1]]
        } else {
            self.out_nbrs(u)
        }
    }

    #[inline]
    fn has_edge(&self, u: usize, v: usize) -> bool {
        self.out_nbrs(u).binary_search(&(v as u32)).is_ok()
    }

    /// Evaluate exact observed sufficient statistics $g(y_{\text{obs}}) \in \mathbb{R}^p$.
    fn observed_stats(&self, terms: &[PreparedTerm]) -> Vec<f64> {
        let n = self.num_nodes;
        terms
            .iter()
            .map(|term| match term {
                PreparedTerm::Edges => self.pos_edges.len() as f64,
                PreparedTerm::Mutual => {
                    let mut cnt = 0_u64;
                    for &(u, v) in &self.pos_edges {
                        if u < v && self.has_edge(v as usize, u as usize) {
                            cnt += 1;
                        }
                    }
                    cnt as f64
                }
                PreparedTerm::TwoStar => {
                    let mut sum = 0_u64;
                    for u in 0..n {
                        let d = self.out_nbrs(u).len() as u64;
                        if d >= 2 {
                            sum += d * (d - 1) / 2;
                        }
                    }
                    sum as f64
                }
                PreparedTerm::OutStar2 => {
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
                    for &(u, v) in &self.pos_edges {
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
                        let total: usize = self
                            .pos_edges
                            .par_iter()
                            .map(|&(u, v)| {
                                sorted_intersect_count(
                                    self.out_nbrs(u as usize),
                                    self.in_nbrs(v as usize),
                                )
                            })
                            .sum();
                        total as f64
                    } else {
                        let sum3: usize = self
                            .pos_edges
                            .par_iter()
                            .map(|&(u, v)| {
                                sorted_intersect_count(
                                    self.out_nbrs(u as usize),
                                    self.out_nbrs(v as usize),
                                )
                            })
                            .sum();
                        (sum3 / 3) as f64
                    }
                }
                PreparedTerm::CyclicTriads => {
                    let sum3: usize = self
                        .pos_edges
                        .par_iter()
                        .map(|&(u, v)| {
                            sorted_intersect_count(
                                self.in_nbrs(u as usize),
                                self.out_nbrs(v as usize),
                            )
                        })
                        .sum();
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
            })
            .collect()
    }

    /// Zero-allocation exact change statistic $\Delta g(y)_{i,j} = g(y^+_{i,j}) - g(y^-_{i,j})$.
    #[inline]
    fn eval_change_stats(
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

                        // First leg: k in out(i) ∩ out(j) -> increments OTP of existing edge (i -> k)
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

                        // Second leg: k in in(i) ∩ in(j) -> increments OTP of existing edge (k -> j)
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

// ============================================================================
// SMALL DENSE f64 LINEAR ALGEBRA (PIVOTED GAUSS-JORDAN SOLVE & MATRIX INVERSE)
// ============================================================================

/// Solve $A x = b$ for symmetric positive-(semi)definite $p \times p$ matrix $A$ using
/// partial-pivoting Gaussian elimination with adaptive diagonal floor (`>= 1e-12`).
fn solve_linear_f64(a_in: &[f64], b_in: &[f64], p: usize, diag_damping: f64) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for i in 0..p {
        a[i * p + i] += diag_damping.max(1e-12);
    }

    for col in 0..p {
        let mut piv = col;
        let mut max_abs = a[col * p + col].abs();
        for row in (col + 1)..p {
            let v = a[row * p + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        if piv != col {
            for k in col..p {
                a.swap(col * p + k, piv * p + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * p + col];
        if diag.abs() <= 1e-13 {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for row in (col + 1)..p {
            let factor = a[row * p + col] * inv_diag;
            if factor == 0.0 {
                continue;
            }
            a[row * p + col] = 0.0;
            for k in (col + 1)..p {
                a[row * p + k] -= factor * a[col * p + k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; p];
    for row in (0..p).rev() {
        let diag = a[row * p + row];
        if diag.abs() <= 1e-13 {
            x[row] = 0.0;
            continue;
        }
        let mut acc = b[row];
        for k in (row + 1)..p {
            acc -= a[row * p + k] * x[k];
        }
        x[row] = acc / diag;
    }
    x
}

/// Invert a $p \times p$ symmetric Fisher / covariance matrix via pivoted Gauss-Jordan elimination.
fn invert_matrix_f64(a_in: &[f64], p: usize, diag_damping: f64) -> Vec<f64> {
    let mut aug = vec![0.0_f64; p * 2 * p];
    let w = 2 * p;
    for r in 0..p {
        for c in 0..p {
            aug[r * w + c] = a_in[r * p + c];
        }
        aug[r * w + r] += diag_damping.max(1e-12);
        aug[r * w + p + r] = 1.0;
    }

    for col in 0..p {
        let mut piv = col;
        let mut max_abs = aug[col * w + col].abs();
        for row in (col + 1)..p {
            let v = aug[row * w + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        if piv != col {
            for k in 0..w {
                aug.swap(col * w + k, piv * w + k);
            }
        }
        let diag = aug[col * w + col];
        if diag.abs() <= 1e-13 {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for k in col..w {
            aug[col * w + k] *= inv_diag;
        }
        for row in 0..p {
            if row == col {
                continue;
            }
            let factor = aug[row * w + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..w {
                aug[row * w + k] -= factor * aug[col * w + k];
            }
        }
    }

    let mut inv = vec![0.0_f64; p * p];
    for r in 0..p {
        for c in 0..p {
            inv[r * p + c] = aug[r * w + p + c];
        }
    }
    inv
}

// ============================================================================
// MPLE (EXACT FULL-DYAD & RAFTERY CASE-CONTROL OFFSET-CORRECTED SAMPLED MPLE)
// ============================================================================

#[derive(Clone, Copy)]
struct DyadRecord {
    u: u32,
    v: u32,
    is_edge: bool,
}

fn enumerate_or_sample_dyads(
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
    let mut seen_neg = AHashSet::with_capacity(target_neg_samples * 2);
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

    // Fallback deterministic scan only if the graph is extremely dense and random rejection hit cap
    if seen_neg.len() < target_neg_samples {
        'outer: for u in 0..n {
            let v_start = if g.directed { 0 } else { u + 1 };
            for v in v_start..n {
                if u == v || g.has_edge(u, v) {
                    continue;
                }
                let pair = (u as u32, v as u32);
                if seen_neg.insert(pair) {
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

struct IrlsAccumulator {
    log_obj: f64,
    grad: Vec<f64>,
    hess: Vec<f64>,
}

impl IrlsAccumulator {
    fn zeros(p: usize) -> Self {
        Self {
            log_obj: 0.0,
            grad: vec![0.0_f64; p],
            hess: vec![0.0_f64; p * p],
        }
    }

    #[inline]
    fn add_row(&mut self, x: &[f64], y: f64, row_weight: f64, theta: &[f64], offset: f64) {
        let p = theta.len();
        let mut dot = offset;
        for k in 0..p {
            dot += theta[k] * x[k];
        }
        let mu = sigmoid_stable(dot);
        self.log_obj += row_weight * (y * dot - softplus_stable(dot));
        let diff = row_weight * (y - mu);
        let w = row_weight * (mu * (1.0 - mu)).max(1e-12);
        for r in 0..p {
            let xr = x[r];
            self.grad[r] += diff * xr;
            let wxr = w * xr;
            let row_off = r * p;
            for c in r..p {
                self.hess[row_off + c] += wxr * x[c];
            }
        }
    }

    fn finalize_symmetry(&mut self, p: usize) {
        for r in 0..p {
            for c in 0..r {
                self.hess[r * p + c] = self.hess[c * p + r];
            }
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.log_obj += other.log_obj;
        for (a, b) in self.grad.iter_mut().zip(other.grad.iter()) {
            *a += *b;
        }
        for (a, b) in self.hess.iter_mut().zip(other.hess.iter()) {
            *a += *b;
        }
        self
    }
}

struct MpleSolution {
    theta: Vec<f64>,
    hess: Vec<f64>,
    iterations: u32,
    converged: bool,
}

struct IrlsConfig {
    p: usize,
    neg_weight: f64,
    l2_penalty: f64,
    max_iters: u32,
    tol: f64,
}

fn fit_irls_cached(
    x_flat: &[f64],
    dyads: &[DyadRecord],
    vertex_weights: Option<&[f64]>,
    cfg: IrlsConfig,
) -> MpleSolution {
    let IrlsConfig {
        p,
        neg_weight,
        l2_penalty,
        max_iters,
        tol,
    } = cfg;
    let mut theta = vec![0.0_f64; p];
    let mut converged = false;
    let mut iters_used = 0_u32;
    let eff_iters = max_iters.max(1);
    let mut last_hess = vec![0.0_f64; p * p];

    let eval_at = |th: &[f64]| -> IrlsAccumulator {
        let mut acc = dyads
            .par_iter()
            .enumerate()
            .fold(
                || IrlsAccumulator::zeros(p),
                |mut local, (idx, d)| {
                    let base_w = if d.is_edge { 1.0 } else { neg_weight };
                    let rw = match vertex_weights {
                        Some(vw) => base_w * vw[d.u as usize] * vw[d.v as usize],
                        None => base_w,
                    };
                    let row_x = &x_flat[(idx * p)..((idx + 1) * p)];
                    local.add_row(row_x, if d.is_edge { 1.0 } else { 0.0 }, rw, th, 0.0);
                    local
                },
            )
            .reduce(|| IrlsAccumulator::zeros(p), IrlsAccumulator::merge);
        acc.finalize_symmetry(p);
        if l2_penalty > 0.0 {
            for k in 0..p {
                acc.log_obj -= 0.5 * l2_penalty * th[k] * th[k];
                acc.grad[k] -= l2_penalty * th[k];
                acc.hess[k * p + k] += l2_penalty;
            }
        }
        acc
    };

    let mut cur_acc = eval_at(&theta);
    for step in 0..eff_iters {
        iters_used = step + 1;
        last_hess.copy_from_slice(&cur_acc.hess);

        let grad_inf = cur_acc.grad.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if grad_inf <= tol * 0.1 {
            converged = true;
            break;
        }

        let mut delta = solve_linear_f64(&cur_acc.hess, &cur_acc.grad, p, l2_penalty.max(1e-9));
        // Clamp extreme single-step jumps on completely separated indicators
        let max_step = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_step > 5.0 {
            let scale = 5.0 / max_step;
            for d in &mut delta {
                *d *= scale;
            }
        }

        // Backtracking line search ensuring monotone increase of regularized log-pseudolikelihood
        let mut alpha = 1.0_f64;
        let mut accepted_acc: Option<IrlsAccumulator> = None;
        let mut next_theta = theta.clone();
        for _bt in 0..12 {
            for k in 0..p {
                next_theta[k] = (theta[k] + alpha * delta[k]).clamp(-25.0, 25.0);
            }
            let cand = eval_at(&next_theta);
            if cand.log_obj >= cur_acc.log_obj - 1e-10 {
                accepted_acc = Some(cand);
                break;
            }
            alpha *= 0.5;
        }

        let step_inf = theta
            .iter()
            .zip(next_theta.iter())
            .fold(0.0_f64, |m, (a, b)| m.max((b - a).abs()));
        theta = next_theta;
        cur_acc = accepted_acc.unwrap_or_else(|| eval_at(&theta));
        last_hess.copy_from_slice(&cur_acc.hess);

        if step_inf <= tol {
            converged = true;
            break;
        }
    }

    MpleSolution {
        theta,
        hess: last_hess,
        iterations: iters_used,
        converged,
    }
}

fn fit_irls_streaming(
    g: &SimpleErgmGraph,
    terms: &[PreparedTerm],
    dyads: &[DyadRecord],
    cfg: IrlsConfig,
) -> MpleSolution {
    let IrlsConfig {
        p,
        neg_weight,
        l2_penalty,
        max_iters,
        tol,
    } = cfg;
    let mut theta = vec![0.0_f64; p];
    let mut converged = false;
    let mut iters_used = 0_u32;
    let eff_iters = max_iters.max(1);
    let mut last_hess = vec![0.0_f64; p * p];

    let eval_at = |th: &[f64]| -> IrlsAccumulator {
        let mut acc = dyads
            .par_iter()
            .fold(
                || (IrlsAccumulator::zeros(p), vec![0.0_f64; p]),
                |(mut local, mut scratch_x), d| {
                    g.eval_change_stats(
                        terms,
                        d.u as usize,
                        d.v as usize,
                        d.is_edge,
                        &mut scratch_x,
                    );
                    let rw = if d.is_edge { 1.0 } else { neg_weight };
                    local.add_row(&scratch_x, if d.is_edge { 1.0 } else { 0.0 }, rw, th, 0.0);
                    (local, scratch_x)
                },
            )
            .map(|(local, _)| local)
            .reduce(|| IrlsAccumulator::zeros(p), IrlsAccumulator::merge);
        acc.finalize_symmetry(p);
        if l2_penalty > 0.0 {
            for k in 0..p {
                acc.log_obj -= 0.5 * l2_penalty * th[k] * th[k];
                acc.grad[k] -= l2_penalty * th[k];
                acc.hess[k * p + k] += l2_penalty;
            }
        }
        acc
    };

    let mut cur_acc = eval_at(&theta);
    for step in 0..eff_iters {
        iters_used = step + 1;
        last_hess.copy_from_slice(&cur_acc.hess);

        let mut delta = solve_linear_f64(&cur_acc.hess, &cur_acc.grad, p, l2_penalty.max(1e-9));
        let max_step = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_step > 5.0 {
            let scale = 5.0 / max_step;
            for d in &mut delta {
                *d *= scale;
            }
        }

        let mut alpha = 1.0_f64;
        let mut accepted_acc: Option<IrlsAccumulator> = None;
        let mut next_theta = theta.clone();
        for _bt in 0..10 {
            for k in 0..p {
                next_theta[k] = (theta[k] + alpha * delta[k]).clamp(-25.0, 25.0);
            }
            let cand = eval_at(&next_theta);
            if cand.log_obj >= cur_acc.log_obj - 1e-10 {
                accepted_acc = Some(cand);
                break;
            }
            alpha *= 0.5;
        }
        let step_inf = theta
            .iter()
            .zip(next_theta.iter())
            .fold(0.0_f64, |m, (a, b)| m.max((b - a).abs()));
        theta = next_theta;
        cur_acc = accepted_acc.unwrap_or_else(|| eval_at(&theta));
        last_hess.copy_from_slice(&cur_acc.hess);
        if step_inf <= tol {
            converged = true;
            break;
        }
    }

    MpleSolution {
        theta,
        hess: last_hess,
        iterations: iters_used,
        converged,
    }
}

fn fit_mple_internal(
    g: &SimpleErgmGraph,
    raw_terms: &[ErgmTerm],
    terms: &[PreparedTerm],
    obs_stats: &[f64],
    opts: &ErgmFitOpts,
    force_full: bool,
) -> ErgmFitResult {
    let p = terms.len();
    let total_dyads = g.total_dyads();
    let num_pos = g.pos_edges.len();
    let num_non_edges = (total_dyads as usize).saturating_sub(num_pos);

    let eff_ratio = if force_full {
        0
    } else {
        match opts.method {
            ErgmMethod::Auto => {
                if total_dyads <= FULL_MPLE_AUTO_MAX_DYADS {
                    0
                } else {
                    opts.neg_sample_ratio.max(10)
                }
            }
            ErgmMethod::Mple | ErgmMethod::McmcMle => opts.neg_sample_ratio,
        }
    };

    let desired_neg = eff_ratio.saturating_mul(num_pos.max(16));
    let use_full = eff_ratio == 0 || desired_neg >= num_non_edges;
    let actual_neg = if use_full { num_non_edges } else { desired_neg };

    let dyads = enumerate_or_sample_dyads(g, use_full, actual_neg, opts.seed);
    let actual_neg_count = dyads.iter().filter(|d| !d.is_edge).count();

    let neg_ht_weight = if use_full || actual_neg_count == 0 || num_non_edges == 0 {
        1.0
    } else {
        num_non_edges as f64 / actual_neg_count as f64
    };

    let sandwich_cov = |h_inv: &[f64], meat: &[f64]| -> Vec<f64> {
        let mut hj = vec![0.0_f64; p * p];
        for r in 0..p {
            for c in 0..p {
                let mut s = 0.0_f64;
                for k in 0..p {
                    s += h_inv[r * p + k] * meat[k * p + c];
                }
                hj[r * p + c] = s;
            }
        }
        let mut out = vec![0.0_f64; p * p];
        for r in 0..p {
            for c in 0..p {
                let mut s = 0.0_f64;
                for k in 0..p {
                    s += hj[r * p + k] * h_inv[c * p + k];
                }
                out[r * p + c] = s;
            }
        }
        out
    };

    let can_cache = dyads.len().saturating_mul(p) <= CACHE_DYAD_MATRIX_MAX_ROWS * 8
        && dyads.len() <= CACHE_DYAD_MATRIX_MAX_ROWS;

    let (sol, mut cov, log_pl) = if can_cache {
        let mut x_flat = vec![0.0_f64; dyads.len() * p];
        x_flat
            .par_chunks_mut(p)
            .zip(dyads.par_iter())
            .for_each(|(row_out, d)| {
                g.eval_change_stats(terms, d.u as usize, d.v as usize, d.is_edge, row_out);
            });

        let sol = fit_irls_cached(
            &x_flat,
            &dyads,
            None,
            IrlsConfig {
                p,
                neg_weight: neg_ht_weight,
                l2_penalty: opts.l2_penalty,
                max_iters: opts.max_iters,
                tol: opts.tol,
            },
        );

        let cov = if opts.bootstrap_reps >= 2 {
            // Parallel Bayesian Vertex-Cluster Bootstrap (captures vertex-shared dyadic dependence)
            let reps = opts.bootstrap_reps;
            let boot_thetas: Vec<Vec<f64>> = (0..reps)
                .into_par_iter()
                .map(|rep| {
                    let mut rng = FastRng::from_seed(opts.seed, 0xB007_0000 + rep as u64);
                    let vw: Vec<f64> = (0..g.num_nodes).map(|_| rng.next_exp1()).collect();
                    fit_irls_cached(
                        &x_flat,
                        &dyads,
                        Some(&vw),
                        IrlsConfig {
                            p,
                            neg_weight: neg_ht_weight,
                            l2_penalty: opts.l2_penalty.max(1e-6),
                            max_iters: opts.max_iters.min(30),
                            tol: opts.tol.max(1e-6),
                        },
                    )
                    .theta
                })
                .collect();

            let mut mean_th = vec![0.0_f64; p];
            for bth in &boot_thetas {
                for k in 0..p {
                    mean_th[k] += bth[k];
                }
            }
            for v in &mut mean_th {
                *v /= reps as f64;
            }
            let mut bcov = vec![0.0_f64; p * p];
            let denom = (reps - 1) as f64;
            for bth in &boot_thetas {
                for r in 0..p {
                    for c in 0..p {
                        bcov[r * p + c] += (bth[r] - mean_th[r]) * (bth[c] - mean_th[c]) / denom;
                    }
                }
            }
            bcov
        } else if use_full {
            invert_matrix_f64(&sol.hess, p, opts.l2_penalty.max(1e-10))
        } else {
            // Huber-White Godambe sandwich covariance for Horvitz-Thompson IPW Case-Control MPLE
            let h_inv = invert_matrix_f64(&sol.hess, p, opts.l2_penalty.max(1e-10));
            let meat = dyads
                .par_iter()
                .enumerate()
                .fold(
                    || vec![0.0_f64; p * p],
                    |mut j_loc, (idx, d)| {
                        let row_x = &x_flat[(idx * p)..((idx + 1) * p)];
                        let mut eta = 0.0_f64;
                        for k in 0..p {
                            eta += sol.theta[k] * row_x[k];
                        }
                        let mu = sigmoid_stable(eta);
                        let y = if d.is_edge { 1.0 } else { 0.0 };
                        let rw = if d.is_edge { 1.0 } else { neg_ht_weight };
                        let s2 = (rw * (y - mu)).powi(2);
                        for r in 0..p {
                            for c in r..p {
                                j_loc[r * p + c] += s2 * row_x[r] * row_x[c];
                            }
                        }
                        j_loc
                    },
                )
                .reduce(
                    || vec![0.0_f64; p * p],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                );
            let mut full_meat = meat;
            for r in 0..p {
                for c in 0..r {
                    full_meat[r * p + c] = full_meat[c * p + r];
                }
            }
            sandwich_cov(&h_inv, &full_meat)
        };

        // Evaluate Horvitz-Thompson population log-pseudolikelihood (exact when `use_full == true`)
        let log_pl: f64 = dyads
            .par_iter()
            .enumerate()
            .map(|(idx, d)| {
                let row_x = &x_flat[(idx * p)..((idx + 1) * p)];
                let mut eta = 0.0_f64;
                for k in 0..p {
                    eta += sol.theta[k] * row_x[k];
                }
                if d.is_edge {
                    eta - softplus_stable(eta)
                } else {
                    -neg_ht_weight * softplus_stable(eta)
                }
            })
            .sum();

        (sol, cov, log_pl)
    } else {
        let sol = fit_irls_streaming(
            g,
            terms,
            &dyads,
            IrlsConfig {
                p,
                neg_weight: neg_ht_weight,
                l2_penalty: opts.l2_penalty,
                max_iters: opts.max_iters,
                tol: opts.tol,
            },
        );
        let h_inv = invert_matrix_f64(&sol.hess, p, opts.l2_penalty.max(1e-10));
        let (log_pl, mut full_meat) = dyads
            .par_iter()
            .fold(
                || (0.0_f64, vec![0.0_f64; p * p], vec![0.0_f64; p]),
                |(acc, mut j_loc, mut sx), d| {
                    g.eval_change_stats(terms, d.u as usize, d.v as usize, d.is_edge, &mut sx);
                    let mut eta = 0.0_f64;
                    for k in 0..p {
                        eta += sol.theta[k] * sx[k];
                    }
                    let contrib = if d.is_edge {
                        eta - softplus_stable(eta)
                    } else {
                        -neg_ht_weight * softplus_stable(eta)
                    };
                    if !use_full {
                        let mu = sigmoid_stable(eta);
                        let y = if d.is_edge { 1.0 } else { 0.0 };
                        let rw = if d.is_edge { 1.0 } else { neg_ht_weight };
                        let s2 = (rw * (y - mu)).powi(2);
                        for r in 0..p {
                            for c in r..p {
                                j_loc[r * p + c] += s2 * sx[r] * sx[c];
                            }
                        }
                    }
                    (acc + contrib, j_loc, sx)
                },
            )
            .map(|(acc, j_loc, _)| (acc, j_loc))
            .reduce(
                || (0.0_f64, vec![0.0_f64; p * p]),
                |(a_lp, mut a_j), (b_lp, b_j)| {
                    for (x, y) in a_j.iter_mut().zip(b_j.iter()) {
                        *x += *y;
                    }
                    (a_lp + b_lp, a_j)
                },
            );
        let cov = if use_full {
            h_inv
        } else {
            for r in 0..p {
                for c in 0..r {
                    full_meat[r * p + c] = full_meat[c * p + r];
                }
            }
            sandwich_cov(&h_inv, &full_meat)
        };
        (sol, cov, log_pl)
    };

    for k in 0..p {
        if cov[k * p + k] < 0.0 {
            cov[k * p + k] = 0.0;
        }
    }

    let estimates: Vec<ErgmTermEstimate> = (0..p)
        .map(|k| {
            let se = cov[k * p + k].max(0.0).sqrt();
            let th = sol.theta[k];
            let z = if se > 1e-15 { th / se } else { 0.0 };
            ErgmTermEstimate {
                name: raw_terms[k].label(),
                theta: th,
                std_error: se,
                z_score: z,
                p_value: two_sided_normal_p(z),
                observed_stat: obs_stats[k],
                mcmc_t_ratio: None,
                mcmc_lag1_autocorr: None,
                mcmc_ess: None,
            }
        })
        .collect();

    let p_f = p as f64;
    let aic = -2.0 * log_pl + 2.0 * p_f;
    let bic = -2.0 * log_pl + p_f * (total_dyads.max(1) as f64).ln();

    let (method_used, precision_note) = if use_full {
        (
            "exact_mple".to_string(),
            if opts.bootstrap_reps >= 2 {
                format!(
                    "Exact full-dyad Maximum Pseudolikelihood (composite likelihood approximation to intractable 2^D ERGM partition function) with {} vertex-cluster bootstrap SEs",
                    opts.bootstrap_reps
                )
            } else {
                "Exact full-dyad Maximum Pseudolikelihood (composite likelihood approximation to intractable 2^D ERGM partition function; set bootstrap_reps > 0 or method='mcmc_mle' for dependence-adjusted SEs)".to_string()
            },
        )
    } else {
        (
            "sampled_mple".to_string(),
            format!(
                "Raftery Horvitz-Thompson Case-Control Sampled MPLE ({} observed edges + {} sampled non-edges, IPW={:.4})",
                num_pos, actual_neg_count, neg_ht_weight
            ),
        )
    };

    ErgmFitResult {
        method_used,
        is_approximate: true,
        precision_note,
        estimates,
        covariance: cov,
        log_likelihood: log_pl,
        aic,
        bic,
        num_nodes: g.num_nodes,
        num_edges: num_pos,
        evaluated_dyads: dyads.len() as u64,
        iterations: sol.iterations,
        converged: sol.converged,
        degeneracy_warning: false,
    }
}

// ============================================================================
// DYNAMIC GRAPH & EXACT DETAILED-BALANCE TIE-NO-TIE (TNT) MCMC ENGINE
// ============================================================================

struct DynamicErgmGraph {
    num_nodes: usize,
    directed: bool,
    out_nbrs: Vec<Vec<u32>>,
    in_nbrs: Vec<Vec<u32>>,
    /// Active canonical edges (`u < v` if undirected, `u != v` if directed) for $O(1)$ random edge draw.
    active_edges: Vec<(u32, u32)>,
    edge_index: AHashMap<(u32, u32), usize>,
}

impl DynamicErgmGraph {
    fn empty(num_nodes: usize, directed: bool) -> Self {
        Self {
            num_nodes,
            directed,
            out_nbrs: vec![Vec::new(); num_nodes],
            in_nbrs: if directed {
                vec![Vec::new(); num_nodes]
            } else {
                Vec::new()
            },
            active_edges: Vec::new(),
            edge_index: AHashMap::new(),
        }
    }

    fn from_simple(g: &SimpleErgmGraph) -> Self {
        let mut dyn_g = Self::empty(g.num_nodes, g.directed);
        for u in 0..g.num_nodes {
            dyn_g.out_nbrs[u].extend_from_slice(g.out_nbrs(u));
            if g.directed {
                dyn_g.in_nbrs[u].extend_from_slice(g.in_nbrs(u));
            }
        }
        dyn_g.active_edges.reserve(g.pos_edges.len());
        dyn_g.edge_index.reserve(g.pos_edges.len());
        for (idx, &(u, v)) in g.pos_edges.iter().enumerate() {
            dyn_g.active_edges.push((u, v));
            dyn_g.edge_index.insert((u, v), idx);
        }
        dyn_g
    }

    fn from_bernoulli(num_nodes: usize, directed: bool, density: f64, rng: &mut FastRng) -> Self {
        let mut dyn_g = Self::empty(num_nodes, directed);
        let p = density.clamp(0.0, 0.85);
        if p <= 0.0 {
            return dyn_g;
        }
        let total = if directed {
            num_nodes * (num_nodes - 1)
        } else {
            num_nodes * (num_nodes - 1) / 2
        };
        let target_m = ((total as f64) * p).round() as usize;
        // Fast sparse initialization when density < 0.25, exact scan when dense
        if p < 0.25 && total > 512 {
            let mut tries = 0_usize;
            while dyn_g.active_edges.len() < target_m && tries < target_m * 4 {
                tries += 1;
                let u = rng.gen_index(num_nodes);
                let mut v = rng.gen_index(num_nodes - 1);
                if v >= u {
                    v += 1;
                }
                let (a, b) = if directed || u < v { (u, v) } else { (v, u) };
                if !dyn_g.has_canonical_edge(a as u32, b as u32) {
                    dyn_g.insert_canonical_edge(a as u32, b as u32);
                }
            }
        } else {
            for u in 0..num_nodes {
                let v_start = if directed { 0 } else { u + 1 };
                for v in v_start..num_nodes {
                    if u != v && rng.next_f64() < p {
                        dyn_g.insert_canonical_edge(u as u32, v as u32);
                    }
                }
            }
        }
        dyn_g
    }

    #[inline]
    fn total_dyads(&self) -> usize {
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
        self.edge_index.contains_key(&(u, v))
    }

    fn insert_canonical_edge(&mut self, u: u32, v: u32) {
        if self.edge_index.contains_key(&(u, v)) {
            return;
        }
        let idx = self.active_edges.len();
        self.active_edges.push((u, v));
        self.edge_index.insert((u, v), idx);

        let ui = u as usize;
        let vi = v as usize;
        if let Err(pos) = self.out_nbrs[ui].binary_search(&v) {
            self.out_nbrs[ui].insert(pos, v);
        }
        if self.directed {
            if let Err(pos) = self.in_nbrs[vi].binary_search(&u) {
                self.in_nbrs[vi].insert(pos, u);
            }
        } else if let Err(pos) = self.out_nbrs[vi].binary_search(&u) {
            self.out_nbrs[vi].insert(pos, u);
        }
    }

    fn remove_canonical_edge(&mut self, u: u32, v: u32) {
        let Some(idx) = self.edge_index.remove(&(u, v)) else {
            return;
        };
        let last_idx = self.active_edges.len() - 1;
        if idx != last_idx {
            let moved = self.active_edges[last_idx];
            self.active_edges[idx] = moved;
            self.edge_index.insert(moved, idx);
        }
        self.active_edges.pop();

        let ui = u as usize;
        let vi = v as usize;
        if let Ok(pos) = self.out_nbrs[ui].binary_search(&v) {
            self.out_nbrs[ui].remove(pos);
        }
        if self.directed {
            if let Ok(pos) = self.in_nbrs[vi].binary_search(&u) {
                self.in_nbrs[vi].remove(pos);
            }
        } else if let Ok(pos) = self.out_nbrs[vi].binary_search(&u) {
            self.out_nbrs[vi].remove(pos);
        }
    }

    fn to_csr(
        &self,
        node_names: Option<Vec<String>>,
        node_types: Option<Vec<u16>>,
    ) -> Result<CsrGraph> {
        let n = self.num_nodes;
        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let total_slots: usize = self.out_nbrs.iter().map(Vec::len).sum();
        let mut indices = Vec::with_capacity(total_slots);
        for row in &self.out_nbrs {
            indices.extend_from_slice(row);
            indptr.push(indices.len() as i64);
        }
        let weights = vec![1.0_f32; indices.len()];
        let mut csr = CsrGraph::new_with_direction(n, indptr, indices, weights, self.directed)?;
        csr.node_names = node_names;
        csr.node_types = node_types;
        Ok(csr)
    }

    /// Evaluate full sufficient statistics $g(y)$ from scratch (used at chain start).
    fn compute_full_stats(&self, terms: &[PreparedTerm]) -> Vec<f64> {
        let n = self.num_nodes;
        terms
            .iter()
            .map(|term| match term {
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
            })
            .collect()
    }

    /// Exact change statistic $\Delta g(y)_{i,j} = g(y^+_{i,j}) - g(y^-_{i,j})$ on dynamic state.
    #[inline]
    fn eval_change_stats(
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

                        // k in out(i) ∩ out(j) -> increments OTP of (i -> k)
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

                        // k in in(i) ∩ in(j) -> increments OTP of (k -> j)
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
            // Exact uniform index scan over the `D - m` absent dyads (never stalls on dense graphs)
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
    /// maintaining `cur_stats` incrementally in $O(p)$ per accepted toggle.
    fn run_tnt_steps(
        &mut self,
        terms: &[PreparedTerm],
        theta: &[f64],
        steps: usize,
        cur_stats: &mut [f64],
        scratch_x: &mut [f64],
        rng: &mut FastRng,
    ) {
        let d_total = self.total_dyads();
        if d_total == 0 {
            return;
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

        for _ in 0..steps {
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
                    self.insert_canonical_edge(u, v);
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
                    self.remove_canonical_edge(u, v);
                    for k in 0..p {
                        cur_stats[k] -= scratch_x[k];
                    }
                }
            }
        }
    }
}

struct TntSampleConfig {
    burn_in: usize,
    total_samples: usize,
    interval: usize,
    num_chains: usize,
    seed: u64,
    phase_salt: u64,
}

/// Sample $S$ sufficient-statistic vectors $g(Y^{(s)})$ grouped by parallel TNT chain.
fn sample_tnt_chain_batches(
    g_obs: &SimpleErgmGraph,
    terms: &[PreparedTerm],
    theta: &[f64],
    cfg: TntSampleConfig,
) -> Vec<Vec<Vec<f64>>> {
    let TntSampleConfig {
        burn_in,
        total_samples,
        interval,
        num_chains,
        seed,
        phase_salt,
    } = cfg;
    let p = theta.len();
    let chains = num_chains.clamp(1, 32);
    let per_chain = total_samples.max(chains).div_ceil(chains);
    let eff_interval = interval.max(1);
    let obs_density = (g_obs.pos_edges.len() as f64) / (g_obs.total_dyads().max(1) as f64);

    (0..chains)
        .into_par_iter()
        .map(|cid| {
            let mut rng =
                FastRng::from_seed(seed, phase_salt.wrapping_mul(131).wrapping_add(cid as u64));
            // Half the chains start from observed topology, half from an independent Bernoulli draw
            // to ensure multi-modal / degeneracy exploration across the state space
            let mut dyn_g = if cid % 2 == 0 {
                DynamicErgmGraph::from_simple(g_obs)
            } else {
                DynamicErgmGraph::from_bernoulli(
                    g_obs.num_nodes,
                    g_obs.directed,
                    obs_density,
                    &mut rng,
                )
            };
            let mut cur_stats = dyn_g.compute_full_stats(terms);
            let mut scratch_x = vec![0.0_f64; p];
            dyn_g.run_tnt_steps(
                terms,
                theta,
                burn_in,
                &mut cur_stats,
                &mut scratch_x,
                &mut rng,
            );

            let mut draws = Vec::with_capacity(per_chain);
            for _ in 0..per_chain {
                dyn_g.run_tnt_steps(
                    terms,
                    theta,
                    eff_interval,
                    &mut cur_stats,
                    &mut scratch_x,
                    &mut rng,
                );
                draws.push(cur_stats.clone());
            }
            draws
        })
        .collect()
}

/// Sample $S$ sufficient-statistic vectors $g(Y^{(s)})$ across `num_chains` parallel TNT chains.
fn sample_tnt_multi_chain(
    g_obs: &SimpleErgmGraph,
    terms: &[PreparedTerm],
    theta: &[f64],
    cfg: TntSampleConfig,
) -> Vec<Vec<f64>> {
    let chain_batches = sample_tnt_chain_batches(g_obs, terms, theta, cfg);
    let total_cap: usize = chain_batches.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total_cap);
    for batch in chain_batches {
        out.extend(batch);
    }
    out
}

/// Compute pooled within-chain lag-1 sample autocorrelation $\rho_1 \in [-0.99, 0.99]$
/// and effective sample size $\text{ESS} \in [1, S]$ for each of the $p$ ERGM terms.
fn compute_chain_lag1_and_ess(
    chain_batches: &[Vec<Vec<f64>>],
    p: usize,
    total_draws: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut lag1 = vec![0.0_f64; p];
    let mut ess = vec![total_draws.max(1) as f64; p];
    let s_f = total_draws.max(1) as f64;

    for k in 0..p {
        let mut num_cov = 0.0_f64;
        let mut den_var = 0.0_f64;
        for chain in chain_batches {
            let len = chain.len();
            if len < 3 {
                continue;
            }
            let mean_c = chain.iter().map(|row| row[k]).sum::<f64>() / (len as f64);
            for t in 0..len {
                let d0 = chain[t][k] - mean_c;
                den_var += d0 * d0;
                if t >= 1 {
                    num_cov += d0 * (chain[t - 1][k] - mean_c);
                }
            }
        }
        let rho = if den_var > 1e-15 {
            (num_cov / den_var).clamp(-0.99, 0.99)
        } else {
            0.0
        };
        lag1[k] = rho;
        ess[k] = (s_f * (1.0 - rho) / (1.0 + rho).max(1e-6)).clamp(1.0, s_f);
    }
    (lag1, ess)
}

/// Optimize Geyer-Thompson importance-sampled log-likelihood shift $\Delta\theta$ toward target
/// difference vector `target_diff` ($\in \mathbb{R}^p$), returning `(delta_theta, ess)`.
fn solve_geyer_thompson_shift(
    diffs: &[Vec<f64>],
    target_diff: &[f64],
    p: usize,
    l2_penalty: f64,
    max_iters: u32,
    tol: f64,
) -> (Vec<f64>, f64) {
    let s_cnt = diffs.len();
    let mut dtheta = vec![0.0_f64; p];
    let mut weights = vec![1.0_f64 / (s_cnt as f64); s_cnt];

    let update_weights = |dth: &[f64], w_out: &mut [f64]| -> (f64, f64) {
        let mut max_lp = f64::NEG_INFINITY;
        for (s, d) in diffs.iter().enumerate() {
            let mut dot = 0.0_f64;
            for k in 0..p {
                dot += dth[k] * d[k];
            }
            w_out[s] = dot;
            if dot > max_lp {
                max_lp = dot;
            }
        }
        let mut sum_w = 0.0_f64;
        let mut sum_w2 = 0.0_f64;
        for val in w_out.iter_mut() {
            let w = (*val - max_lp).exp();
            *val = w;
            sum_w += w;
            sum_w2 += w * w;
        }
        let log_mean_exp = max_lp + (sum_w / (s_cnt as f64)).ln();
        for val in w_out.iter_mut() {
            *val /= sum_w;
        }
        let ess = (sum_w * sum_w) / sum_w2.max(1e-30);
        (log_mean_exp, ess)
    };

    let eval_obj = |dth: &[f64], lme: f64| -> f64 {
        let mut lin = 0.0_f64;
        let mut reg = 0.0_f64;
        for k in 0..p {
            lin += dth[k] * target_diff[k];
            reg += 0.5 * l2_penalty * dth[k] * dth[k];
        }
        lin - lme - reg
    };

    let (cur_lme, mut cur_ess) = update_weights(&dtheta, &mut weights);
    let mut cur_obj = eval_obj(&dtheta, cur_lme);

    for _ in 0..max_iters.clamp(5, 40) {
        // Weighted expectation E_w[delta] & weighted covariance Cov_w(delta)
        let mut mean_d = vec![0.0_f64; p];
        for (s, d) in diffs.iter().enumerate() {
            let ws = weights[s];
            for k in 0..p {
                mean_d[k] += ws * d[k];
            }
        }

        let mut grad = vec![0.0_f64; p];
        for k in 0..p {
            grad[k] = target_diff[k] - mean_d[k] - l2_penalty * dtheta[k];
        }
        let grad_inf = grad.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if grad_inf <= tol {
            break;
        }

        let mut hess = vec![0.0_f64; p * p];
        for (s, d) in diffs.iter().enumerate() {
            let ws = weights[s];
            for r in 0..p {
                let dr = d[r] - mean_d[r];
                for c in r..p {
                    hess[r * p + c] += ws * dr * (d[c] - mean_d[c]);
                }
            }
        }
        for r in 0..p {
            for c in 0..r {
                hess[r * p + c] = hess[c * p + r];
            }
            hess[r * p + r] += l2_penalty;
        }

        let mut step = solve_linear_f64(&hess, &grad, p, l2_penalty.max(1e-8));
        let max_s = step.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_s > 2.5 {
            let sc = 2.5 / max_s;
            for v in &mut step {
                *v *= sc;
            }
        }

        let mut alpha = 1.0_f64;
        let mut cand_dth = dtheta.clone();
        let mut cand_w = weights.clone();
        let mut accepted = false;
        for _ in 0..10 {
            for k in 0..p {
                cand_dth[k] = (dtheta[k] + alpha * step[k]).clamp(-15.0, 15.0);
            }
            let (lme, ess) = update_weights(&cand_dth, &mut cand_w);
            let obj = eval_obj(&cand_dth, lme);
            if obj >= cur_obj - 1e-10 {
                let diff_inf = dtheta
                    .iter()
                    .zip(cand_dth.iter())
                    .fold(0.0_f64, |m, (a, b)| m.max((b - a).abs()));
                dtheta.copy_from_slice(&cand_dth);
                weights.copy_from_slice(&cand_w);
                cur_obj = obj;
                cur_ess = ess;
                accepted = true;
                if diff_inf <= tol {
                    return (dtheta, cur_ess);
                }
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    (dtheta, cur_ess)
}

fn fit_mcmc_mle_internal(
    g: &SimpleErgmGraph,
    raw_terms: &[ErgmTerm],
    terms: &[PreparedTerm],
    obs_stats: &[f64],
    opts: &ErgmFitOpts,
) -> ErgmFitResult {
    let p = terms.len();
    // Phase 0: Warm-start theta from MPLE (with slight ridge guard against complete separation)
    let mut warm_opts = opts.clone();
    warm_opts.bootstrap_reps = 0;
    warm_opts.l2_penalty = opts.l2_penalty.max(1e-5);
    let mple_init = fit_mple_internal(g, raw_terms, terms, obs_stats, &warm_opts, false);
    let mut theta: Vec<f64> = mple_init
        .estimates
        .iter()
        .map(|e| e.theta.clamp(-12.0, 12.0))
        .collect();

    let phases = opts.mcmc_phases.clamp(1, 24);
    let total_dyads = g.total_dyads();
    let eff_burn_in = opts
        .mcmc_burn_in
        .max((total_dyads as usize).min(25_000) * 2);
    let eff_interval = opts.mcmc_interval.max(g.num_nodes);
    let eff_samples = opts.mcmc_samples.max(256);

    let mut converged = false;
    let mut phases_run = 0_u32;

    for phase in 0..phases {
        phases_run = phase + 1;
        let draws = sample_tnt_multi_chain(
            g,
            terms,
            &theta,
            TntSampleConfig {
                burn_in: eff_burn_in,
                total_samples: eff_samples,
                interval: eff_interval,
                num_chains: opts.mcmc_chains,
                seed: opts.seed,
                phase_salt: 100 + phase as u64,
            },
        );
        let s_cnt = draws.len();
        let diffs: Vec<Vec<f64>> = draws
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .zip(obs_stats.iter())
                    .map(|(sim_v, &obs_v)| sim_v - obs_v)
                    .collect()
            })
            .collect();

        let mut mean_diff = vec![0.0_f64; p];
        for d in &diffs {
            for k in 0..p {
                mean_diff[k] += d[k] / (s_cnt as f64);
            }
        }

        // Hummel-Hunter-Handcock partial stepping to prevent importance-weight collapse
        let min_ess = (0.14 * (s_cnt as f64)).max(16.0);
        let gammas = [1.0_f64, 0.5, 0.25, 0.125, 0.05];
        let mut chosen_shift = vec![0.0_f64; p];
        let mut used_full_gamma = false;

        for &gamma in &gammas {
            let target: Vec<f64> = mean_diff.iter().map(|&m| (1.0 - gamma) * m).collect();
            let (dth, ess) = solve_geyer_thompson_shift(
                &diffs,
                &target,
                p,
                opts.l2_penalty,
                opts.max_iters,
                opts.tol,
            );
            if ess >= min_ess || gamma <= 0.05 {
                chosen_shift = dth;
                used_full_gamma = (gamma - 1.0).abs() < 1e-9;
                break;
            }
        }

        let mut max_delta = 0.0_f64;
        for k in 0..p {
            let next_v = (theta[k] + chosen_shift[k]).clamp(-20.0, 20.0);
            max_delta = max_delta.max((next_v - theta[k]).abs());
            theta[k] = next_v;
        }

        if used_full_gamma && max_delta <= opts.tol.max(5e-4) {
            converged = true;
            break;
        }
    }

    // Final diagnostic & covariance MCMC sample at fitted `theta`
    let final_chain_batches = sample_tnt_chain_batches(
        g,
        terms,
        &theta,
        TntSampleConfig {
            burn_in: eff_burn_in,
            total_samples: eff_samples,
            interval: eff_interval,
            num_chains: opts.mcmc_chains,
            seed: opts.seed,
            phase_salt: 999,
        },
    );
    let total_final: usize = final_chain_batches.iter().map(Vec::len).sum();
    let (chain_lag1, chain_ess) = compute_chain_lag1_and_ess(&final_chain_batches, p, total_final);
    let mut final_draws = Vec::with_capacity(total_final);
    for batch in final_chain_batches {
        final_draws.extend(batch);
    }
    let s_cnt = final_draws.len();
    let mut sim_mean = vec![0.0_f64; p];
    for row in &final_draws {
        for k in 0..p {
            sim_mean[k] += row[k] / (s_cnt as f64);
        }
    }
    let mut fisher_cov_g = vec![0.0_f64; p * p];
    let denom = (s_cnt.saturating_sub(1)).max(1) as f64;
    for row in &final_draws {
        for r in 0..p {
            let dr = row[r] - sim_mean[r];
            for c in r..p {
                fisher_cov_g[r * p + c] += dr * (row[c] - sim_mean[c]) / denom;
            }
        }
    }
    for r in 0..p {
        for c in 0..r {
            fisher_cov_g[r * p + c] = fisher_cov_g[c * p + r];
        }
        if opts.l2_penalty > 0.0 {
            fisher_cov_g[r * p + r] += opts.l2_penalty;
        }
    }

    let mut param_cov = invert_matrix_f64(&fisher_cov_g, p, opts.l2_penalty.max(1e-8));
    for k in 0..p {
        if param_cov[k * p + k] < 0.0 {
            param_cov[k * p + k] = 0.0;
        }
    }

    let mut max_t_ratio = 0.0_f64;
    let estimates: Vec<ErgmTermEstimate> = (0..p)
        .map(|k| {
            let sd_g = fisher_cov_g[k * p + k].max(0.0).sqrt();
            let t_ratio = if sd_g > 1e-12 {
                (sim_mean[k] - obs_stats[k]) / sd_g
            } else {
                (sim_mean[k] - obs_stats[k]).abs()
            };
            max_t_ratio = max_t_ratio.max(t_ratio.abs());
            let se = param_cov[k * p + k].max(0.0).sqrt();
            let th = theta[k];
            let z = if se > 1e-15 { th / se } else { 0.0 };
            ErgmTermEstimate {
                name: raw_terms[k].label(),
                theta: th,
                std_error: se,
                z_score: z,
                p_value: two_sided_normal_p(z),
                observed_stat: obs_stats[k],
                mcmc_t_ratio: Some(t_ratio),
                mcmc_lag1_autocorr: Some(chain_lag1[k]),
                mcmc_ess: Some(chain_ess[k]),
            }
        })
        .collect();

    if max_t_ratio <= 0.15 {
        converged = true;
    }
    let degeneracy_warning = max_t_ratio > 0.35;

    // 5-point Thermodynamic Path-Sampling (Bridge) Log-Likelihood from baseline reference theta_0
    let mut theta_base = vec![0.0_f64; p];
    let log_kappa_base =
        if let Some(edge_idx) = raw_terms.iter().position(|t| matches!(t, ErgmTerm::Edges)) {
            let m_obs = g.pos_edges.len() as f64;
            let d_f = (total_dyads.max(1)) as f64;
            let p0 = ((m_obs + 0.5) / (d_f + 1.0)).clamp(1e-6, 1.0 - 1e-6);
            let th0 = (p0 / (1.0 - p0)).ln();
            theta_base[edge_idx] = th0;
            d_f * softplus_stable(th0)
        } else {
            (total_dyads as f64) * std::f64::consts::LN_2
        };

    let bridge_steps = 5_usize;
    let bridge_samples = (eff_samples / 4).max(128);
    let bridge_burn = (eff_burn_in / 3).max(2_000);
    let mut delta_log_kappa = 0.0_f64;
    let diff_theta: Vec<f64> = theta
        .iter()
        .zip(theta_base.iter())
        .map(|(a, b)| a - b)
        .collect();

    for b in 0..bridge_steps {
        let frac = ((b as f64) + 0.5) / (bridge_steps as f64);
        let th_mid: Vec<f64> = theta_base
            .iter()
            .zip(diff_theta.iter())
            .map(|(b0, d)| b0 + frac * d)
            .collect();
        let b_draws = sample_tnt_multi_chain(
            g,
            terms,
            &th_mid,
            TntSampleConfig {
                burn_in: bridge_burn,
                total_samples: bridge_samples,
                interval: eff_interval,
                num_chains: opts.mcmc_chains.clamp(1, 4),
                seed: opts.seed,
                phase_salt: 500 + b as u64,
            },
        );
        let bs = b_draws.len() as f64;
        let mut mean_b = vec![0.0_f64; p];
        for row in &b_draws {
            for k in 0..p {
                mean_b[k] += row[k] / bs;
            }
        }
        let mut dot = 0.0_f64;
        for k in 0..p {
            dot += diff_theta[k] * mean_b[k];
        }
        delta_log_kappa += dot / (bridge_steps as f64);
    }

    let log_kappa_hat = log_kappa_base + delta_log_kappa;
    let lin_obs: f64 = theta
        .iter()
        .zip(obs_stats.iter())
        .map(|(th, &st)| th * st)
        .sum();
    let log_lik = lin_obs - log_kappa_hat;
    let p_f = p as f64;
    let aic = -2.0 * log_lik + 2.0 * p_f;
    let bic = -2.0 * log_lik + p_f * (total_dyads.max(1) as f64).ln();

    ErgmFitResult {
        method_used: "mcmc_mle".to_string(),
        is_approximate: true,
        precision_note: format!(
            "Multi-chain Tie-No-Tie MCMC Maximum Likelihood ({} chains x {} samples/phase, max |t_ratio|={:.3})",
            opts.mcmc_chains.clamp(1, 32),
            s_cnt,
            max_t_ratio
        ),
        estimates,
        covariance: param_cov,
        log_likelihood: log_lik,
        aic,
        bic,
        num_nodes: g.num_nodes,
        num_edges: g.pos_edges.len(),
        evaluated_dyads: total_dyads,
        iterations: phases_run,
        converged,
        degeneracy_warning,
    }
}

// ============================================================================
// PUBLIC CPU ENTRY POINTS
// ============================================================================

/// Fit an Exponential Random Graph Model (`ERGM`) over `graph` using `ExactMple`,
/// Raftery offset-corrected `SampledMple`, or multi-chain `TNT McmcMle`.
pub fn compute_ergm_fit_cpu(graph: &CsrGraph, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
    if !opts.tol.is_finite() || opts.tol <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "ergm tol ({}) must be finite and > 0.0",
            opts.tol
        )));
    }
    if !opts.l2_penalty.is_finite() || opts.l2_penalty < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "ergm l2_penalty ({}) must be finite and >= 0.0",
            opts.l2_penalty
        )));
    }

    let (prepared, needs_gwesp) = prepare_terms(
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let simple = SimpleErgmGraph::from_csr(graph, needs_gwesp);
    let obs_stats = simple.observed_stats(&prepared);

    match opts.method {
        ErgmMethod::Auto | ErgmMethod::Mple => Ok(fit_mple_internal(
            &simple,
            &opts.terms,
            &prepared,
            &obs_stats,
            opts,
            false,
        )),
        ErgmMethod::McmcMle => Ok(fit_mcmc_mle_internal(
            &simple,
            &opts.terms,
            &prepared,
            &obs_stats,
            opts,
        )),
    }
}

/// Simulate a new binary simple [`CsrGraph`] from an Exponential Random Graph Model
/// $P_\theta(Y = y) \propto \exp(\theta^\top g(y))$ via detailed-balance Tie-No-Tie (`TNT`) MCMC,
/// preserving `graph.num_nodes`, `graph.directed`, `graph.node_names`, and `graph.node_types`.
pub fn compute_ergm_simulate_cpu(graph: &CsrGraph, opts: &ErgmSimulateOpts) -> Result<CsrGraph> {
    if opts.theta.len() != opts.terms.len() {
        return Err(Error::InvalidArgument(format!(
            "ergm_simulate theta length ({}) must match terms length ({})",
            opts.theta.len(),
            opts.terms.len()
        )));
    }
    if opts.theta.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(
            "ergm_simulate theta must not contain NaN or Inf".into(),
        ));
    }

    let (prepared, _) = prepare_terms(
        &opts.terms,
        graph.num_nodes,
        graph.directed,
        graph.node_types.as_deref(),
    )?;
    let mut rng = FastRng::from_seed(opts.seed, 0x51A0_0001);

    let mut dyn_g = if opts.start_from_observed {
        let simple = SimpleErgmGraph::from_csr(graph, false);
        DynamicErgmGraph::from_simple(&simple)
    } else {
        let init_density = opts
            .terms
            .iter()
            .position(|t| matches!(t, ErgmTerm::Edges))
            .map(|idx| sigmoid_stable(opts.theta[idx]).clamp(0.001, 0.5))
            .unwrap_or_else(|| {
                let d_total = if graph.directed {
                    graph.num_nodes * (graph.num_nodes - 1)
                } else {
                    graph.num_nodes * (graph.num_nodes - 1) / 2
                };
                ((graph.num_edges() as f64) / (d_total.max(1) as f64)).clamp(0.01, 0.5)
            });
        DynamicErgmGraph::from_bernoulli(graph.num_nodes, graph.directed, init_density, &mut rng)
    };

    let mut cur_stats = dyn_g.compute_full_stats(&prepared);
    let mut scratch_x = vec![0.0_f64; prepared.len()];
    dyn_g.run_tnt_steps(
        &prepared,
        &opts.theta,
        opts.burn_in,
        &mut cur_stats,
        &mut scratch_x,
        &mut rng,
    );

    dyn_g.to_csr(graph.node_names.clone(), graph.node_types.clone())
}

// ============================================================================
// PARALLEL GOODNESS-OF-FIT DIAGNOSTICS (`compute_ergm_gof_cpu`)
// ============================================================================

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
    fn new(num_nodes: usize) -> Self {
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
