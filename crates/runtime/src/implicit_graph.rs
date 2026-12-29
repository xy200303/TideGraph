//! Zero-edge factorized / kernelized virtual operator graph ([`ImplicitGraph`]).
//!
//! Represents an $N \times N$ non-negative directed (when $\Psi \neq \Phi$, e.g. `Query · Key` attention)
//! or undirected (when $\Psi = \Phi$) graph with virtual edge weights
//! $W_{u \to v} = \langle \phi_u, \psi_v \rangle$ for $u \neq v$ ($W_{uu} = 0$) in $O(N \cdot D)$ memory
//! without materializing a single edge.
//!
//! Exact virtual matrix-vector products ($W x$ and $W^\top x$) and degree vectors execute in
//! $O(N \cdot D)$ per superstep by subtracting the exact self-loop diagonal $\langle \phi_u, \psi_u \rangle$.

use std::sync::Arc;

use rayon::prelude::*;
use tg_backend::{
    HitsResult, ImplicitFeatureMap, PageRankResult, TopKHeapWorkspace, update_row_topk_heap_inplace,
};
use tg_core::{CsrGraph, Error, Result};

use crate::builtin::ensure_builtin_backends;
use crate::graph_handle::Graph;

/// Zero-edge $O(N \cdot D)$ factorized operator graph ($W_{u \to v} = \langle \phi_u, \psi_v \rangle$, $W_{uu} = 0$).
#[derive(Debug, Clone)]
pub struct ImplicitGraph {
    num_nodes: usize,
    dim: usize,
    symmetric: bool,
    /// Row-major source/query factors $\Phi \in \mathbb{R}_+^{N \times D}$.
    phi: Arc<Vec<f32>>,
    /// Row-major target/key factors $\Psi \in \mathbb{R}_+^{N \times D}$ (`Arc::ptr_eq(&phi, &psi)` when symmetric).
    psi: Arc<Vec<f32>>,
    /// Exact self-loop inner products $\text{diag}[u] = \langle \phi_u, \psi_u \rangle$.
    diag_self: Arc<Vec<f32>>,
    /// Exact zero-self-loop virtual outgoing strength $d_u^{\text{out}} = \sum_{v \neq u} \langle \phi_u, \psi_v \rangle$.
    out_weight_sums: Arc<Vec<f32>>,
    /// Exact zero-self-loop virtual incoming strength $d_v^{\text{in}} = \sum_{u \neq v} \langle \phi_u, \psi_v \rangle$.
    in_weight_sums: Arc<Vec<f32>>,
    node_names: Option<Vec<String>>,
}

impl ImplicitGraph {
    /// Construct an [`ImplicitGraph`] from `num_nodes x raw_dim` source (`query_factors`) and optional
    /// target (`key_factors`; `None` reuses `query_factors` symmetrically) matrices under `feature_map`.
    pub fn from_factors(
        num_nodes: usize,
        raw_dim: usize,
        query_factors: &[f32],
        key_factors: Option<&[f32]>,
        feature_map: ImplicitFeatureMap,
        node_names: Option<Vec<String>>,
    ) -> Result<Self> {
        ensure_builtin_backends()?;
        if raw_dim == 0 {
            return Err(Error::InvalidArgument(
                "ImplicitGraph raw_dim must be >= 1".into(),
            ));
        }
        if query_factors.len() != num_nodes * raw_dim {
            return Err(Error::InvalidArgument(format!(
                "query_factors length {} != num_nodes ({}) * dim ({})",
                query_factors.len(),
                num_nodes,
                raw_dim
            )));
        }
        if let Some(kf) = key_factors
            && kf.len() != num_nodes * raw_dim
        {
            return Err(Error::InvalidArgument(format!(
                "key_factors length {} != num_nodes ({}) * dim ({})",
                kf.len(),
                num_nodes,
                raw_dim
            )));
        }
        if let Some(ref names) = node_names
            && names.len() != num_nodes
        {
            return Err(Error::InvalidArgument(format!(
                "node_names length {} != num_nodes {}",
                names.len(),
                num_nodes
            )));
        }

        let (eff_dim, phi_vec) =
            apply_feature_map(num_nodes, raw_dim, query_factors, &feature_map)?;
        let phi = Arc::new(phi_vec);
        let (symmetric, psi) = match key_factors {
            None => (true, Arc::clone(&phi)),
            Some(kf) => {
                let (_, psi_vec) = apply_feature_map(num_nodes, raw_dim, kf, &feature_map)?;
                (false, Arc::new(psi_vec))
            }
        };

        let mut sum_phi = vec![0.0_f64; eff_dim];
        let mut sum_psi = vec![0.0_f64; eff_dim];
        for u in 0..num_nodes {
            let pu = &phi[(u * eff_dim)..((u + 1) * eff_dim)];
            let qu = &psi[(u * eff_dim)..((u + 1) * eff_dim)];
            for d in 0..eff_dim {
                sum_phi[d] += pu[d] as f64;
                sum_psi[d] += qu[d] as f64;
            }
        }

        let mut diag_self = vec![0.0_f32; num_nodes];
        let mut out_weight_sums = vec![0.0_f32; num_nodes];
        let mut in_weight_sums = vec![0.0_f32; num_nodes];

        for u in 0..num_nodes {
            let pu = &phi[(u * eff_dim)..((u + 1) * eff_dim)];
            let qu = &psi[(u * eff_dim)..((u + 1) * eff_dim)];
            let mut diag = 0.0_f64;
            let mut tot_out = 0.0_f64;
            let mut tot_in = 0.0_f64;
            for d in 0..eff_dim {
                let p = pu[d] as f64;
                let q = qu[d] as f64;
                diag += p * q;
                tot_out += p * sum_psi[d];
                tot_in += q * sum_phi[d];
            }
            diag_self[u] = diag as f32;
            out_weight_sums[u] = (tot_out - diag).max(0.0) as f32;
            in_weight_sums[u] = (tot_in - diag).max(0.0) as f32;
        }

        Ok(Self {
            num_nodes,
            dim: eff_dim,
            symmetric,
            phi,
            psi,
            diag_self: Arc::new(diag_self),
            out_weight_sums: Arc::new(out_weight_sums),
            in_weight_sums: Arc::new(in_weight_sums),
            node_names,
        })
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn latent_dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    /// Virtual outgoing weighted degrees $d_u^{\text{out}} = \sum_{v \neq u} W_{u \to v}$.
    #[inline]
    pub fn out_degrees(&self) -> &[f32] {
        &self.out_weight_sums
    }

    /// Virtual incoming weighted degrees $d_v^{\text{in}} = \sum_{u \neq v} W_{u \to v}$.
    #[inline]
    pub fn in_degrees(&self) -> &[f32] {
        &self.in_weight_sums
    }

    /// Evaluate virtual edge weight $W_{u \to v}$ for a single pair $(u, v)$ in $O(D)$.
    pub fn virtual_edge_weight(&self, u: usize, v: usize) -> Result<f32> {
        if u >= self.num_nodes || v >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "vertex ({}, {}) out of range {}",
                u, v, self.num_nodes
            )));
        }
        if u == v {
            return Ok(0.0);
        }
        let d = self.dim;
        let pu = &self.phi[(u * d)..((u + 1) * d)];
        let qv = &self.psi[(v * d)..((v + 1) * d)];
        let mut s = 0.0_f32;
        for (&a, &b) in pu.iter().zip(qv.iter()) {
            s += a * b;
        }
        Ok(s.max(0.0))
    }

    /// Exact $O(N \cdot D)$ forward operator multiplication $y = W x$ ($y_u = \sum_{v \neq u} W_{u \to v} x_v$).
    pub fn spmv_forward(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "vector length {} != num_nodes {}",
                x.len(),
                self.num_nodes
            )));
        }
        let n = self.num_nodes;
        let d = self.dim;
        if n == 0 {
            return Ok(Vec::new());
        }
        let z = reduce_latent_weighted_sum(&self.psi, x, n, d);
        let out: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|u| {
                let pu = &self.phi[(u * d)..((u + 1) * d)];
                let mut dot = 0.0_f64;
                for k in 0..d {
                    dot += (pu[k] as f64) * z[k];
                }
                (dot as f32) - self.diag_self[u] * x[u]
            })
            .collect();
        Ok(out)
    }

    /// Exact $O(N \cdot D)$ transpose operator multiplication $y = W^\top x$ ($y_v = \sum_{u \neq v} W_{u \to v} x_u$).
    pub fn spmv_transpose(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "vector length {} != num_nodes {}",
                x.len(),
                self.num_nodes
            )));
        }
        let n = self.num_nodes;
        let d = self.dim;
        if n == 0 {
            return Ok(Vec::new());
        }
        let z = reduce_latent_weighted_sum(&self.phi, x, n, d);
        let out: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|v| {
                let qv = &self.psi[(v * d)..((v + 1) * d)];
                let mut dot = 0.0_f64;
                for k in 0..d {
                    dot += (qv[k] as f64) * z[k];
                }
                (dot as f32) - self.diag_self[v] * x[v]
            })
            .collect();
        Ok(out)
    }

    /// Zero-edge $O(N \cdot D)$ PageRank matching the materialized $N(N - 1)$ weighted directed graph.
    pub fn pagerank(&self, alpha: f32, max_iters: u32, tol_l1: f32) -> Result<PageRankResult> {
        self.pagerank_internal(None, alpha, max_iters, tol_l1)
    }

    /// Zero-edge $O(N \cdot D)$ Personalized PageRank from `seeds`.
    pub fn ppr(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if seeds.is_empty() {
            return Err(Error::InvalidArgument("PPR seeds must not be empty".into()));
        }
        self.pagerank_internal(Some(seeds), alpha, max_iters, tol_l1)
    }

    fn pagerank_internal(
        &self,
        seeds: Option<&[u32]>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = tg_core::process_budget().reserve_output::<f32>(n)?;

        let teleport: Option<Vec<f32>> = if let Some(seed_ids) = seeds {
            let mut tp = vec![0.0_f32; n];
            for &sid in seed_ids {
                if (sid as usize) >= n {
                    return Err(Error::InvalidArgument(format!(
                        "seed {} >= num_nodes {}",
                        sid, n
                    )));
                }
                tp[sid as usize] += 1.0;
            }
            let sum: f32 = tp.iter().sum();
            for v in &mut tp {
                *v /= sum;
            }
            Some(tp)
        } else {
            None
        };

        let mut cur = match &teleport {
            Some(tp) => tp.clone(),
            None => vec![1.0 / (n as f32); n],
        };
        let mut scaled = vec![0.0_f32; n];
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 1..=max_iters.max(1) {
            executed_iters = iter;
            let mut dangling_sum = 0.0_f64;
            for u in 0..n {
                let d_out = self.out_weight_sums[u];
                if d_out > 1e-30 {
                    scaled[u] = cur[u] / d_out;
                } else {
                    scaled[u] = 0.0;
                    dangling_sum += cur[u] as f64;
                }
            }

            let walk = self.spmv_transpose(&scaled)?;
            let base = (1.0 - alpha) + alpha * (dangling_sum as f32);
            let uni_base = base / (n as f32);

            let (next, l1): (Vec<f32>, f64) = (0..n)
                .into_par_iter()
                .map(|v| {
                    let tp_term = match &teleport {
                        Some(tp) => base * tp[v],
                        None => uni_base,
                    };
                    let nv = tp_term + alpha * walk[v];
                    let diff = (nv - cur[v]).abs() as f64;
                    (nv, diff)
                })
                .unzip()
                .into_vec_and_sum();

            cur = next;
            residual = l1 as f32;
            if residual <= tol_l1 {
                break;
            }
        }

        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations: executed_iters,
            residual_l1: residual,
        })
    }

    /// Zero-edge $O(N \cdot D)$ HITS Hub & Authority scores ($a \propto W^\top h$, $h \propto W a$).
    pub fn hits(&self, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(HitsResult {
                hubs: Default::default(),
                authorities: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let mut quota = tg_core::process_budget().reserve_output::<[f32; 2]>(n)?;
        let init = 1.0 / (n as f32).sqrt();
        let mut hubs = vec![init; n];
        let mut auth = vec![init; n];
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 1..=max_iters.max(1) {
            executed_iters = iter;
            let mut next_auth = self.spmv_transpose(&hubs)?;
            normalize_l2_inplace(&mut next_auth);
            let mut next_hubs = self.spmv_forward(&next_auth)?;
            normalize_l2_inplace(&mut next_hubs);

            let dh: f32 = next_hubs
                .par_iter()
                .zip(hubs.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            let da: f32 = next_auth
                .par_iter()
                .zip(auth.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            residual = dh + da;
            hubs = next_hubs;
            auth = next_auth;
            if residual <= tol {
                break;
            }
        }

        Ok(HitsResult {
            hubs: quota.take_buffer(hubs)?,
            authorities: quota.take_buffer(auth)?,
            iterations: executed_iters,
            residual_l1: residual,
        })
    }

    /// Zero-edge $O(N \cdot D)$ incoming Eigenvector Centrality ($s \propto W^\top s$).
    pub fn eigenvector_centrality(&self, max_iters: u32, tol: f32) -> Result<PageRankResult> {
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = tg_core::process_budget().reserve_output::<f32>(n)?;
        let mut cur = vec![1.0 / (n as f32).sqrt(); n];
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 1..=max_iters.max(1) {
            executed_iters = iter;
            let mut next = self.spmv_transpose(&cur)?;
            normalize_l2_inplace(&mut next);
            residual = next
                .par_iter()
                .zip(cur.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            cur = next;
            if residual <= tol {
                break;
            }
        }

        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations: executed_iters,
            residual_l1: residual,
        })
    }

    /// Zero-edge $O(N \cdot D)$ attenuated Katz Centrality ($s^{(t+1)} = \alpha W^\top s^{(t)} + \beta$, L2-normalized).
    pub fn katz_centrality(
        &self,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
            return Err(Error::InvalidArgument(
                "Katz alpha must be > 0 and finite, beta must be finite".into(),
            ));
        }
        let n = self.num_nodes;
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let output = tg_core::process_budget().reserve_output::<f32>(n)?;
        let mut cur = vec![0.0_f32; n];
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 1..=max_iters.max(1) {
            executed_iters = iter;
            let walk = self.spmv_transpose(&cur)?;
            let next: Vec<f32> = walk.into_par_iter().map(|w| alpha * w + beta).collect();
            residual = next
                .par_iter()
                .zip(cur.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum();
            cur = next;
            if residual <= tol {
                break;
            }
        }
        normalize_l2_inplace(&mut cur);
        Ok(PageRankResult {
            scores: output.into_buffer(cur)?,
            iterations: executed_iters,
            residual_l1: residual,
        })
    }

    /// Multi-channel feature diffusion $H^{(t+1)} = (1 - \alpha) H^{(0)} + \alpha D_{\text{out}}^{-1} W H^{(t)}$
    /// over `num_nodes x channels` node signals in $O(\text{steps} \cdot N \cdot D \cdot C)$.
    pub fn diffuse(
        &self,
        signal: &[f32],
        channels: usize,
        alpha: f32,
        steps: u32,
    ) -> Result<Vec<f32>> {
        let c = channels.max(1);
        let n = self.num_nodes;
        if signal.len() != n * c {
            return Err(Error::InvalidArgument(format!(
                "signal length {} != num_nodes ({}) * channels ({})",
                signal.len(),
                n,
                c
            )));
        }
        if !(0.0..=1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(
                "diffuse alpha must lie in [0.0, 1.0]".into(),
            ));
        }
        if n == 0 || steps == 0 {
            return Ok(signal.to_vec());
        }

        let mut cur_ch: Vec<Vec<f32>> = (0..c)
            .map(|ch| (0..n).map(|u| signal[u * c + ch]).collect())
            .collect();
        let init_ch = cur_ch.clone();

        for _ in 0..steps {
            for ch in 0..c {
                let fwd = self.spmv_forward(&cur_ch[ch])?;
                for u in 0..n {
                    let d_out = self.out_weight_sums[u];
                    let avg = if d_out > 1e-30 { fwd[u] / d_out } else { 0.0 };
                    cur_ch[ch][u] = (1.0 - alpha) * init_ch[ch][u] + alpha * avg;
                }
            }
        }

        let mut out = vec![0.0_f32; n * c];
        for u in 0..n {
            for ch in 0..c {
                out[u * c + ch] = cur_ch[ch][u];
            }
        }
        Ok(out)
    }

    /// Materialize the explicit Top-$K$ [`Graph`] (retaining up to `top_k` highest-weight outgoing edges
    /// $\ge \text{threshold\_tau}$ per vertex) without allocating an $N \times N$ matrix.
    pub fn materialize_topk(&self, top_k: usize, threshold_tau: f32) -> Result<Graph> {
        if top_k == 0 {
            return Err(Error::InvalidArgument("top_k must be >= 1".into()));
        }
        let n = self.num_nodes;
        if n == 0 {
            return Ok(Graph::from_csr(CsrGraph::new(
                0,
                vec![0],
                Vec::new(),
                Vec::new(),
            )?));
        }
        let d = self.dim;
        let mut ws = TopKHeapWorkspace::new(0, n, top_k)?;
        let (entries, lengths) = ws.row_slices_mut();
        entries
            .par_chunks_mut(top_k)
            .zip(lengths.par_iter_mut())
            .enumerate()
            .for_each(|(u, (row_heap, row_len))| {
                let pu = &self.phi[(u * d)..((u + 1) * d)];
                let u_u32 = u as u32;
                for v in 0..n {
                    if u == v {
                        continue;
                    }
                    let qv = &self.psi[(v * d)..((v + 1) * d)];
                    let mut s = 0.0_f32;
                    for (&a, &b) in pu.iter().zip(qv.iter()) {
                        s += a * b;
                    }
                    if s >= threshold_tau && s.is_finite() {
                        update_row_topk_heap_inplace(
                            top_k,
                            row_heap,
                            row_len,
                            u_u32,
                            v as u32,
                            s,
                            threshold_tau,
                        );
                    }
                }
            });
        let mut csr = ws.into_csr_tile()?;
        if self.symmetric {
            csr = csr.to_undirected()?;
        } else {
            csr.directed = true;
        }
        csr.node_names.clone_from(&self.node_names);
        Ok(Graph::from_csr(csr))
    }
}

trait UnzipVecSum {
    fn into_vec_and_sum(self) -> (Vec<f32>, f64);
}

impl UnzipVecSum for (Vec<f32>, Vec<f64>) {
    fn into_vec_and_sum(self) -> (Vec<f32>, f64) {
        let sum: f64 = self.1.into_iter().sum();
        (self.0, sum)
    }
}

fn reduce_latent_weighted_sum(factors: &[f32], x: &[f32], n: usize, d: usize) -> Vec<f64> {
    let chunk = 512_usize;
    let num_chunks = n.div_ceil(chunk);
    let partials: Vec<Vec<f64>> = (0..num_chunks)
        .into_par_iter()
        .map(|cid| {
            let s = cid * chunk;
            let e = (s + chunk).min(n);
            let mut acc = vec![0.0_f64; d];
            for i in s..e {
                let xi = x[i] as f64;
                if xi == 0.0 {
                    continue;
                }
                let row = &factors[(i * d)..((i + 1) * d)];
                for k in 0..d {
                    acc[k] += (row[k] as f64) * xi;
                }
            }
            acc
        })
        .collect();
    let mut total = vec![0.0_f64; d];
    for part in partials {
        for k in 0..d {
            total[k] += part[k];
        }
    }
    total
}

fn normalize_l2_inplace(v: &mut [f32]) {
    let norm_sq: f64 = v.par_iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 1e-24 && norm_sq.is_finite() {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        v.par_iter_mut().for_each(|x| *x *= inv);
    } else {
        v.fill(0.0);
    }
}

fn apply_feature_map(
    num_nodes: usize,
    raw_dim: usize,
    raw: &[f32],
    map: &ImplicitFeatureMap,
) -> Result<(usize, Vec<f32>)> {
    match map {
        ImplicitFeatureMap::Identity => {
            for &v in raw {
                if !v.is_finite() || v < -1e-7 {
                    return Err(Error::InvalidArgument(
                        "ImplicitFeatureMap::Identity requires finite non-negative factor entries (use ShiftedCosine, ReluNormalized, or PositiveRandomRbf for signed embeddings)"
                            .into(),
                    ));
                }
            }
            Ok((raw_dim, raw.iter().map(|&v| v.max(0.0)).collect()))
        }
        ImplicitFeatureMap::ReluNormalized => {
            let mut out = vec![0.0_f32; num_nodes * raw_dim];
            out.par_chunks_mut(raw_dim)
                .enumerate()
                .for_each(|(u, dst)| {
                    let src = &raw[(u * raw_dim)..((u + 1) * raw_dim)];
                    let mut norm_sq = 0.0_f64;
                    for d in 0..raw_dim {
                        let r = src[d].max(0.0);
                        dst[d] = r;
                        norm_sq += (r as f64) * (r as f64);
                    }
                    if norm_sq > 1e-24 {
                        let inv = (1.0 / norm_sq.sqrt()) as f32;
                        for x in dst.iter_mut() {
                            *x *= inv;
                        }
                    }
                });
            Ok((raw_dim, out))
        }
        ImplicitFeatureMap::ShiftedCosine => {
            let out_dim = raw_dim + 1;
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut out = vec![0.0_f32; num_nodes * out_dim];
            out.par_chunks_mut(out_dim)
                .enumerate()
                .for_each(|(u, dst)| {
                    let src = &raw[(u * raw_dim)..((u + 1) * raw_dim)];
                    let norm_sq: f64 = src.iter().map(|&x| (x as f64) * (x as f64)).sum();
                    if norm_sq > 1e-24 {
                        let scale = inv_sqrt2 / (norm_sq.sqrt() as f32);
                        dst[0] = inv_sqrt2;
                        for d in 0..raw_dim {
                            dst[d + 1] = src[d] * scale;
                        }
                    }
                });
            Ok((out_dim, out))
        }
        ImplicitFeatureMap::PositiveRandomRbf {
            out_dim,
            gamma,
            seed,
        } => {
            let m = (*out_dim).max(4);
            if *gamma <= 0.0 || !gamma.is_finite() {
                return Err(Error::InvalidArgument(
                    "PositiveRandomRbf gamma must be > 0 and finite".into(),
                ));
            }
            // Generate deterministic standard normal projection matrix `omega` (m x raw_dim) via Box-Muller:
            let mut rng = *seed ^ 0xA5A5_5A5A_F0F0_0F0F;
            let mut next_u01 = || -> f64 {
                rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (((z >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64)
            };
            let mut omega = Vec::with_capacity(m * raw_dim);
            while omega.len() < m * raw_dim {
                let u1 = next_u01().clamp(1e-15, 1.0 - 1e-15);
                let u2 = next_u01();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::f64::consts::PI * u2;
                omega.push((r * theta.cos()) as f32);
                if omega.len() < m * raw_dim {
                    omega.push((r * theta.sin()) as f32);
                }
            }

            let scale_dot = (2.0 * (*gamma as f64)).sqrt() as f32;
            let norm_m = 1.0 / (m as f32).sqrt();
            let mut out = vec![0.0_f32; num_nodes * m];
            out.par_chunks_mut(m).enumerate().for_each(|(u, dst)| {
                let src = &raw[(u * raw_dim)..((u + 1) * raw_dim)];
                let norm_sq: f32 = src.iter().map(|&x| x * x).sum();
                let base_shift = -2.0 * (*gamma) * norm_sq;
                for j in 0..m {
                    let w_row = &omega[(j * raw_dim)..((j + 1) * raw_dim)];
                    let mut dot = 0.0_f32;
                    for d in 0..raw_dim {
                        dot += w_row[d] * src[d];
                    }
                    let arg = (scale_dot * dot + base_shift).clamp(-80.0, 40.0);
                    dst[j] = norm_m * arg.exp();
                }
            });
            Ok((m, out))
        }
    }
}
