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
use tg_core::{CsrGraph, Error, Result, ResultBuffer, Workspace, WorkspaceBuffer};

use crate::builtin::ensure_builtin_backends;
use crate::graph_handle::Graph;

/// Zero-edge $O(N \cdot D)$ factorized operator graph ($W_{u \to v} = \langle \phi_u, \psi_v \rangle$, $W_{uu} = 0$).
#[derive(Debug, Clone)]
pub struct ImplicitGraph {
    num_nodes: usize,
    dim: usize,
    symmetric: bool,
    /// Row-major source/query factors $\Phi \in \mathbb{R}_+^{N \times D}$.
    phi: Arc<ResultBuffer<f32>>,
    /// Row-major target/key factors $\Psi \in \mathbb{R}_+^{N \times D}$ (`Arc::ptr_eq(&phi, &psi)` when symmetric).
    psi: Arc<ResultBuffer<f32>>,
    /// Exact self-loop inner products $\text{diag}[u] = \langle \phi_u, \psi_u \rangle$.
    diag_self: Arc<ResultBuffer<f32>>,
    /// Exact zero-self-loop virtual outgoing strength $d_u^{\text{out}} = \sum_{v \neq u} \langle \phi_u, \psi_v \rangle$.
    out_weight_sums: Arc<ResultBuffer<f32>>,
    /// Exact zero-self-loop virtual incoming strength $d_v^{\text{in}} = \sum_{u \neq v} \langle \phi_u, \psi_v \rangle$.
    in_weight_sums: Arc<ResultBuffer<f32>>,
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
        let elements = num_nodes.checked_mul(raw_dim).ok_or_else(factor_overflow)?;
        if query_factors.len() != elements {
            return Err(Error::InvalidArgument(format!(
                "query_factors length {} != num_nodes ({}) * dim ({})",
                query_factors.len(),
                num_nodes,
                raw_dim
            )));
        }
        if let Some(kf) = key_factors
            && kf.len() != elements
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
        let phi = Arc::new(phi_vec.into_result()?);
        let (symmetric, psi) = match key_factors {
            None => (true, Arc::clone(&phi)),
            Some(kf) => {
                let (_, psi_vec) = apply_feature_map(num_nodes, raw_dim, kf, &feature_map)?;
                (false, Arc::new(psi_vec.into_result()?))
            }
        };

        let ws = Workspace::local();
        let mut sum_phi = ws.alloc_filled(eff_dim, 0.0_f64)?;
        let mut sum_psi = ws.alloc_filled(eff_dim, 0.0_f64)?;
        for u in 0..num_nodes {
            let pu = &phi[(u * eff_dim)..((u + 1) * eff_dim)];
            let qu = &psi[(u * eff_dim)..((u + 1) * eff_dim)];
            for d in 0..eff_dim {
                sum_phi[d] += pu[d] as f64;
                sum_psi[d] += qu[d] as f64;
            }
        }

        let mut diag_self = ws.alloc_filled(num_nodes, 0.0_f32)?;
        let mut out_weight_sums = ws.alloc_filled(num_nodes, 0.0_f32)?;
        let mut in_weight_sums = ws.alloc_filled(num_nodes, 0.0_f32)?;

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
            diag_self: Arc::new(diag_self.into_result()?),
            out_weight_sums: Arc::new(out_weight_sums.into_result()?),
            in_weight_sums: Arc::new(in_weight_sums.into_result()?),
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
        self.spmv(x, &self.psi, &self.phi)
    }

    /// Transpose product, with the self-loop diagonal removed.
    pub fn spmv_transpose(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.spmv(x, &self.phi, &self.psi)
    }

    fn spmv(&self, x: &[f32], from: &[f32], to: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "vector length {} != num_nodes {}",
                x.len(),
                self.num_nodes
            )));
        }
        let ws = Workspace::local();
        let mut out = ws.alloc_filled(self.num_nodes, 0.0_f32)?;
        let mut partials = self.latent_scratch(&ws)?;
        self.spmv_into(from, to, x, &mut out, &mut partials);
        Ok(out.into_column())
    }

    // One partial per block, reused across iterations in deterministic block order.
    const BLOCK_NODES: usize = 512;

    fn latent_scratch(&self, ws: &Workspace) -> Result<WorkspaceBuffer<f64>> {
        let blocks = self.num_nodes.div_ceil(Self::BLOCK_NODES);
        let slots = blocks
            .checked_mul(self.dim)
            .ok_or_else(|| Error::InvalidArgument("latent scratch size overflow".into()))?;
        ws.alloc_filled(slots, 0.)
    }

    /// Compute to * (from^T * x) without constructing an adjacency matrix.
    fn spmv_into(
        &self,
        from: &[f32],
        to: &[f32],
        x: &[f32],
        out: &mut [f32],
        partials: &mut [f64],
    ) {
        if x.is_empty() {
            return;
        }
        let d = self.dim;
        partials
            .par_chunks_mut(d)
            .zip(x.par_chunks(Self::BLOCK_NODES))
            .enumerate()
            .for_each(|(block, (acc, values))| {
                acc.fill(0.);
                let base = block * Self::BLOCK_NODES;
                for (i, &value) in values.iter().enumerate() {
                    if value == 0.0 {
                        continue;
                    }
                    let offset = (base + i) * d;
                    for (sum, &factor) in acc.iter_mut().zip(&from[offset..offset + d]) {
                        *sum += f64::from(factor) * f64::from(value);
                    }
                }
            });
        let (total, others) = partials.split_at_mut(d);
        for part in others.chunks_exact(d) {
            for (sum, &value) in total.iter_mut().zip(part) {
                *sum += value;
            }
        }
        out.par_iter_mut().enumerate().for_each(|(i, value)| {
            let row = &to[i * d..(i + 1) * d];
            let dot: f64 = row
                .iter()
                .zip(total.iter())
                .map(|(&a, &b)| f64::from(a) * b)
                .sum();
            *value = (dot as f32) - self.diag_self[i] * x[i];
        });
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
        let ws = Workspace::local();

        let teleport = if let Some(seed_ids) = seeds {
            let mut tp = ws.alloc_filled(n, 0.0_f32)?;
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
            Some(tp) => ws.copy(tp)?,
            None => ws.alloc_filled(n, 1.0 / (n as f32))?,
        };
        let mut scaled = ws.alloc_filled(n, 0.0_f32)?;
        let mut walk = ws.alloc_filled(n, 0.0_f32)?;
        let mut partials = self.latent_scratch(&ws)?;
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

            self.spmv_into(&self.phi, &self.psi, &scaled, &mut walk, &mut partials);
            let base = (1.0 - alpha) + alpha * (dangling_sum as f32);
            let uni_base = base / (n as f32);

            // Update the admitted score column directly. A fresh Rayon collection
            // can grow beyond n slots even when the iterator has exactly n items.
            let l1: f64 = cur
                .par_iter_mut()
                .enumerate()
                .map(|(v, score)| {
                    let tp_term = match &teleport {
                        Some(tp) => base * tp[v],
                        None => uni_base,
                    };
                    let next = tp_term + alpha * walk[v];
                    let diff = (next - *score).abs();
                    *score = next;
                    f64::from(diff)
                })
                .sum();
            residual = l1 as f32;
            if residual <= tol_l1 {
                break;
            }
        }

        Ok(PageRankResult {
            scores: cur.into_result()?,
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
        let ws = Workspace::local();
        let init = 1.0 / (n as f32).sqrt();
        let mut hubs = ws.alloc_filled(n, init)?;
        let mut auth = ws.alloc_filled(n, init)?;
        let mut next = ws.alloc_filled(n, 0.0_f32)?;
        let mut partials = self.latent_scratch(&ws)?;
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 1..=max_iters.max(1) {
            executed_iters = iter;
            self.spmv_into(&self.phi, &self.psi, &hubs, &mut next, &mut partials);
            normalize_l2_inplace(&mut next);
            let da = l1_distance(&next, &auth);
            std::mem::swap(&mut auth, &mut next);

            self.spmv_into(&self.psi, &self.phi, &auth, &mut next, &mut partials);
            normalize_l2_inplace(&mut next);
            residual = l1_distance(&next, &hubs) + da;
            std::mem::swap(&mut hubs, &mut next);
            if residual <= tol {
                break;
            }
        }

        Ok(HitsResult {
            hubs: hubs.into_result()?,
            authorities: auth.into_result()?,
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
        let ws = Workspace::local();
        let mut cur = ws.alloc_filled(n, 1.0 / (n as f32).sqrt())?;
        let mut next = ws.alloc_filled(n, 0.0_f32)?;
        let mut partials = self.latent_scratch(&ws)?;
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 1..=max_iters.max(1) {
            executed_iters = iter;
            self.spmv_into(&self.phi, &self.psi, &cur, &mut next, &mut partials);
            normalize_l2_inplace(&mut next);
            residual = l1_distance(&next, &cur);
            std::mem::swap(&mut cur, &mut next);
            if residual <= tol {
                break;
            }
        }

        Ok(PageRankResult {
            scores: cur.into_result()?,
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
        let ws = Workspace::local();
        let mut cur = ws.alloc_filled(n, 0.0_f32)?;
        let mut walk = ws.alloc_filled(n, 0.0_f32)?;
        let mut partials = self.latent_scratch(&ws)?;
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        for iter in 1..=max_iters.max(1) {
            executed_iters = iter;
            self.spmv_into(&self.phi, &self.psi, &cur, &mut walk, &mut partials);
            residual = cur
                .par_iter_mut()
                .zip(walk.par_iter())
                .map(|(score, &w)| {
                    let next = alpha * w + beta;
                    let diff = (next - *score).abs();
                    *score = next;
                    diff
                })
                .sum();
            if residual <= tol {
                break;
            }
        }
        normalize_l2_inplace(&mut cur);
        Ok(PageRankResult {
            scores: cur.into_result()?,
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
        if n.checked_mul(c) != Some(signal.len()) {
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
        let ws = Workspace::local();
        if n == 0 || steps == 0 {
            return Ok(ws.copy(signal)?.into_column());
        }
        let mut out = ws.alloc_filled(signal.len(), 0.0_f32)?;
        let mut cur = ws.alloc_filled(n, 0.0_f32)?;
        let mut fwd = ws.alloc_filled(n, 0.0_f32)?;
        let mut partials = self.latent_scratch(&ws)?;
        for ch in 0..c {
            for u in 0..n {
                cur[u] = signal[u * c + ch];
            }
            for _ in 0..steps {
                self.spmv_into(&self.psi, &self.phi, &cur, &mut fwd, &mut partials);
                for u in 0..n {
                    let degree = self.out_weight_sums[u];
                    let avg = if degree > 1e-30 { fwd[u] / degree } else { 0.0 };
                    cur[u] = (1.0 - alpha) * signal[u * c + ch] + alpha * avg;
                }
            }
            for u in 0..n {
                out[u * c + ch] = cur[u];
            }
        }
        Ok(out.into_column())
    }

    /// Materialize the explicit Top-$K$ [`Graph`] (retaining up to `top_k` highest-weight outgoing edges
    /// $\ge \text{threshold\_tau}$ per vertex) without allocating an $N \times N$ matrix.
    pub fn materialize_topk(&self, top_k: usize, threshold_tau: f32) -> Result<Graph> {
        if top_k == 0 {
            return Err(Error::InvalidArgument("top_k must be >= 1".into()));
        }
        let n = self.num_nodes;
        if n == 0 {
            return Ok(Graph::from_csr(CsrGraph::from_edges(Some(0), &[], true)?));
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

fn l1_distance(a: &[f32], b: &[f32]) -> f32 {
    a.par_iter()
        .zip(b.par_iter())
        .map(|(&a, &b)| (a - b).abs())
        .sum()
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

fn factor_overflow() -> Error {
    Error::InvalidArgument("implicit factor shape overflow".into())
}

fn apply_feature_map(
    num_nodes: usize,
    raw_dim: usize,
    raw: &[f32],
    map: &ImplicitFeatureMap,
) -> Result<(usize, WorkspaceBuffer<f32>)> {
    let ws = Workspace::local();
    let matrix = |cols| {
        ws.alloc_filled(
            num_nodes.checked_mul(cols).ok_or_else(factor_overflow)?,
            0.0f32,
        )
    };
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
            Ok((raw_dim, ws.collect(raw.iter().map(|&v| v.max(0.0)))?))
        }
        ImplicitFeatureMap::ReluNormalized => {
            let mut out = matrix(raw_dim)?;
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
            let out_dim = raw_dim.checked_add(1).ok_or_else(factor_overflow)?;
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut out = matrix(out_dim)?;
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
            let omega_len = m.checked_mul(raw_dim).ok_or_else(factor_overflow)?;
            let mut omega = ws.with_capacity(omega_len)?;
            while omega.len() < omega_len {
                let u1 = next_u01().clamp(1e-15, 1.0 - 1e-15);
                let u2 = next_u01();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::f64::consts::PI * u2;
                omega.push((r * theta.cos()) as f32)?;
                if omega.len() < omega_len {
                    omega.push((r * theta.sin()) as f32)?;
                }
            }

            let scale_dot = (2.0 * (*gamma as f64)).sqrt() as f32;
            let norm_m = 1.0 / (m as f32).sqrt();
            let mut out = matrix(m)?;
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
