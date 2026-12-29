//! Brute-force exact Jaccard oracle and CSR / float-vector equality assertions.
#![allow(unused_imports)]

use std::cmp::Ordering;

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, BuildOpts, CsrGraph,
    Engine, Error, FeatureSet, GraphView, PageRankResult, QualityObjective, Support,
    UNREACHABLE_HOP, WorkerServer,
};

pub(super) fn brute_force_jaccard_reference(
    fs: &FeatureSet,
    top_k: usize,
    threshold_tau: f32,
) -> CsrGraph {
    let bi = fs.try_as_raw().unwrap();
    let n = bi.num_nodes;
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    indptr.push(0_i64);

    for u in 0..n {
        let set_u = bi.as_node_entities(u).unwrap();
        let w_u = bi.node_weight_sums[u];
        let mut cands: Vec<(u32, f32)> = Vec::new();

        for v in 0..n {
            if u == v {
                continue;
            }
            let set_v = bi.as_node_entities(v).unwrap();
            let w_v = bi.node_weight_sums[v];

            let mut inter = 0.0_f32;
            let (mut i, mut j) = (0, 0);
            while i < set_u.len() && j < set_v.len() {
                match set_u[i].cmp(&set_v[j]) {
                    Ordering::Equal => {
                        inter += bi.idf_weights[set_u[i] as usize];
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                }
            }
            if inter <= 0.0 {
                continue;
            }
            let sim = (inter / (w_u + w_v - inter)).min(1.0);
            if sim >= threshold_tau {
                cands.push((v as u32, sim));
            }
        }

        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands.truncate(top_k);
        // Canonical row order: ascending destination ID for O(log d) binary search.
        cands.sort_unstable_by_key(|&(dst, _)| dst);

        for (dst, w) in cands {
            indices.push(dst);
            weights.push(w);
        }
        indptr.push(indices.len() as i64);
    }

    CsrGraph::new(n, indptr, indices, weights).unwrap()
}

pub(super) fn assert_csr_graphs_equal(a: &CsrGraph, b: &CsrGraph, label: &str) {
    assert_eq!(a.num_nodes, b.num_nodes, "{}: num_nodes mismatch", label);
    assert_eq!(a.indptr, b.indptr, "{}: indptr mismatch", label);
    assert_eq!(a.indices, b.indices, "{}: neighbor indices mismatch", label);
    for (idx, (&wa, &wb)) in a.weights.iter().zip(b.weights.iter()).enumerate() {
        assert!(
            (wa - wb).abs() <= 1e-5,
            "{}: weight mismatch at edge {}: {} vs {}",
            label,
            idx,
            wa,
            wb
        );
    }
}

pub(super) fn assert_f32_slices_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{}: slice length mismatch", label);
    for (i, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
        if xa.is_infinite() && xb.is_infinite() {
            continue;
        }
        assert!(
            (xa - xb).abs() <= tol,
            "{}: value mismatch at index {}: {} vs {} (tol={})",
            label,
            i,
            xa,
            xb,
            tol
        );
    }
}
