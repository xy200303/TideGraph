//! Edge-support triangle peeling (`compute_k_truss_cpu`).

use crate::projection::SimpleUndirCsr;
use rayon::prelude::*;
use std::cmp::Ordering;
use tg_backend::{KTrussResult, TrussEdge};
use tg_core::{CsrGraph, Result};

// ============================================================================
// 5. WANG-CHENG BIN-SORT K-TRUSS DECOMPOSITION (`k_truss`)
// ============================================================================

/// Exact $O(|E|^{1.5})$ triangle-support edge peeling (`k_truss`) over sorted symmetric CSR
/// with direct $O(1)$ slot-to-edge-ID cross-indexing (zero HashMaps and zero binary searches).
pub fn compute_k_truss_cpu(graph: &CsrGraph) -> Result<KTrussResult> {
    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let ws = graph.workspace();
    let n = sym.num_nodes;
    let m = sym.indices.len() / 2;
    if m == 0 {
        return Ok(KTrussResult {
            max_truss: 0,
            edges: Default::default(),
        });
    }

    // Assign canonical undirected edge IDs `0..m` to `(u < v)` pairs and cross-link both symmetric slots:
    let mut canon_edges = ws.with_capacity::<(u32, u32)>(m)?;
    let mut slot_edge_id = ws.alloc_filled(sym.indices.len(), 0_usize)?;
    // Temporary per-vertex cursor tracking where reverse `(v > u)` slots sit:
    let mut rev_cursor = ws.copy(&sym.indptr[..n])?;

    for u in 0..n {
        let u_u32 = u as u32;
        for pos in sym.indptr[u]..sym.indptr[u + 1] {
            let v_u32 = sym.indices[pos];
            if u_u32 < v_u32 {
                let eid = canon_edges.len();
                canon_edges.push((u_u32, v_u32))?;
                slot_edge_id[pos] = eid;
                // Because `u` increases monotonically and `v`'s row is sorted ascending,
                // the matching `(v -> u)` entry in `v`'s row is the exact next slot `rev_cursor[v]`!
                let v = v_u32 as usize;
                let rpos = rev_cursor[v];
                slot_edge_id[rpos] = eid;
                rev_cursor[v] += 1;
            }
        }
    }

    // Parallel initial triangle support count `sup[eid]` via sorted two-pointer intersection:
    let mut sup = ws.alloc_filled(m, 0usize)?;
    sup.par_iter_mut()
        .zip(canon_edges.par_iter())
        .for_each(|(out, &(u_u32, v_u32))| {
            let row_u = sym.neighbors(u_u32 as usize);
            let row_v = sym.neighbors(v_u32 as usize);
            let (mut i, mut j) = (0_usize, 0_usize);
            let mut cnt = 0_usize;
            while i < row_u.len() && j < row_v.len() {
                match row_u[i].cmp(&row_v[j]) {
                    Ordering::Equal => {
                        cnt += 1;
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                }
            }
            *out = cnt;
        });

    let max_sup = sup.iter().copied().max().unwrap_or(0);
    let mut bin_counts = ws.alloc_filled(max_sup + 1, 0_usize)?;
    for &s in &sup {
        bin_counts[s] += 1;
    }
    let mut bin_start = ws.alloc_filled(max_sup + 1, 0_usize)?;
    let mut start = 0_usize;
    for s in 0..=max_sup {
        bin_start[s] = start;
        start += bin_counts[s];
    }

    let mut order = ws.alloc_filled(m, 0_usize)?;
    let mut pos_in_order = ws.alloc_filled(m, 0_usize)?;
    let mut write_ptr = ws.copy(&bin_start)?;
    for (eid, &s) in sup.iter().enumerate() {
        let p = write_ptr[s];
        order[p] = eid;
        pos_in_order[eid] = p;
        write_ptr[s] += 1;
    }

    let mut alive = ws.alloc_filled(m, true)?;
    let mut max_peeled_sup = 0_usize;

    let dec_support = |target_eid: usize,
                       cur_k: usize,
                       sup: &mut [usize],
                       bin_start: &mut [usize],
                       order: &mut [usize],
                       pos_in_order: &mut [usize]| {
        let s = sup[target_eid];
        if s > cur_k {
            let pe = pos_in_order[target_eid];
            let pw = bin_start[s];
            let swap_eid = order[pw];
            if target_eid != swap_eid {
                order[pe] = swap_eid;
                order[pw] = target_eid;
                pos_in_order[swap_eid] = pe;
                pos_in_order[target_eid] = pw;
            }
            bin_start[s] += 1;
            sup[target_eid] = s - 1;
        }
    };

    for idx in 0..m {
        let eid = order[idx];
        let cur_s = sup[eid];
        if cur_s > max_peeled_sup {
            max_peeled_sup = cur_s;
        }
        alive[eid] = false;

        let (u_u32, v_u32) = canon_edges[eid];
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        let (mut pu, eu) = (sym.indptr[u], sym.indptr[u + 1]);
        let (mut pv, ev) = (sym.indptr[v], sym.indptr[v + 1]);

        while pu < eu && pv < ev {
            match sym.indices[pu].cmp(&sym.indices[pv]) {
                Ordering::Equal => {
                    let e_uw = slot_edge_id[pu];
                    let e_vw = slot_edge_id[pv];
                    if alive[e_uw] && alive[e_vw] {
                        dec_support(
                            e_uw,
                            cur_s,
                            &mut sup,
                            &mut bin_start,
                            &mut order,
                            &mut pos_in_order,
                        );
                        dec_support(
                            e_vw,
                            cur_s,
                            &mut sup,
                            &mut bin_start,
                            &mut order,
                            &mut pos_in_order,
                        );
                    }
                    pu += 1;
                    pv += 1;
                }
                Ordering::Less => pu += 1,
                Ordering::Greater => pv += 1,
            }
        }
    }

    let edges = ws
        .collect(
            canon_edges
                .iter()
                .copied()
                .zip(sup.iter().copied())
                .map(|((src, dst), s)| TrussEdge {
                    src,
                    dst,
                    trussness: (s + 2) as u32,
                }),
        )?
        .into_column();

    Ok(KTrussResult {
        max_truss: (max_peeled_sup + 2) as u32,
        edges,
    })
}
