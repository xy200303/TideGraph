//! Portable `RoaringBitmap` node-mask serialization and zero-copy masked graph traversal / retrieval.
//!
//! Uses the standard portable 32-bit Roaring serialization format (`RoaringBitmap::deserialize_from`
//! / `serialize_into`), byte-for-byte compatible with PostgreSQL `pg_roaringbitmap` (`rb_to_bytes`),
//! Go `github.com/RoaringBitmap/roaring`, Python `pyroaring`, and C/C++ `CRoaring`.

use std::collections::VecDeque;

use ahash::AHashMap;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::catalog::{CsrChunk, DiskGraphCatalog};
use crate::dynamic::DeltaOverlay;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;

/// Unreachable hop sentinel matching `tg_backend::UNREACHABLE_HOP`.
pub const UNREACHABLE_MASKED_HOP: u32 = u32::MAX;

/// Serialize a slice of `u32` vertex IDs into standard portable `RoaringBitmap` bytes.
pub fn encode_roaring_bitmap(nodes: &[u32]) -> Result<Vec<u8>> {
    let mut bm = RoaringBitmap::new();
    for &u in nodes {
        bm.insert(u);
    }
    let mut out = Vec::with_capacity(bm.serialized_size());
    bm.serialize_into(&mut out).map_err(|e| {
        Error::InvalidArgument(format!("failed to serialize portable RoaringBitmap: {}", e))
    })?;
    Ok(out)
}

/// Deserialize standard portable `RoaringBitmap` bytes into a [`RoaringBitmap`].
pub fn decode_roaring_bitmap(roaring_bytes: &[u8]) -> Result<RoaringBitmap> {
    if roaring_bytes.is_empty() {
        return Err(Error::InvalidArgument(
            "portable RoaringBitmap byte slice must not be empty".into(),
        ));
    }
    RoaringBitmap::deserialize_from(roaring_bytes).map_err(|e| {
        Error::InvalidArgument(format!(
            "invalid portable RoaringBitmap bytes ({} bytes): {}",
            roaring_bytes.len(),
            e
        ))
    })
}

/// Deserialize standard portable `RoaringBitmap` bytes into sorted `u32` vertex IDs.
pub fn decode_roaring_nodes(roaring_bytes: &[u8]) -> Result<Vec<u32>> {
    let bm = decode_roaring_bitmap(roaring_bytes)?;
    Ok(bm.iter().collect())
}

#[inline]
fn keep_nodes_within(bm: &RoaringBitmap, num_nodes: usize) -> Vec<u32> {
    let limit = num_nodes.min(u32::MAX as usize) as u32;
    bm.iter().take_while(|&u| u < limit).collect()
}

/// Extract the induced [`CsrGraph`] over allowed vertices in `bm` (`u < csr.num_nodes`).
pub fn filter_csr_roaring(csr: &CsrGraph, bm: &RoaringBitmap) -> Result<CsrGraph> {
    let keep = keep_nodes_within(bm, csr.num_nodes);
    csr.induced_subgraph(&keep)
}

/// Extract the induced [`CsrGraph`] over allowed vertices in `bm` from `base + delta` without
/// compacting the full base CSR.
pub fn filter_delta_roaring(
    base: &CsrGraph,
    delta: &DeltaOverlay,
    bm: &RoaringBitmap,
) -> Result<CsrGraph> {
    let keep = keep_nodes_within(bm, delta.effective_num_nodes(base));
    delta.induced_subgraph(base, &keep)
}

/// Extract the induced [`CsrGraph`] over allowed vertices in `bm` from a `< 1 MB` [`DiskGraphCatalog`],
/// reading only disk partition chunks that contain at least one allowed vertex.
pub fn filter_catalog_roaring(catalog: &DiskGraphCatalog, bm: &RoaringBitmap) -> Result<CsrGraph> {
    let keep = keep_nodes_within(bm, catalog.num_nodes);
    let sub_n = keep.len();
    if sub_n == 0 {
        return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), catalog.directed);
    }

    let mut old_to_new: AHashMap<u32, u32> = AHashMap::with_capacity(sub_n);
    for (new_id, &old_id) in keep.iter().enumerate() {
        old_to_new.insert(old_id, new_id as u32);
    }

    let mut indptr = Vec::with_capacity(sub_n + 1);
    indptr.push(0_i64);
    let mut indices = Vec::new();
    let mut weights = Vec::new();

    let mut current_chunk_idx: Option<usize> = None;
    let mut current_chunk: Option<CsrChunk> = None;

    for &old_u in &keep {
        let u_usize = old_u as usize;
        let c_idx = u_usize / catalog.chunk_nodes;
        if current_chunk_idx != Some(c_idx) {
            current_chunk = Some(catalog.read_chunk(c_idx)?);
            current_chunk_idx = Some(c_idx);
        }
        if let Some(ref chunk) = current_chunk {
            let (nbrs, wts) = chunk.neighbors_of_global(u_usize);
            let start_out = indices.len();
            for (pos, &old_v) in nbrs.iter().enumerate() {
                if let Some(&new_v) = old_to_new.get(&old_v) {
                    indices.push(new_v);
                    weights.push(wts[pos]);
                }
            }
            if indices.len() - start_out > 1 {
                let mut pairs: Vec<(u32, f32)> = indices[start_out..]
                    .iter()
                    .copied()
                    .zip(weights[start_out..].iter().copied())
                    .collect();
                pairs.sort_unstable_by_key(|&(v, _)| v);
                for (k, (v, w)) in pairs.into_iter().enumerate() {
                    indices[start_out + k] = v;
                    weights[start_out + k] = w;
                }
            }
        }
        indptr.push(indices.len() as i64);
    }

    let sub_names = catalog.load_node_names()?.map(|names| {
        keep.iter()
            .map(|&old_id| names[old_id as usize].clone())
            .collect()
    });

    CsrGraph::new_with_direction(sub_n, indptr, indices, weights, catalog.directed)?
        .with_node_names(sub_names)
}

/// Extract the $k$-hop neighborhood subgraph around `seeds` restricted strictly to vertices in `bm`
/// over an in-memory [`CsrGraph`].
pub fn subgraph_csr_roaring(
    csr: &CsrGraph,
    seeds: &[u32],
    hops: usize,
    bm: &RoaringBitmap,
) -> Result<CsrGraph> {
    let mut visited = AHashMap::<u32, usize>::new();
    let mut queue = VecDeque::<(u32, usize)>::new();

    for &s in seeds {
        if (s as usize) >= csr.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "seed {} exceeds num_nodes {}",
                s, csr.num_nodes
            )));
        }
        if bm.contains(s) && !visited.contains_key(&s) {
            visited.insert(s, 0);
            queue.push_back((s, 0));
        }
    }

    while let Some((u, depth)) = queue.pop_front() {
        if depth >= hops {
            continue;
        }
        let start = csr.indptr[u as usize] as usize;
        let end = csr.indptr[u as usize + 1] as usize;
        for &v in &csr.indices[start..end] {
            if (v as usize) < csr.num_nodes && bm.contains(v) && !visited.contains_key(&v) {
                visited.insert(v, depth + 1);
                queue.push_back((v, depth + 1));
            }
        }
    }

    let keep: Vec<u32> = visited.into_keys().collect();
    csr.induced_subgraph(&keep)
}

/// Extract the $k$-hop neighborhood subgraph around `seeds` restricted strictly to vertices in `bm`
/// over `base + delta` without compacting the base CSR.
pub fn subgraph_delta_roaring(
    base: &CsrGraph,
    delta: &DeltaOverlay,
    seeds: &[u32],
    hops: usize,
    bm: &RoaringBitmap,
) -> Result<CsrGraph> {
    let eff_n = delta.effective_num_nodes(base);
    let mut visited = AHashMap::<u32, usize>::new();
    let mut queue = VecDeque::<(u32, usize)>::new();
    let mut scratch = Vec::new();

    for &s in seeds {
        if (s as usize) >= eff_n {
            return Err(Error::InvalidArgument(format!(
                "seed {} exceeds num_nodes {}",
                s, eff_n
            )));
        }
        if bm.contains(s) && !visited.contains_key(&s) {
            visited.insert(s, 0);
            queue.push_back((s, 0));
        }
    }

    while let Some((u, depth)) = queue.pop_front() {
        if depth >= hops {
            continue;
        }
        delta.visit_merged_row_with_scratch(base, u as usize, &mut scratch, |v, _w, _ts, _pos| {
            if (v as usize) < eff_n && bm.contains(v) && !visited.contains_key(&v) {
                visited.insert(v, depth + 1);
                queue.push_back((v, depth + 1));
            }
        });
    }

    let keep: Vec<u32> = visited.into_keys().collect();
    delta.induced_subgraph(base, &keep)
}

/// Extract the $k$-hop neighborhood subgraph around `seeds` restricted strictly to vertices in `bm`
/// over a `< 1 MB` [`DiskGraphCatalog`], loading only chunks touched by allowed frontier vertices.
pub fn subgraph_catalog_roaring(
    catalog: &DiskGraphCatalog,
    seeds: &[u32],
    hops: usize,
    bm: &RoaringBitmap,
) -> Result<CsrGraph> {
    let mut visited = AHashMap::<u32, usize>::new();
    let mut queue = VecDeque::<(u32, usize)>::new();
    let mut chunk_cache = AHashMap::<usize, CsrChunk>::new();

    for &s in seeds {
        if (s as usize) >= catalog.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "seed {} exceeds num_nodes {}",
                s, catalog.num_nodes
            )));
        }
        if bm.contains(s) && !visited.contains_key(&s) {
            visited.insert(s, 0);
            queue.push_back((s, 0));
        }
    }

    while let Some((u, depth)) = queue.pop_front() {
        if depth >= hops {
            continue;
        }
        let u_usize = u as usize;
        let c_idx = u_usize / catalog.chunk_nodes;
        if !chunk_cache.contains_key(&c_idx) {
            chunk_cache.insert(c_idx, catalog.read_chunk(c_idx)?);
        }
        if let Some(chunk) = chunk_cache.get(&c_idx) {
            let (nbrs, _) = chunk.neighbors_of_global(u_usize);
            for &v in nbrs {
                if (v as usize) < catalog.num_nodes && bm.contains(v) && !visited.contains_key(&v) {
                    visited.insert(v, depth + 1);
                    queue.push_back((v, depth + 1));
                }
            }
        }
    }

    let mut keep: Vec<u32> = visited.into_keys().collect();
    keep.sort_unstable();
    let sub_n = keep.len();
    if sub_n == 0 {
        return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), catalog.directed);
    }

    let mut old_to_new: AHashMap<u32, u32> = AHashMap::with_capacity(sub_n);
    for (new_id, &old_id) in keep.iter().enumerate() {
        old_to_new.insert(old_id, new_id as u32);
    }

    let mut indptr = Vec::with_capacity(sub_n + 1);
    indptr.push(0_i64);
    let mut indices = Vec::new();
    let mut weights = Vec::new();

    for &old_u in &keep {
        let u_usize = old_u as usize;
        let c_idx = u_usize / catalog.chunk_nodes;
        if !chunk_cache.contains_key(&c_idx) {
            chunk_cache.insert(c_idx, catalog.read_chunk(c_idx)?);
        }
        if let Some(chunk) = chunk_cache.get(&c_idx) {
            let (nbrs, wts) = chunk.neighbors_of_global(u_usize);
            let start_out = indices.len();
            for (pos, &old_v) in nbrs.iter().enumerate() {
                if let Some(&new_v) = old_to_new.get(&old_v) {
                    indices.push(new_v);
                    weights.push(wts[pos]);
                }
            }
            if indices.len() - start_out > 1 {
                let mut pairs: Vec<(u32, f32)> = indices[start_out..]
                    .iter()
                    .copied()
                    .zip(weights[start_out..].iter().copied())
                    .collect();
                pairs.sort_unstable_by_key(|&(v, _)| v);
                for (k, (v, w)) in pairs.into_iter().enumerate() {
                    indices[start_out + k] = v;
                    weights[start_out + k] = w;
                }
            }
        }
        indptr.push(indices.len() as i64);
    }

    let sub_names = catalog.load_node_names()?.map(|names| {
        keep.iter()
            .map(|&old_id| names[old_id as usize].clone())
            .collect()
    });

    CsrGraph::new_with_direction(sub_n, indptr, indices, weights, catalog.directed)?
        .with_node_names(sub_names)
}

/// Breadth-First Search hop distances (`0..num_nodes`) restricted strictly to vertices in `bm`.
pub fn bfs_csr_roaring(csr: &CsrGraph, source: u32, bm: &RoaringBitmap) -> Result<Vec<u32>> {
    if (source as usize) >= csr.num_nodes {
        return Err(Error::InvalidArgument(format!(
            "source {} exceeds num_nodes {}",
            source, csr.num_nodes
        )));
    }
    let mut dist = vec![UNREACHABLE_MASKED_HOP; csr.num_nodes];
    if !bm.contains(source) {
        return Ok(dist);
    }
    dist[source as usize] = 0;
    let mut queue = VecDeque::new();
    queue.push_back(source);
    while let Some(u) = queue.pop_front() {
        let next_d = dist[u as usize] + 1;
        let s = csr.indptr[u as usize] as usize;
        let e = csr.indptr[u as usize + 1] as usize;
        for &v in &csr.indices[s..e] {
            let vi = v as usize;
            if vi < csr.num_nodes && dist[vi] == UNREACHABLE_MASKED_HOP && bm.contains(v) {
                dist[vi] = next_d;
                queue.push_back(v);
            }
        }
    }
    Ok(dist)
}

/// Masked BFS over `base + delta` without compacting the base CSR.
pub fn bfs_delta_roaring(
    base: &CsrGraph,
    delta: &DeltaOverlay,
    source: u32,
    bm: &RoaringBitmap,
) -> Result<Vec<u32>> {
    let eff_n = delta.effective_num_nodes(base);
    if (source as usize) >= eff_n {
        return Err(Error::InvalidArgument(format!(
            "source {} exceeds num_nodes {}",
            source, eff_n
        )));
    }
    let mut dist = vec![UNREACHABLE_MASKED_HOP; eff_n];
    if !bm.contains(source) {
        return Ok(dist);
    }
    dist[source as usize] = 0;
    let mut queue = VecDeque::new();
    let mut scratch = Vec::new();
    queue.push_back(source);
    while let Some(u) = queue.pop_front() {
        let next_d = dist[u as usize] + 1;
        delta.visit_merged_row_with_scratch(base, u as usize, &mut scratch, |v, _w, _ts, _pos| {
            let vi = v as usize;
            if vi < eff_n && dist[vi] == UNREACHABLE_MASKED_HOP && bm.contains(v) {
                dist[vi] = next_d;
                queue.push_back(v);
            }
        });
    }
    Ok(dist)
}

/// Masked BFS over `< 1 MB` [`DiskGraphCatalog`].
pub fn bfs_catalog_roaring(
    catalog: &DiskGraphCatalog,
    source: u32,
    bm: &RoaringBitmap,
) -> Result<Vec<u32>> {
    if (source as usize) >= catalog.num_nodes {
        return Err(Error::InvalidArgument(format!(
            "source {} exceeds num_nodes {}",
            source, catalog.num_nodes
        )));
    }
    let mut dist = vec![UNREACHABLE_MASKED_HOP; catalog.num_nodes];
    if !bm.contains(source) {
        return Ok(dist);
    }
    dist[source as usize] = 0;
    let mut queue = VecDeque::new();
    let mut chunk_cache = AHashMap::<usize, CsrChunk>::new();
    queue.push_back(source);
    while let Some(u) = queue.pop_front() {
        let next_d = dist[u as usize] + 1;
        let u_usize = u as usize;
        let c_idx = u_usize / catalog.chunk_nodes;
        if !chunk_cache.contains_key(&c_idx) {
            chunk_cache.insert(c_idx, catalog.read_chunk(c_idx)?);
        }
        if let Some(chunk) = chunk_cache.get(&c_idx) {
            let (nbrs, _) = chunk.neighbors_of_global(u_usize);
            for &v in nbrs {
                let vi = v as usize;
                if vi < catalog.num_nodes && dist[vi] == UNREACHABLE_MASKED_HOP && bm.contains(v) {
                    dist[vi] = next_d;
                    queue.push_back(v);
                }
            }
        }
    }
    Ok(dist)
}

fn validate_ppr_params(alpha: f32, max_iters: u32, tol_l1: f32) -> Result<()> {
    if !(0.0..1.0).contains(&alpha) || !alpha.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "damping alpha must be in [0.0, 1.0), got {}",
            alpha
        )));
    }
    if max_iters == 0 {
        return Err(Error::InvalidArgument("max_iters must be >= 1".into()));
    }
    if tol_l1 < 0.0 || !tol_l1.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "tol_l1 must be >= 0.0, got {}",
            tol_l1
        )));
    }
    Ok(())
}

fn build_teleport_dist(
    allowed: &[u32],
    seeds: &[u32],
    is_allowed: impl Fn(u32) -> bool,
) -> Vec<(u32, f64)> {
    if seeds.is_empty() {
        let inv = 1.0_f64 / (allowed.len() as f64);
        return allowed.iter().map(|&u| (u, inv)).collect();
    }
    let mut counts: AHashMap<u32, u32> = AHashMap::new();
    let mut total = 0_u32;
    for &s in seeds {
        if is_allowed(s) {
            *counts.entry(s).or_insert(0) += 1;
            total += 1;
        }
    }
    if total == 0 {
        return Vec::new();
    }
    let inv = 1.0_f64 / (total as f64);
    let mut dist: Vec<(u32, f64)> = counts
        .into_iter()
        .map(|(u, cnt)| (u, (cnt as f64) * inv))
        .collect();
    dist.sort_unstable_by_key(|&(u, _)| u);
    dist
}

/// Zero-copy PageRank / Personalized PageRank restricted strictly to the virtual subgraph induced
/// by `bm`, preserving original `0..num_nodes` indexing (`0.0` outside `bm`).
///
/// Pass empty `seeds` (`&[]`) for uniform teleportation across all allowed vertices in `bm`
/// (masked PageRank), or non-empty `seeds` for masked Personalized PageRank.
/// Returns `(scores, iterations, l1_residual, converged)`.
pub fn ppr_csr_roaring(
    csr: &CsrGraph,
    seeds: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    bm: &RoaringBitmap,
) -> Result<(Vec<f32>, u32, f32, bool)> {
    validate_ppr_params(alpha, max_iters, tol_l1)?;
    let n = csr.num_nodes;
    if n == 0 {
        return Ok((Vec::new(), 0, 0.0, true));
    }

    for &s in seeds {
        if (s as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "seed {} exceeds num_nodes {}",
                s, n
            )));
        }
    }

    let allowed = keep_nodes_within(bm, n);
    if allowed.is_empty() {
        return Ok((vec![0.0_f32; n], 0, 0.0, true));
    }

    // Fast flat bitset for O(1) L1-cached neighbor checks inside parallel iteration loops.
    let mut allow_bits = vec![0_u64; n.div_ceil(64)];
    for &u in &allowed {
        let ui = u as usize;
        allow_bits[ui >> 6] |= 1_u64 << (ui & 63);
    }
    let is_allowed = |v: u32| -> bool {
        let vi = v as usize;
        vi < n && ((allow_bits[vi >> 6] >> (vi & 63)) & 1) != 0
    };

    let teleport_dist = build_teleport_dist(&allowed, seeds, is_allowed);
    if teleport_dist.is_empty() {
        return Ok((vec![0.0_f32; n], 0, 0.0, true));
    }

    // Masked outgoing weight sum per allowed node (counting ONLY neighbors inside `bm`).
    let mut masked_out_wsum = vec![0.0_f64; n];
    allowed
        .par_iter()
        .map(|&u| {
            let ui = u as usize;
            let s = csr.indptr[ui] as usize;
            let e = csr.indptr[ui + 1] as usize;
            let mut wsum = 0.0_f64;
            for pos in s..e {
                if is_allowed(csr.indices[pos]) {
                    wsum += csr.weights[pos] as f64;
                }
            }
            (ui, wsum)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|(ui, wsum)| {
            masked_out_wsum[ui] = wsum;
        });

    let mut ranks = vec![0.0_f64; n];
    for &(s, prob) in &teleport_dist {
        ranks[s as usize] = prob;
    }
    let alpha_f64 = alpha as f64;

    let mut iters = 0_u32;
    let mut residual = 0.0_f32;
    let mut converged = false;

    if allowed.len() >= 4_096 {
        // Parallel Rayon Pull over cached CSC for medium/high-selectivity tenant masks:
        // avoids single-threaded scatter bottleneck and never clears inactive `0..n` slots.
        let csc = csr.incoming_csc();
        let mut teleport_dense = vec![0.0_f64; n];
        for &(t, prob) in &teleport_dist {
            teleport_dense[t as usize] = prob;
        }
        let mut out_coeff = vec![0.0_f64; n];
        let mut next_allowed = vec![0.0_f64; allowed.len()];

        for iter in 1..=max_iters {
            iters = iter;
            let dangling_mass: f64 = allowed
                .par_iter()
                .map(|&u| {
                    let ui = u as usize;
                    if masked_out_wsum[ui] <= 0.0 {
                        ranks[ui]
                    } else {
                        0.0
                    }
                })
                .sum();
            for &u in &allowed {
                let ui = u as usize;
                let wsum = masked_out_wsum[ui];
                out_coeff[ui] = if wsum > 0.0 {
                    alpha_f64 * ranks[ui] / wsum
                } else {
                    0.0
                };
            }
            let restart_mass = (1.0 - alpha_f64) + alpha_f64 * dangling_mass;

            let l1: f64 = next_allowed
                .par_iter_mut()
                .zip(allowed.par_iter())
                .map(|(dst_slot, &v_u32)| {
                    let v = v_u32 as usize;
                    let s = csc.indptr[v];
                    let e = csc.indptr[v + 1];
                    let mut incoming = 0.0_f64;
                    for pos in s..e {
                        let u = csc.srcs[pos];
                        if is_allowed(u) {
                            incoming +=
                                out_coeff[u as usize] * (csr.weights[csc.edge_ids[pos]] as f64);
                        }
                    }
                    let val = restart_mass * teleport_dense[v] + incoming;
                    *dst_slot = val;
                    (val - ranks[v]).abs()
                })
                .sum();

            for (&u, &val) in allowed.iter().zip(next_allowed.iter()) {
                ranks[u as usize] = val;
            }
            residual = l1 as f32;
            if residual <= tol_l1 {
                converged = true;
                break;
            }
        }
    } else {
        // Sparse forward scatter touching ONLY `allowed` rows (never `next_ranks.fill(0.0)` over `n`).
        let mut next_ranks = vec![0.0_f64; n];
        for iter in 1..=max_iters {
            iters = iter;
            for &u in &allowed {
                next_ranks[u as usize] = 0.0;
            }

            let mut dangling_mass = 0.0_f64;
            for &u in &allowed {
                let ui = u as usize;
                let r = ranks[ui];
                if r == 0.0 {
                    continue;
                }
                let wsum = masked_out_wsum[ui];
                if wsum <= 0.0 {
                    dangling_mass += r;
                } else {
                    let scale = alpha_f64 * r / wsum;
                    let s = csr.indptr[ui] as usize;
                    let e = csr.indptr[ui + 1] as usize;
                    for pos in s..e {
                        let v = csr.indices[pos];
                        if is_allowed(v) {
                            next_ranks[v as usize] += scale * (csr.weights[pos] as f64);
                        }
                    }
                }
            }

            let restart_mass = (1.0 - alpha_f64) + alpha_f64 * dangling_mass;
            for &(t, prob) in &teleport_dist {
                next_ranks[t as usize] += restart_mass * prob;
            }

            let mut l1 = 0.0_f64;
            for &u in &allowed {
                let ui = u as usize;
                l1 += (next_ranks[ui] - ranks[ui]).abs();
                ranks[ui] = next_ranks[ui];
            }
            residual = l1 as f32;
            if residual <= tol_l1 {
                converged = true;
                break;
            }
        }
    }

    let out: Vec<f32> = ranks.into_iter().map(|x| x as f32).collect();
    Ok((out, iters, residual, converged))
}

/// Out-of-core masked PageRank / Personalized PageRank over `< 1 MB` [`DiskGraphCatalog`].
pub fn ppr_catalog_roaring(
    catalog: &DiskGraphCatalog,
    seeds: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    bm: &RoaringBitmap,
) -> Result<(Vec<f32>, u32, f32, bool)> {
    validate_ppr_params(alpha, max_iters, tol_l1)?;
    let n = catalog.num_nodes;
    if n == 0 {
        return Ok((Vec::new(), 0, 0.0, true));
    }
    for &s in seeds {
        if (s as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "seed {} exceeds num_nodes {}",
                s, n
            )));
        }
    }

    let allowed = keep_nodes_within(bm, n);
    if allowed.is_empty() {
        return Ok((vec![0.0_f32; n], 0, 0.0, true));
    }

    let mut allow_bits = vec![0_u64; n.div_ceil(64)];
    for &u in &allowed {
        let ui = u as usize;
        allow_bits[ui >> 6] |= 1_u64 << (ui & 63);
    }
    let is_allowed = |v: u32| -> bool {
        let vi = v as usize;
        vi < n && ((allow_bits[vi >> 6] >> (vi & 63)) & 1) != 0
    };

    let teleport_dist = build_teleport_dist(&allowed, seeds, is_allowed);
    if teleport_dist.is_empty() {
        return Ok((vec![0.0_f32; n], 0, 0.0, true));
    }

    let mut masked_out_wsum = vec![0.0_f64; n];
    catalog.stream_chunks_ping_pong(|chunk| {
        for local_u in 0..chunk.num_nodes {
            let global_u = chunk.start_node + local_u;
            if !is_allowed(global_u as u32) {
                continue;
            }
            let s = chunk.indptr[local_u] as usize;
            let e = chunk.indptr[local_u + 1] as usize;
            let mut wsum = 0.0_f64;
            for pos in s..e {
                if is_allowed(chunk.indices[pos]) {
                    wsum += chunk.weights[pos] as f64;
                }
            }
            masked_out_wsum[global_u] = wsum;
        }
        Ok(())
    })?;

    let mut ranks = vec![0.0_f64; n];
    for &(s, prob) in &teleport_dist {
        ranks[s as usize] = prob;
    }
    let mut next_ranks = vec![0.0_f64; n];
    let alpha_f64 = alpha as f64;

    let mut iters = 0_u32;
    let mut residual = 0.0_f32;
    let mut converged = false;

    for iter in 1..=max_iters {
        iters = iter;
        next_ranks.fill(0.0);
        let mut dangling_mass = 0.0_f64;
        for &u in &allowed {
            let ui = u as usize;
            if masked_out_wsum[ui] <= 0.0 {
                dangling_mass += ranks[ui];
            }
        }

        catalog.stream_chunks_ping_pong(|chunk| {
            for local_u in 0..chunk.num_nodes {
                let global_u = chunk.start_node + local_u;
                let r = ranks[global_u];
                let wsum = masked_out_wsum[global_u];
                if r == 0.0 || wsum <= 0.0 {
                    continue;
                }
                let scale = alpha_f64 * r / wsum;
                let s = chunk.indptr[local_u] as usize;
                let e = chunk.indptr[local_u + 1] as usize;
                for pos in s..e {
                    let v = chunk.indices[pos];
                    if is_allowed(v) {
                        next_ranks[v as usize] += scale * (chunk.weights[pos] as f64);
                    }
                }
            }
            Ok(())
        })?;

        let restart_mass = (1.0 - alpha_f64) + alpha_f64 * dangling_mass;
        for &(t, prob) in &teleport_dist {
            next_ranks[t as usize] += restart_mass * prob;
        }

        let mut l1 = 0.0_f64;
        for &u in &allowed {
            let ui = u as usize;
            l1 += (next_ranks[ui] - ranks[ui]).abs();
            ranks[ui] = next_ranks[ui];
        }
        residual = l1 as f32;
        if residual <= tol_l1 {
            converged = true;
            break;
        }
    }

    let out: Vec<f32> = ranks.into_iter().map(|x| x as f32).collect();
    Ok((out, iters, residual, converged))
}

/// Zero-copy masked PageRank / Personalized PageRank over `base + delta` without compacting the
/// full base CSR, preserving `0..effective_num_nodes` indexing (`0.0` outside `bm`).
pub fn ppr_delta_roaring(
    base: &CsrGraph,
    delta: &DeltaOverlay,
    seeds: &[u32],
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    bm: &RoaringBitmap,
) -> Result<(Vec<f32>, u32, f32, bool)> {
    validate_ppr_params(alpha, max_iters, tol_l1)?;
    let n = delta.effective_num_nodes(base);
    if n == 0 {
        return Ok((Vec::new(), 0, 0.0, true));
    }
    for &s in seeds {
        if (s as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "seed {} exceeds num_nodes {}",
                s, n
            )));
        }
    }

    let allowed = keep_nodes_within(bm, n);
    if allowed.is_empty() {
        return Ok((vec![0.0_f32; n], 0, 0.0, true));
    }

    let mut allow_bits = vec![0_u64; n.div_ceil(64)];
    for &u in &allowed {
        let ui = u as usize;
        allow_bits[ui >> 6] |= 1_u64 << (ui & 63);
    }
    let is_allowed = |v: u32| -> bool {
        let vi = v as usize;
        vi < n && ((allow_bits[vi >> 6] >> (vi & 63)) & 1) != 0
    };

    let teleport_dist = build_teleport_dist(&allowed, seeds, is_allowed);
    if teleport_dist.is_empty() {
        return Ok((vec![0.0_f32; n], 0, 0.0, true));
    }

    let mut scratch = Vec::new();
    let mut masked_out_wsum = vec![0.0_f64; n];
    for &u in &allowed {
        let ui = u as usize;
        let mut wsum = 0.0_f64;
        delta.visit_merged_row_with_scratch(base, ui, &mut scratch, |v, w, _ts, _pos| {
            if is_allowed(v) {
                wsum += w as f64;
            }
        });
        masked_out_wsum[ui] = wsum;
    }

    let mut ranks = vec![0.0_f64; n];
    for &(s, prob) in &teleport_dist {
        ranks[s as usize] = prob;
    }
    let mut next_ranks = vec![0.0_f64; n];
    let alpha_f64 = alpha as f64;

    let mut iters = 0_u32;
    let mut residual = 0.0_f32;
    let mut converged = false;

    for iter in 1..=max_iters {
        iters = iter;
        next_ranks.fill(0.0);
        let mut dangling_mass = 0.0_f64;
        for &u in &allowed {
            let ui = u as usize;
            let r = ranks[ui];
            if r == 0.0 {
                continue;
            }
            let wsum = masked_out_wsum[ui];
            if wsum <= 0.0 {
                dangling_mass += r;
            } else {
                let scale = alpha_f64 * r / wsum;
                delta.visit_merged_row_with_scratch(base, ui, &mut scratch, |v, w, _ts, _pos| {
                    if is_allowed(v) {
                        next_ranks[v as usize] += scale * (w as f64);
                    }
                });
            }
        }

        let restart_mass = (1.0 - alpha_f64) + alpha_f64 * dangling_mass;
        for &(t, prob) in &teleport_dist {
            next_ranks[t as usize] += restart_mass * prob;
        }

        let mut l1 = 0.0_f64;
        for &u in &allowed {
            let ui = u as usize;
            l1 += (next_ranks[ui] - ranks[ui]).abs();
            ranks[ui] = next_ranks[ui];
        }
        residual = l1 as f32;
        if residual <= tol_l1 {
            converged = true;
            break;
        }
    }

    let out: Vec<f32> = ranks.into_iter().map(|x| x as f32).collect();
    Ok((out, iters, residual, converged))
}
