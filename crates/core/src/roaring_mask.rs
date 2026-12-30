//! Portable `RoaringBitmap` node-mask serialization and masked graph extraction.
//!
//! Uses the standard portable 32-bit Roaring serialization format (`RoaringBitmap::deserialize_from`
//! / `serialize_into`), byte-for-byte compatible with PostgreSQL `pg_roaringbitmap` (`rb_to_bytes`),
//! Go `github.com/RoaringBitmap/roaring`, Python `pyroaring`, and C/C++ `CRoaring`.

use crate::{Workspace, WorkspaceBuffer};
use ahash::AHashMap;
use roaring::RoaringBitmap;

use crate::catalog::{ChunkWindow, DiskGraphCatalog};
use crate::dynamic::DeltaOverlay;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;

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
    let mut input = roaring_bytes;
    let bitmap = RoaringBitmap::deserialize_from(&mut input).map_err(|e| {
        Error::InvalidArgument(format!(
            "invalid portable RoaringBitmap bytes ({} bytes): {}",
            roaring_bytes.len(),
            e
        ))
    })?;
    if !input.is_empty() {
        return Err(Error::InvalidArgument(
            "trailing bytes after portable RoaringBitmap".into(),
        ));
    }
    Ok(bitmap)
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
    let _window = catalog.reserve_window()?;
    // Sorted IDs visit each block at most once.
    let mut rows = ChunkWindow::new(catalog, catalog.resource_budget(), 0);
    induced_rows(catalog, &keep, &mut rows)
}

fn induced_rows(
    catalog: &DiskGraphCatalog,
    keep: &[u32],
    rows: &mut ChunkWindow<'_>,
) -> Result<CsrGraph> {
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

    let mut pairs = Vec::new();
    for &old_u in keep {
        let (nbrs, wts) = rows.row(old_u as usize)?;
        pairs.clear();
        for (&old_v, &weight) in nbrs.iter().zip(wts) {
            if let Some(&new_v) = old_to_new.get(&old_v) {
                pairs.push((new_v, weight));
            }
        }
        pairs.sort_unstable_by_key(|&(v, _)| v);
        indices.extend(pairs.iter().map(|&(v, _)| v));
        weights.extend(pairs.iter().map(|&(_, w)| w));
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

/// Storage extraction keeps only reached IDs. The growing ID column also
/// serves as a level queue, so a sparse mask never needs a graph-sized bitmap.
fn neighborhood(
    ws: &Workspace,
    n: usize,
    seeds: &[u32],
    hops: usize,
    bm: &RoaringBitmap,
    mut visit: impl FnMut(usize, &mut dyn FnMut(u32)) -> Result<()>,
) -> Result<WorkspaceBuffer<u32>> {
    let mut seen = ws.set(0)?;
    let mut keep = ws.buffer()?;
    for &u in seeds {
        if u as usize >= n {
            return Err(Error::InvalidArgument(format!(
                "seed {u} exceeds num_nodes {n}"
            )));
        }
        if bm.contains(u) && !seen.contains_key(&u) {
            seen.insert(u, ())?;
            keep.push(u)?;
        }
    }
    let mut start = 0;
    for _ in 0..hops {
        let end = keep.len();
        if start == end {
            break;
        }
        for i in start..end {
            let mut status = Ok(());
            visit(keep[i] as usize, &mut |v| {
                if (v as usize) < n && bm.contains(v) && !seen.contains_key(&v) && status.is_ok() {
                    status = seen.insert(v, ()).and_then(|_| keep.push(v));
                }
            })?;
            status?;
        }
        start = end;
    }
    keep.sort_unstable();
    Ok(keep)
}

pub fn subgraph_csr_roaring(
    csr: &CsrGraph,
    seeds: &[u32],
    hops: usize,
    bm: &RoaringBitmap,
) -> Result<CsrGraph> {
    let keep = neighborhood(
        &csr.workspace(),
        csr.num_nodes,
        seeds,
        hops,
        bm,
        |u, visit| {
            let row = csr.indptr[u] as usize..csr.indptr[u + 1] as usize;
            csr.indices[row].iter().copied().for_each(visit);
            Ok(())
        },
    )?;
    csr.induced_subgraph(&keep)
}

pub fn subgraph_delta_roaring(
    base: &CsrGraph,
    delta: &DeltaOverlay,
    seeds: &[u32],
    hops: usize,
    bm: &RoaringBitmap,
) -> Result<CsrGraph> {
    let keep = neighborhood(
        &base.workspace(),
        delta.effective_num_nodes(base),
        seeds,
        hops,
        bm,
        |u, visit| {
            delta.visit_weighted_row(base, u, |v, _| visit(v));
            Ok(())
        },
    )?;
    delta.induced_subgraph(base, &keep)
}

pub fn subgraph_catalog_roaring(
    catalog: &DiskGraphCatalog,
    seeds: &[u32],
    hops: usize,
    bm: &RoaringBitmap,
) -> Result<CsrGraph> {
    catalog.with_adaptive_rows(|mut rows| {
        let keep = neighborhood(
            &catalog.workspace(),
            catalog.num_nodes,
            seeds,
            hops,
            bm,
            |u, visit| {
                rows.row(u)?.0.iter().copied().for_each(visit);
                Ok(())
            },
        )?;
        induced_rows(catalog, &keep, &mut rows)
    })
}
