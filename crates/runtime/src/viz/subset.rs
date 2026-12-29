//! Degree/score subset sampling and topology extraction over `CsrGraph` and `DiskGraphCatalog`.

use super::VizOpts;
use ahash::AHashMap;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use tg_core::{CsrGraph, DiskGraphCatalog, Error, RecordBatch, Result};

#[derive(Default)]
pub(super) struct CommAccum {
    pub(super) count: usize,
    pub(super) internal_edges: u64,
    pub(super) best_hub_node: usize,
    pub(super) best_hub_rank: f64,
}

pub(super) fn validate_optional_inputs(total_nodes: usize, opts: &VizOpts) -> Result<()> {
    if let Some((ref xs, ref ys)) = opts.coords
        && (xs.len() != total_nodes || ys.len() != total_nodes)
    {
        return Err(Error::InvalidArgument(format!(
            "VizOpts.coords lengths ({}, {}) must equal graph.num_nodes() ({total_nodes})",
            xs.len(),
            ys.len()
        )));
    }
    if let Some(ref c) = opts.communities
        && c.len() != total_nodes
    {
        return Err(Error::InvalidArgument(format!(
            "VizOpts.communities length ({}) must equal graph.num_nodes() ({total_nodes})",
            c.len()
        )));
    }
    if let Some(ref s) = opts.node_scores
        && s.len() != total_nodes
    {
        return Err(Error::InvalidArgument(format!(
            "VizOpts.node_scores length ({}) must equal graph.num_nodes() ({total_nodes})",
            s.len()
        )));
    }
    Ok(())
}

fn extract_node_props_for_subset(
    batch: &RecordBatch,
    selected_orig_ids: &[u32],
) -> Vec<BTreeMap<String, serde_json::Value>> {
    use arrow_array::{
        Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray,
        StringArray, UInt32Array, UInt64Array,
    };

    let max_cols = batch.num_columns().min(6);
    let mut rows = vec![BTreeMap::new(); selected_orig_ids.len()];
    let schema = batch.schema();

    for col_idx in 0..max_cols {
        let col_name = schema.field(col_idx).name().clone();
        let col = batch.column(col_idx);
        for (out_pos, &orig_u32) in selected_orig_ids.iter().enumerate() {
            let r = orig_u32 as usize;
            if r >= col.len() || col.is_null(r) {
                continue;
            }
            let val = if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
                Some(serde_json::Value::String(a.value(r).to_string()))
            } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
                Some(serde_json::Value::String(a.value(r).to_string()))
            } else if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
                Some(serde_json::json!(a.value(r)))
            } else if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
                Some(serde_json::json!((a.value(r) * 1e4).round() / 1e4))
            } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
                Some(serde_json::json!(((a.value(r) as f64) * 1e4).round() / 1e4))
            } else {
                col.as_any()
                    .downcast_ref::<BooleanArray>()
                    .map(|a| serde_json::Value::Bool(a.value(r)))
            };
            if let Some(v) = val {
                rows[out_pos].insert(col_name.clone(), v);
            }
        }
    }
    rows
}

pub(super) struct SerializedTopology {
    pub(super) selected_orig_ids: Vec<u32>,
    pub(super) selected_degrees: Vec<u32>,
    pub(super) edges: Vec<(u32, u32, f32)>,
    pub(super) sampled_edges: bool,
    pub(super) comm_stats: AHashMap<u32, CommAccum>,
    pub(super) super_edge_map: AHashMap<(u32, u32), (u64, f64)>,
    pub(super) node_props: Option<Vec<BTreeMap<String, serde_json::Value>>>,
}

fn select_subset_ids(
    total_nodes: usize,
    max_nodes: usize,
    degrees: &[u32],
    scores: Option<&[f32]>,
) -> Vec<u32> {
    if total_nodes <= max_nodes {
        return (0..total_nodes as u32).collect();
    }
    let mut ids: Vec<u32> = (0..total_nodes as u32).collect();
    if let Some(sc) = scores {
        ids.sort_by(|&a, &b| {
            sc[b as usize]
                .partial_cmp(&sc[a as usize])
                .unwrap_or(Ordering::Equal)
        });
    } else {
        ids.sort_unstable_by(|&a, &b| {
            degrees[b as usize]
                .cmp(&degrees[a as usize])
                .then_with(|| a.cmp(&b))
        });
    }
    ids.truncate(max_nodes);
    ids.sort_unstable();
    ids
}

pub(super) fn serialize_in_memory_csr(csr: &CsrGraph, opts: &VizOpts) -> SerializedTopology {
    let n = csr.num_nodes;
    let all_degrees: Vec<u32> = (0..n)
        .map(|u| (csr.indptr[u + 1] - csr.indptr[u]) as u32)
        .collect();
    let selected_orig_ids =
        select_subset_ids(n, opts.max_nodes, &all_degrees, opts.node_scores.as_deref());
    let mut orig_to_local: AHashMap<u32, u32> = AHashMap::with_capacity(selected_orig_ids.len());
    for (local_idx, &orig) in selected_orig_ids.iter().enumerate() {
        orig_to_local.insert(orig, local_idx as u32);
    }

    let mut comm_stats: AHashMap<u32, CommAccum> = AHashMap::new();
    let mut super_edge_map: AHashMap<(u32, u32), (u64, f64)> = AHashMap::new();
    let mut edges = Vec::with_capacity(csr.num_edges().min(opts.max_edges));
    let mut sampled_edges = false;

    for u in 0..n {
        let rank_u = opts
            .node_scores
            .as_ref()
            .map_or(all_degrees[u] as f64, |s| s[u] as f64);
        if let Some(ref comms) = opts.communities {
            let cu = comms[u];
            let entry = comm_stats.entry(cu).or_insert_with(|| CommAccum {
                best_hub_node: u,
                best_hub_rank: rank_u,
                ..CommAccum::default()
            });
            entry.count += 1;
            if rank_u > entry.best_hub_rank {
                entry.best_hub_rank = rank_u;
                entry.best_hub_node = u;
            }
        }

        let local_u = orig_to_local.get(&(u as u32)).copied();
        let start = csr.indptr[u] as usize;
        let end = csr.indptr[u + 1] as usize;
        for pos in start..end {
            let v = csr.indices[pos] as usize;
            let w = csr.weights[pos];
            if let Some(ref comms) = opts.communities {
                let cu = comms[u];
                let cv = comms[v];
                if cu == cv {
                    if (csr.directed || u <= v)
                        && let Some(st) = comm_stats.get_mut(&cu)
                    {
                        st.internal_edges += 1;
                    }
                } else if csr.directed || u < v {
                    let key = if cu < cv { (cu, cv) } else { (cv, cu) };
                    let se = super_edge_map.entry(key).or_insert((0, 0.0));
                    se.0 += 1;
                    se.1 += (w.max(0.0)) as f64;
                }
            }

            if let Some(lu) = local_u
                && let Some(&lv) = orig_to_local.get(&(v as u32))
                && lu != lv
                && (csr.directed || lu < lv)
            {
                if edges.len() < opts.max_edges {
                    edges.push((lu, lv, w));
                } else {
                    sampled_edges = true;
                }
            }
        }
    }

    let selected_degrees = selected_orig_ids
        .iter()
        .map(|&orig| all_degrees[orig as usize])
        .collect();
    let node_props = csr
        .node_properties
        .as_ref()
        .map(|batch| extract_node_props_for_subset(batch, &selected_orig_ids));

    SerializedTopology {
        selected_orig_ids,
        selected_degrees,
        edges,
        sampled_edges,
        comm_stats,
        super_edge_map,
        node_props,
    }
}

pub(super) fn serialize_disk_catalog(
    catalog: &DiskGraphCatalog,
    opts: &VizOpts,
) -> Result<SerializedTopology> {
    let n = catalog.num_nodes;
    let selected_orig_ids: Vec<u32> = if n <= opts.max_nodes {
        (0..n as u32).collect()
    } else if let Some(ref sc) = opts.node_scores {
        let mut ids: Vec<u32> = (0..n as u32).collect();
        ids.sort_by(|&a, &b| {
            sc[b as usize]
                .partial_cmp(&sc[a as usize])
                .unwrap_or(Ordering::Equal)
        });
        ids.truncate(opts.max_nodes);
        ids.sort_unstable();
        ids
    } else {
        (0..opts.max_nodes as u32).collect()
    };

    let mut orig_to_local: AHashMap<u32, u32> = AHashMap::with_capacity(selected_orig_ids.len());
    for (local_idx, &orig) in selected_orig_ids.iter().enumerate() {
        orig_to_local.insert(orig, local_idx as u32);
    }

    let mut comm_stats: AHashMap<u32, CommAccum> = AHashMap::new();
    let mut super_edge_map: AHashMap<(u32, u32), (u64, f64)> = AHashMap::new();
    let mut selected_degrees = vec![0_u32; selected_orig_ids.len()];
    let mut edges = Vec::with_capacity(catalog.num_edges.min(opts.max_edges));
    let mut sampled_edges = false;

    for chunk_idx in 0..catalog.num_chunks {
        let chunk = catalog.read_chunk(chunk_idx)?;
        let base_u = chunk.start_node;
        for local_row in 0..chunk.num_nodes {
            let u = base_u + local_row;
            if u >= n {
                break;
            }
            let start = chunk.indptr[local_row] as usize;
            let end = chunk.indptr[local_row + 1] as usize;
            let deg_u = (end - start) as u32;
            let rank_u = opts
                .node_scores
                .as_ref()
                .map_or(deg_u as f64, |s| s[u] as f64);

            if let Some(ref comms) = opts.communities {
                let cu = comms[u];
                let entry = comm_stats.entry(cu).or_insert_with(|| CommAccum {
                    best_hub_node: u,
                    best_hub_rank: rank_u,
                    ..CommAccum::default()
                });
                entry.count += 1;
                if rank_u > entry.best_hub_rank {
                    entry.best_hub_rank = rank_u;
                    entry.best_hub_node = u;
                }
            }

            let local_u = orig_to_local.get(&(u as u32)).copied();
            if let Some(lu) = local_u {
                selected_degrees[lu as usize] = deg_u;
            }

            for pos in start..end {
                let v = chunk.indices[pos] as usize;
                if v >= n {
                    continue;
                }
                let w = chunk.weights[pos];
                if let Some(ref comms) = opts.communities {
                    let cu = comms[u];
                    let cv = comms[v];
                    if cu == cv {
                        if (catalog.directed || u <= v)
                            && let Some(st) = comm_stats.get_mut(&cu)
                        {
                            st.internal_edges += 1;
                        }
                    } else if catalog.directed || u < v {
                        let key = if cu < cv { (cu, cv) } else { (cv, cu) };
                        let se = super_edge_map.entry(key).or_insert((0, 0.0));
                        se.0 += 1;
                        se.1 += (w.max(0.0)) as f64;
                    }
                }

                if let Some(lu) = local_u
                    && let Some(&lv) = orig_to_local.get(&(v as u32))
                    && lu != lv
                    && (catalog.directed || lu < lv)
                {
                    if edges.len() < opts.max_edges {
                        edges.push((lu, lv, w));
                    } else {
                        sampled_edges = true;
                    }
                }
            }
        }
    }

    Ok(SerializedTopology {
        selected_orig_ids,
        selected_degrees,
        edges,
        sampled_edges,
        comm_stats,
        super_edge_map,
        node_props: None,
    })
}
