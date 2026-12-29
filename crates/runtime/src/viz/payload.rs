//! Serializable JSON payload assembly (`HtmlPayload`) for interactive HTML atlas export.

use super::layout::closed_form_seed_positions;
use super::subset::{
    CommAccum, SerializedTopology, serialize_disk_catalog, serialize_in_memory_csr,
    validate_optional_inputs,
};
use super::{GOLDEN_ANGLE_RAD, VizOpts};
use crate::graph_handle::Graph;
use ahash::AHashMap;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use tg_core::Result;

#[derive(Serialize)]
pub(super) struct HtmlPayload {
    pub(super) meta: HtmlMeta,
    pub(super) nodes: HtmlNodes,
    pub(super) edges: HtmlEdges,
    pub(super) communities: Vec<HtmlCommunity>,
    pub(super) super_edges: Vec<HtmlSuperEdge>,
}

#[derive(Serialize)]
pub(super) struct HtmlMeta {
    pub(super) title: String,
    pub(super) total_nodes: usize,
    pub(super) total_edges: usize,
    pub(super) directed: bool,
    pub(super) sampled: bool,
    pub(super) has_coords: bool,
    pub(super) has_communities: bool,
    pub(super) has_scores: bool,
}

#[derive(Serialize)]
pub(super) struct HtmlNodes {
    pub(super) orig_id: Vec<u32>,
    pub(super) x: Vec<f32>,
    pub(super) y: Vec<f32>,
    pub(super) degree: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) comm: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) score: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) names: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) props: Option<Vec<BTreeMap<String, serde_json::Value>>>,
}

#[derive(Serialize)]
pub(super) struct HtmlEdges {
    pub(super) src: Vec<u32>,
    pub(super) dst: Vec<u32>,
    pub(super) weight: Vec<f32>,
}

#[derive(Serialize)]
pub(super) struct HtmlCommunity {
    pub(super) id: u32,
    pub(super) count: usize,
    pub(super) internal_edges: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) top_hub: Option<String>,
    pub(super) cx: f32,
    pub(super) cy: f32,
}

#[derive(Serialize)]
pub(super) struct HtmlSuperEdge {
    pub(super) src: u32,
    pub(super) dst: u32,
    pub(super) count: u64,
    pub(super) weight: f64,
}

pub(super) fn build_html_payload(graph: &Graph, opts: &VizOpts) -> Result<HtmlPayload> {
    let total_nodes = graph.num_nodes();
    let total_edges = graph.num_edges();
    let directed = graph.is_directed();
    validate_optional_inputs(total_nodes, opts)?;

    let all_names = graph.load_node_names()?;
    let topo = if total_nodes == 0 {
        SerializedTopology {
            selected_orig_ids: Vec::new(),
            selected_degrees: Vec::new(),
            edges: Vec::new(),
            sampled_edges: false,
            comm_stats: AHashMap::new(),
            super_edge_map: AHashMap::new(),
            node_props: None,
        }
    } else if graph.is_disk_scanned() {
        serialize_disk_catalog(graph.disk_catalog()?, opts)?
    } else {
        serialize_in_memory_csr(graph.as_csr()?, opts)
    };

    let local_n = topo.selected_orig_ids.len();
    let local_comms: Option<Vec<u32>> = opts.communities.as_ref().map(|comms| {
        topo.selected_orig_ids
            .iter()
            .map(|&orig| comms[orig as usize])
            .collect()
    });
    let local_scores: Option<Vec<f32>> = opts.node_scores.as_ref().map(|scores| {
        topo.selected_orig_ids
            .iter()
            .map(|&orig| scores[orig as usize])
            .collect()
    });

    let has_coords = opts.coords.is_some();
    let (xs, ys) = if let Some((ref full_x, ref full_y)) = opts.coords {
        let sx: Vec<f32> = topo
            .selected_orig_ids
            .iter()
            .map(|&orig| full_x[orig as usize])
            .collect();
        let sy: Vec<f32> = topo
            .selected_orig_ids
            .iter()
            .map(|&orig| full_y[orig as usize])
            .collect();
        (sx, sy)
    } else {
        closed_form_seed_positions(local_n, local_comms.as_deref())
    };

    let (html_communities, html_super_edges) = if let Some(ref lc) = local_comms {
        let mut ordered_comms: Vec<(u32, CommAccum)> = topo.comm_stats.into_iter().collect();
        ordered_comms.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));

        let mut c_idx_map: AHashMap<u32, usize> = AHashMap::with_capacity(ordered_comms.len());
        for (idx, &(cid, _)) in ordered_comms.iter().enumerate() {
            c_idx_map.insert(cid, idx);
        }
        let mut sum_x = vec![0.0_f64; ordered_comms.len()];
        let mut sum_y = vec![0.0_f64; ordered_comms.len()];
        let mut cnt_xy = vec![0_usize; ordered_comms.len()];
        for i in 0..local_n {
            if let Some(&idx) = c_idx_map.get(&lc[i]) {
                sum_x[idx] += xs[i] as f64;
                sum_y[idx] += ys[i] as f64;
                cnt_xy[idx] += 1;
            }
        }
        let num_c = ordered_comms.len().max(1);
        let comms_out: Vec<HtmlCommunity> = ordered_comms
            .into_iter()
            .enumerate()
            .map(|(idx, (cid, st))| {
                let (cx, cy) = if cnt_xy[idx] > 0 {
                    (
                        (sum_x[idx] / (cnt_xy[idx] as f64)) as f32,
                        (sum_y[idx] / (cnt_xy[idx] as f64)) as f32,
                    )
                } else {
                    let r = 0.70 * (((idx as f32) + 0.5) / (num_c as f32)).sqrt();
                    let a = (idx as f32) * GOLDEN_ANGLE_RAD;
                    (r * a.cos(), r * a.sin())
                };
                let top_hub = all_names
                    .as_ref()
                    .and_then(|names| names.get(st.best_hub_node).cloned())
                    .or_else(|| Some(format!("#{}", st.best_hub_node)));
                HtmlCommunity {
                    id: cid,
                    count: st.count,
                    internal_edges: st.internal_edges,
                    top_hub,
                    cx,
                    cy,
                }
            })
            .collect();

        let mut se_out: Vec<HtmlSuperEdge> = topo
            .super_edge_map
            .into_iter()
            .map(|((src, dst), (count, weight))| HtmlSuperEdge {
                src,
                dst,
                count,
                weight,
            })
            .collect();
        se_out.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(Ordering::Equal));
        if se_out.len() > 2_500 {
            se_out.truncate(2_500);
        }
        (comms_out, se_out)
    } else {
        (Vec::new(), Vec::new())
    };

    let subset_names = all_names.map(|names| {
        topo.selected_orig_ids
            .iter()
            .map(|&orig| {
                names
                    .get(orig as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("#{orig}"))
            })
            .collect()
    });

    let mut edge_src = Vec::with_capacity(topo.edges.len());
    let mut edge_dst = Vec::with_capacity(topo.edges.len());
    let mut edge_weight = Vec::with_capacity(topo.edges.len());
    for &(u, v, w) in &topo.edges {
        edge_src.push(u);
        edge_dst.push(v);
        edge_weight.push(w);
    }

    let payload = HtmlPayload {
        meta: HtmlMeta {
            title: opts.title.clone(),
            total_nodes,
            total_edges,
            directed,
            sampled: local_n < total_nodes || topo.sampled_edges,
            has_coords,
            has_communities: local_comms.is_some(),
            has_scores: local_scores.is_some(),
        },
        nodes: HtmlNodes {
            orig_id: topo.selected_orig_ids,
            x: xs,
            y: ys,
            degree: topo.selected_degrees,
            comm: local_comms,
            score: local_scores,
            names: subset_names,
            props: topo.node_props,
        },
        edges: HtmlEdges {
            src: edge_src,
            dst: edge_dst,
            weight: edge_weight,
        },
        communities: html_communities,
        super_edges: html_super_edges,
    };
    Ok(payload)
}

pub(super) fn serialize_payload_json(payload: &HtmlPayload) -> Result<String> {
    Ok(serde_json::to_string(payload)?.replace("</", "<\\/"))
}
