//! Base-CSR compaction, merged row visitors, and subgraph extraction.

use super::DeltaOverlay;
use crate::arrow_input::take_record_batch_rows;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::snapshot::EdgeIdentity;
use crate::snapshot::rows::RowEdge;
use ahash::AHashMap;

impl DeltaOverlay {
    /// Merge `base` and `self` into a fresh row-sorted [`CsrGraph`] in one linear two-pointer scan.
    pub fn compact_with_base(&self, base: &CsrGraph) -> Result<CsrGraph> {
        if self.is_empty() {
            return Ok(base.clone());
        }
        let n = self.effective_num_nodes(base);
        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;
        let keep_edge_props = base.edge_properties.is_some();

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let est_edges = base.num_edges() + self.pending_entries;
        let mut indices = Vec::with_capacity(est_edges);
        let mut weights = Vec::with_capacity(est_edges);
        let mut timestamps = if keep_ts {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_types = if keep_et {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_seqs = if keep_seq {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_prop_gather = if keep_edge_props {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };

        let mut delta_buf: Vec<RowEdge> = Vec::new();

        for u_idx in 0..n {
            self.visit_merged_row_typed_with_scratch(
                base,
                u_idx,
                &mut delta_buf,
                |v, w, ts, et, seq, base_pos| {
                    indices.push(v);
                    weights.push(w);
                    if let Some(ref mut ts_out) = timestamps {
                        ts_out.push(ts.unwrap_or(0));
                    }
                    if let Some(ref mut et_out) = edge_types {
                        et_out.push(et);
                    }
                    if let Some(ref mut seq_out) = edge_seqs {
                        seq_out.push(seq);
                    }
                    if let Some(ref mut ep_out) = edge_prop_gather {
                        ep_out.push(base_pos);
                    }
                },
            );
            indptr.push(indices.len() as i64);
        }

        let node_names = base.node_names.as_ref().map(|names| {
            let mut out = names.clone();
            while out.len() < n {
                out.push(out.len().to_string());
            }
            out
        });

        let node_types = if base.node_types.is_some() || !self.node_types.is_empty() {
            let mut out = base.node_types.clone().unwrap_or_default();
            if out.len() < n {
                out.resize(n, 0);
            }
            for (&u, &nt) in &self.node_types {
                if (u as usize) < out.len() {
                    out[u as usize] = nt;
                }
            }
            Some(out)
        } else {
            None
        };

        let node_props = match base.node_properties {
            Some(ref np) if np.num_rows() < n => {
                let mut gather: Vec<usize> = (0..np.num_rows()).collect();
                gather.resize(n, usize::MAX);
                Some(take_record_batch_rows(np, &gather)?)
            }
            Some(ref np) => Some(np.clone()),
            None => None,
        };

        let edge_props = match (&base.edge_properties, &edge_prop_gather) {
            (Some(ep), Some(gather)) => Some(take_record_batch_rows(ep, gather)?),
            _ => None,
        };

        CsrGraph::new_with_direction(n, indptr, indices, weights, base.directed)?
            .with_node_names(node_names)?
            .with_node_types(node_types)?
            .with_edge_types(edge_types)?
            .with_edge_seq_ids(edge_seqs)?
            .with_timestamps_ms(timestamps)?
            .with_node_properties(node_props)?
            .with_edge_properties(edge_props)
    }

    /// Visit merged destination-sorted `(dst, weight, timestamp_ms, edge_type, seq_id, base_edge_pos)`
    /// entries for `node_id` using a reusable `delta_buf` scratch vector.
    pub(crate) fn visit_merged_row_typed_with_scratch<F>(
        &self,
        base: &CsrGraph,
        node_id: usize,
        delta_buf: &mut Vec<RowEdge>,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, u16, i64, usize),
    {
        let u = node_id as u32;
        let tset = self.tombstones.get(&u);
        let umap = self.upserts.get(&u);

        let (b_start, b_end) = if node_id < base.num_nodes {
            (
                base.indptr[node_id] as usize,
                base.indptr[node_id + 1] as usize,
            )
        } else {
            (0, 0)
        };

        let base_row = (b_start..b_end).map(|i| RowEdge::from_base(base, base.indices[i], i));
        let emit = |edge: RowEdge| {
            let (v, w, ts, ty, seq) = edge.values();
            f(v, w, ts, ty, seq, edge.base_pos);
        };
        let removed_here = self.removed_sources.contains(u);
        if !removed_here && tset.is_none_or(|s| s.is_empty()) && umap.is_none_or(|m| m.is_empty()) {
            base_row.for_each(emit);
            return;
        }
        delta_buf.clear();
        if let Some(m) = umap {
            delta_buf.extend(
                m.iter()
                    .map(|(&v, &(w, ts, et, seq))| RowEdge::replacement(v, w, ts, et, seq)),
            );
        }
        let sorted = base.rows_sorted || base.indices[b_start..b_end].is_sorted();
        RowEdge::merge(
            delta_buf,
            sorted,
            base_row,
            |v, seq| {
                tset.is_some_and(|s| s.contains(&v))
                    || umap.is_some_and(|m| m.contains_key(&v))
                    || (removed_here
                        && self.removed.contains(&EdgeIdentity {
                            src: u,
                            dst: v,
                            edge_seq_id: seq,
                        }))
            },
            emit,
        );
    }

    /// Unordered traversal for reductions that do not need sorted destinations.
    /// Skip superseded base edges and visit each live replacement once, without row scratch.
    pub fn visit_weighted_row(
        &self,
        base: &CsrGraph,
        node: usize,
        mut visit: impl FnMut(u32, f32),
    ) {
        let u = node as u32;
        let replacements = self.upserts.get(&u);
        if node < base.num_nodes {
            let deleted = self.tombstones.get(&u);
            let removed = self.removed_sources.contains(u);
            for i in base.indptr[node] as usize..base.indptr[node + 1] as usize {
                let v = base.indices[i];
                if deleted.is_some_and(|s| s.contains(&v))
                    || replacements.is_some_and(|m| m.contains_key(&v))
                    || (removed
                        && self.removed.contains(&EdgeIdentity {
                            src: u,
                            dst: v,
                            edge_seq_id: base.edge_seq_id_at(i),
                        }))
                {
                    continue;
                }
                visit(v, base.weights[i]);
            }
        }
        if let Some(edges) = replacements {
            for (&v, &(w, ..)) in edges {
                visit(v, w);
            }
        }
    }

    /// Visit merged destination-sorted `(dst, weight, timestamp_ms, base_edge_pos)` entries for
    /// `node_id` using a reusable `delta_buf` scratch vector (zero allocation on clean base rows).
    pub(crate) fn visit_merged_row_with_scratch<F>(
        &self,
        base: &CsrGraph,
        node_id: usize,
        delta_buf: &mut Vec<RowEdge>,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, usize),
    {
        self.visit_merged_row_typed_with_scratch(
            base,
            node_id,
            delta_buf,
            |v, w, ts, _, _, pos| f(v, w, ts, pos),
        );
    }

    /// Extract the induced subgraph over `keep_nodes` directly from `base` + `self` without
    /// compacting unvisited rows of `base` ($O(|V_{\text{keep}}| + \sum_{u \in V_{\text{keep}}} d(u))$).
    pub fn induced_subgraph(&self, base: &CsrGraph, keep_nodes: &[u32]) -> Result<CsrGraph> {
        if self.is_empty() {
            return base.induced_subgraph(keep_nodes);
        }
        let n = self.effective_num_nodes(base);
        let mut unique_nodes: Vec<u32> = Vec::with_capacity(keep_nodes.len());
        for &u in keep_nodes {
            if (u as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "induced_subgraph vertex {} exceeds num_nodes {}",
                    u, n
                )));
            }
            unique_nodes.push(u);
        }
        unique_nodes.sort_unstable();
        unique_nodes.dedup();

        let sub_n = unique_nodes.len();
        if sub_n == 0 {
            return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), base.directed);
        }

        let mut old_to_new: AHashMap<u32, u32> = AHashMap::with_capacity(sub_n);
        for (new_id, &old_id) in unique_nodes.iter().enumerate() {
            old_to_new.insert(old_id, new_id as u32);
        }

        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;
        let keep_edge_props = base.edge_properties.is_some();

        let mut indptr = Vec::with_capacity(sub_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut sub_ts = if keep_ts { Some(Vec::new()) } else { None };
        let mut sub_et = if keep_et { Some(Vec::new()) } else { None };
        let mut sub_seq = if keep_seq { Some(Vec::new()) } else { None };
        let mut edge_prop_gather = if keep_edge_props {
            Some(Vec::new())
        } else {
            None
        };
        let mut delta_buf: Vec<RowEdge> = Vec::new();

        for &old_u in &unique_nodes {
            let start_out = indices.len();
            self.visit_merged_row_typed_with_scratch(
                base,
                old_u as usize,
                &mut delta_buf,
                |old_v, w, ts, et, seq, base_pos| {
                    if let Some(&new_v) = old_to_new.get(&old_v) {
                        indices.push(new_v);
                        weights.push(w);
                        if let Some(ref mut t_vec) = sub_ts {
                            t_vec.push(ts.unwrap_or(0));
                        }
                        if let Some(ref mut et_vec) = sub_et {
                            et_vec.push(et);
                        }
                        if let Some(ref mut s_vec) = sub_seq {
                            s_vec.push(seq);
                        }
                        if let Some(ref mut ep_vec) = edge_prop_gather {
                            ep_vec.push(base_pos);
                        }
                    }
                },
            );
            if !base.rows_sorted && indices.len() - start_out > 1 {
                let len = indices.len() - start_out;
                let mut perm: Vec<usize> = (0..len).collect();
                perm.sort_unstable_by_key(|&k| indices[start_out + k]);
                let orig_idx = indices[start_out..].to_vec();
                let orig_w = weights[start_out..].to_vec();
                let orig_ts = sub_ts.as_ref().map(|t| t[start_out..].to_vec());
                let orig_et = sub_et.as_ref().map(|e| e[start_out..].to_vec());
                let orig_seq = sub_seq.as_ref().map(|s| s[start_out..].to_vec());
                let orig_ep = edge_prop_gather.as_ref().map(|ep| ep[start_out..].to_vec());
                for (dst_k, src_k) in perm.into_iter().enumerate() {
                    indices[start_out + dst_k] = orig_idx[src_k];
                    weights[start_out + dst_k] = orig_w[src_k];
                    if let (Some(t_vec), Some(ot)) = (sub_ts.as_mut(), orig_ts.as_ref()) {
                        t_vec[start_out + dst_k] = ot[src_k];
                    }
                    if let (Some(et_vec), Some(oet)) = (sub_et.as_mut(), orig_et.as_ref()) {
                        et_vec[start_out + dst_k] = oet[src_k];
                    }
                    if let (Some(s_vec), Some(os)) = (sub_seq.as_mut(), orig_seq.as_ref()) {
                        s_vec[start_out + dst_k] = os[src_k];
                    }
                    if let (Some(ep_vec), Some(oep)) = (edge_prop_gather.as_mut(), orig_ep.as_ref())
                    {
                        ep_vec[start_out + dst_k] = oep[src_k];
                    }
                }
            }
            indptr.push(indices.len() as i64);
        }

        let sub_names = base.node_names.as_ref().map(|names| {
            unique_nodes
                .iter()
                .map(|&old_id| {
                    let idx = old_id as usize;
                    if idx < names.len() {
                        names[idx].clone()
                    } else {
                        idx.to_string()
                    }
                })
                .collect()
        });
        let sub_node_types = if base.node_types.is_some() || !self.node_types.is_empty() {
            Some(
                unique_nodes
                    .iter()
                    .map(|&old_id| self.node_type(base, old_id as usize))
                    .collect::<Vec<u16>>(),
            )
        } else {
            None
        };

        let sub_node_props = match base.node_properties {
            Some(ref np) => {
                let np_rows = np.num_rows();
                let node_rows: Vec<usize> = unique_nodes
                    .iter()
                    .map(|&id| {
                        let idx = id as usize;
                        if idx < np_rows { idx } else { usize::MAX }
                    })
                    .collect();
                Some(take_record_batch_rows(np, &node_rows)?)
            }
            None => None,
        };

        let sub_edge_props = match (&base.edge_properties, &edge_prop_gather) {
            (Some(ep), Some(gather)) => Some(take_record_batch_rows(ep, gather)?),
            _ => None,
        };

        CsrGraph::new_with_direction(sub_n, indptr, indices, weights, base.directed)?
            .with_node_names(sub_names)?
            .with_node_types(sub_node_types)?
            .with_edge_types(sub_et)?
            .with_edge_seq_ids(sub_seq)?
            .with_timestamps_ms(sub_ts)?
            .with_node_properties(sub_node_props)?
            .with_edge_properties(sub_edge_props)
    }

    /// Extract the $k$-hop outgoing neighborhood induced subgraph around `seeds` by merging
    /// `base` and `self` only on visited local vertices (zero full-graph compaction).
    pub fn subgraph(&self, base: &CsrGraph, seeds: &[u32], hops: usize) -> Result<CsrGraph> {
        if self.is_empty() {
            return base.subgraph(seeds, hops);
        }
        let n = self.effective_num_nodes(base);
        let mut visited = AHashMap::<u32, usize>::new();
        let mut queue = std::collections::VecDeque::<(u32, usize)>::new();

        for &s in seeds {
            if (s as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "seed {} exceeds num_nodes {}",
                    s, n
                )));
            }
            if !visited.contains_key(&s) {
                visited.insert(s, 0);
                queue.push_back((s, 0));
            }
        }

        let mut delta_buf = Vec::new();
        while let Some((u, depth)) = queue.pop_front() {
            if depth >= hops {
                continue;
            }
            self.visit_merged_row_with_scratch(
                base,
                u as usize,
                &mut delta_buf,
                |v, _w, _ts, _pos| {
                    if !visited.contains_key(&v) {
                        visited.insert(v, depth + 1);
                        queue.push_back((v, depth + 1));
                    }
                },
            );
        }

        let keep: Vec<u32> = visited.into_keys().collect();
        self.induced_subgraph(base, &keep)
    }
}
