//! Borrowed edge rows and columns share the same counting and assembly code.
use super::{CsrGraph, Error, Result};

#[derive(Clone, Copy)]
pub struct EdgeColumns<'a> {
    src: &'a [u32],
    dst: &'a [u32],
    weights: Option<&'a [f32]>,
    timestamps_ms: Option<&'a [i64]>,
}

impl<'a> EdgeColumns<'a> {
    pub fn new(
        src: &'a [u32],
        dst: &'a [u32],
        weights: Option<&'a [f32]>,
        timestamps_ms: Option<&'a [i64]>,
    ) -> Result<Self> {
        let n = src.len();
        if dst.len() != n
            || weights.is_some_and(|w| w.len() != n)
            || timestamps_ms.is_some_and(|t| t.len() != n)
        {
            return Err(Error::InvalidArgument("edge column length mismatch".into()));
        }
        Ok(Self {
            src,
            dst,
            weights,
            timestamps_ms,
        })
    }

    pub fn temporal(self) -> bool {
        self.timestamps_ms.is_some()
    }

    pub(crate) fn rows(self) -> impl Iterator<Item = (u32, u32, f32)> + Clone + 'a {
        self.src
            .iter()
            .zip(self.dst)
            .enumerate()
            .map(move |(i, (&u, &v))| (u, v, self.weights.map_or(1., |w| w[i])))
    }
}

fn vertex_count(hint: Option<usize>, max_id: Option<u32>, typed_nodes: usize) -> Result<usize> {
    let inferred = max_id
        .map_or(0, |v| u64::from(v) + 1)
        .max(typed_nodes as u64);
    let nodes = hint.map_or(inferred, |n| n as u64);
    if nodes < inferred || nodes > u64::from(u32::MAX) || nodes >= usize::MAX as u64 {
        return Err(Error::InvalidArgument(format!(
            "invalid vertex count {nodes}, need at least {inferred} and at most u32::MAX"
        )));
    }
    Ok(nodes as usize)
}

/// Convert counts into insertion cursors in place. The final CSR keeps only indptr.
pub(crate) fn row_layout(mut counts: Vec<usize>) -> Result<(Vec<i64>, Vec<usize>, usize)> {
    let mut indptr = Vec::with_capacity(counts.len() + 1);
    let mut total = 0usize;
    indptr.push(0);
    for count in &mut counts {
        let start = total;
        total = total
            .checked_add(*count)
            .ok_or_else(|| Error::InvalidArgument("edge count overflow".into()))?;
        *count = start;
        indptr.push(
            i64::try_from(total)
                .map_err(|_| Error::InvalidArgument("CSR exceeds i64 range".into()))?,
        );
    }
    Ok((indptr, counts, total))
}

/// Order payload-bearing input by destination, semantic key and original
/// ordinal. Parallel edges must survive the same permutation on disk.
pub(crate) type EdgePosition = (u32, usize);

pub(crate) fn ordered_positions<K: Ord>(
    nodes: usize,
    endpoints: impl Iterator<Item = (u32, u32)> + Clone,
    directed: bool,
    key: impl Fn(usize) -> K,
) -> Result<(Vec<i64>, Vec<EdgePosition>)> {
    let mut counts = vec![0usize; nodes];
    for (u, v) in endpoints.clone() {
        counts[u as usize] += 1;
        if !directed && u != v {
            counts[v as usize] += 1;
        }
    }
    let (indptr, mut cursor, entries) = row_layout(counts)?;
    let mut order = vec![(0, 0); entries];
    for (i, (u, v)) in endpoints.enumerate() {
        let mut insert = |src: u32, dst: u32| {
            let j = &mut cursor[src as usize];
            order[*j] = (dst, i);
            *j += 1;
        };
        insert(u, v);
        if !directed && u != v {
            insert(v, u)
        }
    }
    drop(cursor);
    for span in indptr.windows(2) {
        order[span[0] as usize..span[1] as usize]
            .sort_unstable_by_key(|&(v, pos)| (v, key(pos), pos));
    }
    Ok((indptr, order))
}

impl CsrGraph {
    /// Build a typed [`CsrGraph`] from `(src, dst, weight, edge_type, edge_seq_id)` tuples
    /// and optional `node_types` via two-pass counting sort + per-row destination sorting.
    pub fn from_typed_edges(
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32, u16, i64)],
        node_types: Option<Vec<u16>>,
        directed: bool,
    ) -> Result<Self> {
        Self::from_typed_observations(num_nodes_hint, edges, node_types, directed, None)
    }

    /// Sort source positions with their destinations. Looking up values by
    /// endpoints would merge parallel observations with different attributes.
    pub fn from_typed_observations(
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32, u16, i64)],
        node_types: Option<Vec<u16>>,
        directed: bool,
        timestamps_ms: Option<&[i64]>,
    ) -> Result<Self> {
        if timestamps_ms.is_some_and(|ts| ts.len() != edges.len()) {
            return Err(Error::InvalidArgument(
                "typed timestamp length mismatch".into(),
            ));
        }
        let mut max_id: Option<u32> = None;
        for &(u, v, w, _, _) in edges {
            if !w.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite edge weight {} on ({}, {})",
                    w, u, v
                )));
            }
            let m = u.max(v);
            max_id = Some(max_id.map_or(m, |cur| cur.max(m)));
        }
        let num_nodes = vertex_count(
            num_nodes_hint,
            max_id,
            node_types.as_ref().map_or(0, Vec::len),
        )?;

        let padded_node_types = node_types.map(|mut nt| {
            if nt.len() < num_nodes {
                nt.resize(num_nodes, 0);
            }
            nt
        });

        if num_nodes == 0 {
            return Self::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed)?
                .with_node_types(padded_node_types)?
                .with_edge_types(Some(Vec::new()))?
                .with_edge_seq_ids(Some(Vec::new()))?
                .with_timestamps_ms(timestamps_ms.map(|_| Vec::new()));
        }

        let any_nonzero_seq = edges.iter().any(|e| e.4 != 0);
        let (indptr, order) =
            ordered_positions(num_nodes, edges.iter().map(|e| (e.0, e.1)), directed, |i| {
                (edges[i].3, edges[i].4, timestamps_ms.map(|ts| ts[i]))
            })?;
        let total_edges = order.len();
        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        let mut edge_types = Vec::with_capacity(total_edges);
        let mut edge_seq_ids = if any_nonzero_seq {
            Some(Vec::with_capacity(total_edges))
        } else {
            None
        };
        let mut stamps = timestamps_ms.map(|_| Vec::with_capacity(total_edges));
        for (dst, pos) in order {
            let (_, _, w, et, seq) = edges[pos];
            if let (Some(output), Some(ts)) = (&mut stamps, timestamps_ms) {
                output.push(ts[pos]);
            }
            indices.push(dst);
            weights.push(w);
            edge_types.push(et);
            if let Some(ref mut sv) = edge_seq_ids {
                sv.push(seq);
            }
        }

        Self::build_validated(num_nodes, indptr, indices, weights, directed, true)?
            .with_node_types(padded_node_types)?
            .with_edge_types(Some(edge_types))?
            .with_edge_seq_ids(edge_seq_ids)?
            .with_timestamps_ms(stamps)
    }

    pub fn from_edge_columns(
        hint: Option<usize>,
        columns: EdgeColumns<'_>,
        directed: bool,
    ) -> Result<Self> {
        let rows = columns.rows();
        match columns.timestamps_ms {
            Some(ts) => Self::assemble_temporal_edges(
                hint,
                rows.zip(ts).map(|((u, v, w), &t)| (u, v, w, t)),
                directed,
            ),
            None => Self::assemble_edges(hint, rows, directed),
        }
    }

    /// Build a temporal [`CsrGraph`] from `(src, dst, weight, timestamp_ms)` tuples via two-pass
    /// counting sort + per-row destination sorting while keeping `timestamps_ms` aligned.
    pub fn from_temporal_edges(
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32, i64)],
        directed: bool,
    ) -> Result<Self> {
        Self::assemble_temporal_edges(num_nodes_hint, edges.iter().copied(), directed)
    }

    fn assemble_temporal_edges(
        num_nodes_hint: Option<usize>,
        edges: impl Iterator<Item = (u32, u32, f32, i64)> + Clone,
        directed: bool,
    ) -> Result<Self> {
        let num_nodes = vertex_count(
            num_nodes_hint,
            edges.clone().map(|(u, v, _, _)| u.max(v)).max(),
            0,
        )?;
        if num_nodes == 0 {
            return Self::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed)?
                .with_timestamps_ms(Some(Vec::new()));
        }

        let mut row_counts = vec![0_usize; num_nodes];
        for (u, v, _, _) in edges.clone() {
            row_counts[u as usize] += 1;
            if !directed && u != v {
                row_counts[v as usize] += 1;
            }
        }

        let (indptr, mut write_pos, total_edges) = row_layout(row_counts)?;
        let mut triples = vec![(0_u32, 0.0_f32, 0_i64); total_edges];

        for (u, v, w, ts) in edges {
            let pu = write_pos[u as usize];
            triples[pu] = (v, w, ts);
            write_pos[u as usize] = pu + 1;
            if !directed && u != v {
                let pv = write_pos[v as usize];
                triples[pv] = (u, w, ts);
                write_pos[v as usize] = pv + 1;
            }
        }

        drop(write_pos);
        for u in 0..num_nodes {
            let s = indptr[u] as usize;
            let e = indptr[u + 1] as usize;
            if e - s > 1 {
                triples[s..e].sort_unstable_by_key(|a| (a.0, a.2));
            }
        }

        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        let mut timestamps = Vec::with_capacity(total_edges);
        for (dst, w, ts) in triples {
            indices.push(dst);
            weights.push(w);
            timestamps.push(ts);
        }

        Self::build_validated(num_nodes, indptr, indices, weights, directed, true)?
            .with_timestamps_ms(Some(timestamps))
    }

    /// Build a [`CsrGraph`] from an in-memory `(src, dst, weight)` edge slice via two-pass counting sort
    /// followed by per-row destination sorting for $O(\log d_u)$ binary-search edge lookups.
    pub fn from_edges(
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32)],
        directed: bool,
    ) -> Result<Self> {
        Self::assemble_edges(num_nodes_hint, edges.iter().copied(), directed)
    }

    fn assemble_edges(
        num_nodes_hint: Option<usize>,
        edges: impl Iterator<Item = (u32, u32, f32)> + Clone,
        directed: bool,
    ) -> Result<Self> {
        let num_nodes = vertex_count(
            num_nodes_hint,
            edges.clone().map(|(u, v, _)| u.max(v)).max(),
            0,
        )?;
        if num_nodes == 0 {
            return Self::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed);
        }

        let mut row_counts = vec![0_usize; num_nodes];
        for (u, v, _) in edges.clone() {
            row_counts[u as usize] += 1;
            if !directed && u != v {
                row_counts[v as usize] += 1;
            }
        }

        let (indptr, mut write_pos, total_edges) = row_layout(row_counts)?;
        let mut pairs = vec![(0_u32, 0.0_f32); total_edges];

        for (u, v, w) in edges {
            let pos_u = write_pos[u as usize];
            pairs[pos_u] = (v, w);
            write_pos[u as usize] = pos_u + 1;

            if !directed && u != v {
                let pos_v = write_pos[v as usize];
                pairs[pos_v] = (u, w);
                write_pos[v as usize] = pos_v + 1;
            }
        }

        drop(write_pos);
        // Sort each row by destination for binary search.
        for u in 0..num_nodes {
            let s = indptr[u] as usize;
            let e = indptr[u + 1] as usize;
            if e - s > 1 {
                pairs[s..e].sort_unstable_by_key(|a| a.0);
            }
        }

        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        for (dst, w) in pairs {
            indices.push(dst);
            weights.push(w);
        }

        Self::build_validated(num_nodes, indptr, indices, weights, directed, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_layout_reuses_counts_with_empty_rows() -> Result<()> {
        let counts = vec![0, 3, 0, 1, 0];
        let ptr = counts.as_ptr();
        let (indptr, cursors, total) = row_layout(counts)?;
        assert_eq!(cursors.as_ptr(), ptr);
        assert_eq!(indptr, [0, 0, 3, 3, 4, 4]);
        assert_eq!(cursors, [0, 0, 3, 3, 4]);
        assert_eq!(total, 4);
        assert!(row_layout(vec![usize::MAX, 1]).is_err());
        Ok(())
    }

    #[test]
    fn typed_graph_checks_vertex_domain_before_padding() -> Result<()> {
        for edges in [[(u32::MAX, 0, 1., 1, 3)], [(0, u32::MAX, 1., 1, 3)]] {
            assert!(matches!(
                CsrGraph::from_typed_edges(None, &edges, Some(vec![2]), true),
                Err(Error::InvalidArgument(_))
            ));
        }
        assert!(CsrGraph::from_typed_edges(Some(1), &[], Some(vec![1, 2]), true).is_err());
        let graph = CsrGraph::from_typed_edges(None, &[], Some(vec![1, 2]), true)?;
        assert_eq!(graph.num_nodes, 2);
        let padded =
            CsrGraph::from_typed_edges(Some(3), &[(0, 1, 1., 1, 42)], Some(vec![2]), false)?;
        assert_eq!(padded.node_types.as_deref(), Some(&[2, 0, 0][..]));
        Ok(())
    }
}
