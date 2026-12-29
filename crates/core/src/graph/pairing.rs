//! Combine two sorted lists of weighted choices after global Top-K selection.
//! The forward and transposed lists use identical global vertex IDs.
use crate::{CancellationToken, CsrGraph, Error, Result};
use std::cmp::Ordering;

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NeighborPolicy {
    #[default]
    Directed,
    /// Keep a pair selected by either endpoint. A hub can exceed K neighbors.
    Union,
    /// Keep a pair only if both endpoints selected it.
    Mutual,
}

impl std::str::FromStr for NeighborPolicy {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "directed" => Ok(Self::Directed),
            "union" => Ok(Self::Union),
            "mutual" => Ok(Self::Mutual),
            _ => Err(Error::InvalidArgument(
                "neighbors must be directed, union or mutual".into(),
            )),
        }
    }
}

pub(crate) type Choice = (u32, u32, f32);

pub(crate) fn choices(tile: &CsrGraph, first: usize) -> impl Iterator<Item = Choice> + '_ {
    tile.indptr
        .windows(2)
        .enumerate()
        .flat_map(move |(row, span)| {
            (span[0] as usize..span[1] as usize)
                .map(move |i| ((first + row) as u32, tile.indices[i], tile.weights[i]))
        })
}

fn capacity<T>(n: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(out)
}

pub(crate) fn validate(
    tile: &CsrGraph,
    first: usize,
    nodes: usize,
    cancel: &CancellationToken,
) -> Result<()> {
    cancel.check()?;
    if !tile.directed
        || nodes > u32::MAX as usize
        || tile.num_nodes.checked_add(1) != Some(tile.indptr.len())
        || tile.indptr.first() != Some(&0)
        || tile.indptr.last().and_then(|&i| usize::try_from(i).ok()) != Some(tile.indices.len())
        || tile.indices.len() != tile.weights.len()
        || tile.indptr.windows(2).any(|w| w[0] > w[1])
        || first > nodes
        || tile.num_nodes > nodes - first
        || tile.node_names.is_some()
        || tile.node_types.is_some()
        || tile.node_properties.is_some()
        || tile.edge_properties.is_some()
        || tile.edge_types.is_some()
        || tile.timestamps_ms.is_some()
        || tile.edge_seq_ids.is_some()
    {
        return Err(Error::InvalidArgument(
            "expected plain directed Top-K choices".into(),
        ));
    }
    let mut prev = None;
    for (i, (u, v, w)) in choices(tile, first).enumerate() {
        if i % 4096 == 0 {
            cancel.check()?;
        }
        if !w.is_finite() || v as usize >= nodes || u == v || prev.is_some_and(|p| p >= (u, v)) {
            return Err(Error::InvalidArgument(
                "Top-K rows require sorted unique neighbors without loops".into(),
            ));
        }
        prev = Some((u, v));
    }
    Ok(())
}

pub(crate) struct Merged {
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

impl Merged {
    pub(crate) fn tile(self, rows: usize) -> Result<CsrGraph> {
        CsrGraph::new_tile(rows, self.indptr, self.indices, self.weights)
    }
}

pub(crate) fn merge(
    range: std::ops::Range<usize>,
    mut forward: impl Iterator<Item = Choice>,
    mut reverse: impl Iterator<Item = Choice>,
    capacity_edges: usize,
    policy: NeighborPolicy,
    cancel: &CancellationToken,
) -> Result<Merged> {
    let mut indptr = capacity(range.len() + 1)?;
    let mut indices = capacity(capacity_edges)?;
    let mut weights = capacity(capacity_edges)?;
    indptr.push(0);
    visit(
        || Ok(forward.next()),
        || Ok(reverse.next()),
        policy,
        cancel,
        |(u, v, w)| {
            if !range.contains(&(u as usize)) || indices.len() == capacity_edges {
                return Err(Error::Internal(
                    "paired adjacency exceeds admitted range".into(),
                ));
            }
            while indptr.len() <= u as usize - range.start {
                indptr.push(indices.len() as i64);
            }
            indices.push(v);
            weights.push(w);
            Ok(())
        },
    )?;
    indptr.resize(range.len() + 1, indices.len() as i64);
    Ok(Merged {
        indptr,
        indices,
        weights,
    })
}

/// Merge global keys in order. Drain both sides even for Mutual so errors
/// and checksum failures in a discarded tail still abort publication.
pub(crate) fn visit(
    mut forward: impl FnMut() -> Result<Option<Choice>>,
    mut reverse: impl FnMut() -> Result<Option<Choice>>,
    policy: NeighborPolicy,
    cancel: &CancellationToken,
    mut emit: impl FnMut(Choice) -> Result<()>,
) -> Result<()> {
    let mut a = forward()?;
    let mut b = reverse()?;
    let mut visited = 0usize;
    while a.is_some() || b.is_some() {
        if visited.is_multiple_of(4096) {
            cancel.check()?;
        }
        visited += 1;
        let order = match (a, b) {
            (Some((u, v, _)), Some((s, t, _))) => (u, v).cmp(&(s, t)),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => break,
        };
        match (order, a, b) {
            (Ordering::Equal, Some((u, v, x)), Some((_, _, y))) => {
                // Total order keeps mirrored signed zero bit-identical.
                emit((u, v, if x.total_cmp(&y).is_lt() { y } else { x }))?;
                a = forward()?;
                b = reverse()?;
            }
            (Ordering::Less, Some(edge), _) => {
                if policy == NeighborPolicy::Union {
                    emit(edge)?;
                }
                a = forward()?;
            }
            (Ordering::Greater, _, Some(edge)) => {
                if policy == NeighborPolicy::Union {
                    emit(edge)?;
                }
                b = reverse()?;
            }
            _ => return Err(Error::Internal("invalid Top-K merge order".into())),
        }
    }
    Ok(())
}

impl CsrGraph {
    /// Consume the plain, sorted directed choices before attaching node labels.
    pub fn pair_top_k(self, policy: NeighborPolicy, cancel: &CancellationToken) -> Result<Self> {
        if policy == NeighborPolicy::Directed {
            return Ok(self);
        }
        cancel.check()?;
        let n = self.num_nodes;
        validate(&self, 0, n, cancel)?;
        let mut cursor = capacity(n)?;
        cursor.resize(n, 0usize);
        for &v in &self.indices {
            cursor[v as usize] += 1;
        }
        let mut start = 0;
        for value in &mut cursor {
            let count = *value;
            *value = start;
            start += count;
        }
        let mut reverse = capacity(start)?;
        reverse.resize(start, (0, 0, 0.));
        for (i, (u, v, w)) in choices(&self, 0).enumerate() {
            if i % 4096 == 0 {
                cancel.check()?;
            }
            let pos = &mut cursor[v as usize];
            reverse[*pos] = (v, u, w);
            *pos += 1;
        }
        drop(cursor);
        let cap = if policy == NeighborPolicy::Union {
            start
                .checked_mul(2)
                .ok_or_else(|| Error::InvalidArgument("paired edge count overflow".into()))?
        } else {
            start
        };
        let mut result = merge(
            0..n,
            choices(&self, 0),
            reverse.into_iter(),
            cap,
            policy,
            cancel,
        )?;
        drop(self);
        result.indices.shrink_to_fit();
        result.weights.shrink_to_fit();
        cancel.check()?;
        Self::new_with_direction(n, result.indptr, result.indices, result.weights, false)
    }
}
