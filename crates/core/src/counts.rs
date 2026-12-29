//! Logical edge counts and validation of expanded undirected adjacency.
//! Graph counts are fixed when a snapshot is published. Reverse indices and
//! device replicas never contribute to them.

use crate::{CsrGraph, Error, Result};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgeCounts {
    /// Number of stored adjacency entries.
    pub entries: usize,
    /// Each retained input relationship counts once.
    pub logical: usize,
    /// All self-loop entries, including multiple loops on the same vertex.
    pub self_loops: usize,
}

impl EdgeCounts {
    /// Only for writers that expanded logical records themselves or validated
    /// both directions separately. Arithmetic alone cannot establish symmetry.
    pub(crate) fn from_expanded(directed: bool, entries: usize, self_loops: usize) -> Result<Self> {
        let nonloops = entries.checked_sub(self_loops).ok_or_else(invalid_counts)?;
        if !directed && !nonloops.is_multiple_of(2) {
            return Err(invalid_counts());
        }
        let logical = if directed {
            entries
        } else {
            self_loops + nonloops / 2
        };
        Ok(Self {
            entries,
            logical,
            self_loops,
        })
    }

    pub(crate) fn read(
        directed: bool,
        entries: usize,
        logical: Option<usize>,
        loops: Option<usize>,
    ) -> Result<Self> {
        let counts = Self::from_expanded(directed, entries, loops.ok_or_else(invalid_counts)?)?;
        if logical != Some(counts.logical) {
            return Err(invalid_counts());
        }
        Ok(counts)
    }

    pub(crate) fn ipc_metadata(self, directed: bool) -> HashMap<String, String> {
        HashMap::from([
            ("directed".into(), directed.to_string()),
            ("tg_layout".into(), "expanded-csr-v1".into()),
            ("edge_num".into(), self.entries.to_string()),
            ("logical_edges".into(), self.logical.to_string()),
            ("self_loops".into(), self.self_loops.to_string()),
        ])
    }
}

fn invalid_counts() -> Error {
    Error::InvalidArgument("missing or inconsistent expanded CSR edge counts".into())
}

impl CsrGraph {
    /// Count parallel entries. No allocation and no implicit CSR compaction.
    pub(crate) fn multiplicity(&self, src: u32, dst: u32) -> usize {
        let u = src as usize;
        if u >= self.num_nodes {
            return 0;
        }
        let row = &self.indices[self.indptr[u] as usize..self.indptr[u + 1] as usize];
        if self.rows_sorted {
            row.partition_point(|&v| v <= dst) - row.partition_point(|&v| v < dst)
        } else {
            row.iter().filter(|&&v| v == dst).count()
        }
    }

    pub(crate) fn require_scalar_ipc(&self) -> Result<()> {
        if self.node_properties.is_some() || self.edge_properties.is_some() {
            return Err(Error::InvalidArgument(
                "scalar IPC export cannot preserve Arrow property tables, use GraphAr".into(),
            ));
        }
        Ok(())
    }

    /// Validate before creating any output or indexing optional columns.
    pub(crate) fn validate_persisted_fields(&self) -> Result<()> {
        if self
            .node_properties
            .as_ref()
            .is_some_and(|table| table.num_rows() != self.num_nodes)
            || self
                .edge_properties
                .as_ref()
                .is_some_and(|table| table.num_rows() != self.indices.len())
        {
            return Err(Error::InvalidArgument(
                "property rows disagree with CSR layout".into(),
            ));
        }
        if !self.directed && self.edge_properties.is_some() {
            return Err(Error::InvalidArgument(
                "cannot verify mirrored Arrow edge properties on undirected graphs".into(),
            ));
        }
        if self
            .node_names
            .as_ref()
            .is_some_and(|v| v.len() != self.num_nodes)
            || self
                .node_types
                .as_ref()
                .is_some_and(|v| v.len() != self.num_nodes)
        {
            return Err(Error::InvalidArgument(
                "invalid vertex column length".into(),
            ));
        }
        self.validate_undirected()
    }

    /// Validate mirrored weights and optional scalar attributes as multisets.
    /// Sorted CSR uses scratch proportional to the largest parallel-edge group.
    pub fn validate_undirected(&self) -> Result<()> {
        let entries = self.indices.len();
        if self.weights.len() != entries
            || self
                .timestamps_ms
                .as_ref()
                .is_some_and(|v| v.len() != entries)
            || self.edge_types.as_ref().is_some_and(|v| v.len() != entries)
            || self
                .edge_seq_ids
                .as_ref()
                .is_some_and(|v| v.len() != entries)
        {
            return Err(Error::InvalidArgument("invalid edge column length".into()));
        }
        if self.directed {
            return Ok(());
        }
        let payload = |pos: usize| {
            (
                self.weights[pos].to_bits(),
                self.timestamps_ms.as_ref().map(|ts| ts[pos]),
                self.edge_types.as_ref().map(|et| et[pos]),
                self.edge_seq_ids.as_ref().map(|seq| seq[pos]),
            )
        };
        let mismatch = |u: usize, v: usize| {
            Error::InvalidArgument(format!(
                "undirected CSR has unequal mirrored entries between {u} and {v}"
            ))
        };
        // A caller may supply unsorted CSR. Keep the caller's storage order and
        // sort an index permutation only for this case.
        let permutation = (!self.rows_sorted).then(|| {
            let mut positions = (0..self.indices.len()).collect::<Vec<_>>();
            for span in self.indptr.windows(2) {
                positions[span[0] as usize..span[1] as usize]
                    .sort_unstable_by_key(|&i| self.indices[i]);
            }
            positions
        });
        let at = |i: usize| permutation.as_ref().map_or(i, |p| p[i]);
        let mut left = Vec::new();
        let mut right = Vec::new();
        for u in 0..self.num_nodes {
            let mut first = self.indptr[u] as usize;
            let end = self.indptr[u + 1] as usize;
            while first < end {
                let v = self.indices[at(first)] as usize;
                let mut next = first + 1;
                while next < end && self.indices[at(next)] as usize == v {
                    next += 1;
                }
                if u != v {
                    let mut lo = self.indptr[v] as usize;
                    let limit = self.indptr[v + 1] as usize;
                    let mut hi = limit;
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if (self.indices[at(mid)] as usize) < u {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    let mut stop = lo;
                    while stop < limit && self.indices[at(stop)] as usize == u {
                        stop += 1;
                    }
                    if stop - lo != next - first {
                        return Err(mismatch(u, v));
                    }
                    if u < v && next - first == 1 && payload(at(first)) != payload(at(lo)) {
                        return Err(mismatch(u, v));
                    }
                    if u < v && next - first > 1 {
                        left.clear();
                        right.clear();
                        left.extend((first..next).map(|i| payload(at(i))));
                        right.extend((lo..stop).map(|i| payload(at(i))));
                        left.sort_unstable();
                        right.sort_unstable();
                        if left != right {
                            return Err(mismatch(u, v));
                        }
                    }
                }
                first = next;
            }
        }
        Ok(())
    }
}
