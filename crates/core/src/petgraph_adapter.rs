//! Zero-copy read-only `petgraph::visit` trait implementation over [`CsrGraph`].
//!
//! All 35 built-in TideGraph operators run natively on 64-byte aligned CSR buffers without
//! runtime delegation to external graph crates. These adapters allow downstream Rust applications
//! and CI ground-truth parity benchmarks (`petgraph` / `rustworkx-core`) to traverse a [`CsrGraph`]
//! zero-copy without converting edges into an adjacency list.

use petgraph::visit::{
    Data, EdgeCount, EdgeIndexable, EdgeRef, GraphBase, GraphProp, IntoEdgeReferences, IntoEdges,
    IntoEdgesDirected, IntoNeighbors, IntoNeighborsDirected, IntoNodeIdentifiers,
    IntoNodeReferences, NodeCompactIndexable, NodeCount, NodeIndexable, VisitMap, Visitable,
};
use petgraph::{Directed, Direction};

use crate::graph::{CsrGraph, IncomingCscIndex};
use std::sync::Arc;

/// Compact 64-bit word bitset implementing [`petgraph::visit::VisitMap<u32>`].
#[derive(Debug, Clone)]
pub struct BitVisitMap {
    words: Vec<u64>,
}

impl BitVisitMap {
    /// Allocate a zeroed visit bitset for `num_nodes` vertices.
    pub fn new(num_nodes: usize) -> Self {
        Self {
            words: vec![0_u64; num_nodes.div_ceil(64)],
        }
    }

    /// Clear all bits in-place without freeing memory.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }
}

impl VisitMap<u32> for BitVisitMap {
    #[inline]
    fn visit(&mut self, a: u32) -> bool {
        let idx = a as usize;
        let word_idx = idx >> 6;
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        let mask = 1_u64 << (idx & 63);
        let was_visited = (self.words[word_idx] & mask) != 0;
        self.words[word_idx] |= mask;
        !was_visited
    }

    #[inline]
    fn is_visited(&self, a: &u32) -> bool {
        let idx = *a as usize;
        let word_idx = idx >> 6;
        if word_idx >= self.words.len() {
            return false;
        }
        (self.words[word_idx] & (1_u64 << (idx & 63))) != 0
    }

    #[inline]
    fn unvisit(&mut self, a: u32) -> bool {
        let idx = a as usize;
        let word_idx = idx >> 6;
        if word_idx >= self.words.len() {
            return false;
        }
        let mask = 1_u64 << (idx & 63);
        let was_visited = (self.words[word_idx] & mask) != 0;
        self.words[word_idx] &= !mask;
        was_visited
    }
}

/// Lightweight zero-copy edge reference borrowing an edge slot from [`CsrGraph`].
#[derive(Debug, Clone, Copy)]
pub struct CsrEdgeRef<'a> {
    edge_idx: usize,
    src: u32,
    dst: u32,
    weight: &'a f32,
}

impl<'a> EdgeRef for CsrEdgeRef<'a> {
    type NodeId = u32;
    type EdgeId = usize;
    type Weight = f32;

    #[inline]
    fn source(&self) -> Self::NodeId {
        self.src
    }

    #[inline]
    fn target(&self) -> Self::NodeId {
        self.dst
    }

    #[inline]
    fn weight(&self) -> &Self::Weight {
        self.weight
    }

    #[inline]
    fn id(&self) -> Self::EdgeId {
        self.edge_idx
    }
}

impl GraphBase for CsrGraph {
    type NodeId = u32;
    type EdgeId = usize;
}

impl Data for CsrGraph {
    type NodeWeight = ();
    type EdgeWeight = f32;
}

impl GraphProp for CsrGraph {
    type EdgeType = Directed;

    #[inline]
    fn is_directed(&self) -> bool {
        self.directed
    }
}

impl NodeCount for CsrGraph {
    #[inline]
    fn node_count(&self) -> usize {
        self.num_nodes
    }
}

impl NodeIndexable for CsrGraph {
    #[inline]
    fn node_bound(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    fn to_index(&self, a: Self::NodeId) -> usize {
        a as usize
    }

    #[inline]
    fn from_index(&self, i: usize) -> Self::NodeId {
        i as u32
    }
}

impl NodeCompactIndexable for CsrGraph {}

impl EdgeCount for CsrGraph {
    #[inline]
    fn edge_count(&self) -> usize {
        self.indices.len()
    }
}

impl EdgeIndexable for CsrGraph {
    #[inline]
    fn edge_bound(&self) -> usize {
        self.indices.len()
    }

    #[inline]
    fn to_index(&self, a: Self::EdgeId) -> usize {
        a
    }

    #[inline]
    fn from_index(&self, i: usize) -> Self::EdgeId {
        i
    }
}

impl Visitable for CsrGraph {
    type Map = BitVisitMap;

    #[inline]
    fn visit_map(&self) -> Self::Map {
        BitVisitMap::new(self.num_nodes)
    }

    #[inline]
    fn reset_map(&self, map: &mut Self::Map) {
        map.clear();
    }
}

impl IntoNodeIdentifiers for &CsrGraph {
    type NodeIdentifiers = std::ops::Range<u32>;

    #[inline]
    fn node_identifiers(self) -> Self::NodeIdentifiers {
        0..(self.num_nodes as u32)
    }
}

/// Iterator over `(u32, &())` node references.
pub struct CsrNodeRefs {
    cur: u32,
    end: u32,
}

static UNIT_WEIGHT: () = ();

impl Iterator for CsrNodeRefs {
    type Item = (u32, &'static ());

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur < self.end {
            let id = self.cur;
            self.cur += 1;
            Some((id, &UNIT_WEIGHT))
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = (self.end - self.cur) as usize;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for CsrNodeRefs {}

impl IntoNodeReferences for &CsrGraph {
    type NodeRef = (u32, &'static ());
    type NodeReferences = CsrNodeRefs;

    #[inline]
    fn node_references(self) -> Self::NodeReferences {
        CsrNodeRefs {
            cur: 0,
            end: self.num_nodes as u32,
        }
    }
}

impl<'a> IntoNeighbors for &'a CsrGraph {
    type Neighbors = std::iter::Copied<std::slice::Iter<'a, u32>>;

    #[inline]
    fn neighbors(self, a: Self::NodeId) -> Self::Neighbors {
        let u = a as usize;
        if u >= self.num_nodes {
            return [].iter().copied();
        }
        let s = self.indptr[u] as usize;
        let e = self.indptr[u + 1] as usize;
        self.indices[s..e].iter().copied()
    }
}

/// Incoming iteration pins a CSC or uses a bounded scan when the index does
/// not fit. The petgraph trait cannot return an admission error.
pub enum CsrDirectedNeighbors<'a> {
    Adjacent(std::slice::Iter<'a, u32>),
    Incoming(CsrVertexEdges<'a>),
}

impl Iterator for CsrDirectedNeighbors<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Adjacent(iter) => iter.next().copied(),
            Self::Incoming(edges) => edges.next().map(|edge| edge.src),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = match self {
            Self::Adjacent(iter) => iter.len(),
            Self::Incoming(edges) => edges.remaining(),
        };
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for CsrDirectedNeighbors<'_> {}

impl<'a> IntoNeighborsDirected for &'a CsrGraph {
    type NeighborsDirected = CsrDirectedNeighbors<'a>;

    #[inline]
    fn neighbors_directed(self, n: Self::NodeId, d: Direction) -> Self::NeighborsDirected {
        let u = n as usize;
        if u >= self.num_nodes {
            return CsrDirectedNeighbors::Adjacent([].iter());
        }
        if d == Direction::Incoming && self.directed {
            return CsrDirectedNeighbors::Incoming(self.edges_directed(n, d));
        }
        let start = self.indptr[u] as usize;
        let end = self.indptr[u + 1] as usize;
        CsrDirectedNeighbors::Adjacent(self.indices[start..end].iter())
    }
}

/// Zero-copy outgoing or incoming edge iterator for a single vertex.
pub enum CsrVertexEdges<'a> {
    /// Outgoing CSR slice `[start..end)`.
    Outgoing {
        src: u32,
        pos: usize,
        end: usize,
        indices: &'a [u32],
        weights: &'a [f32],
    },
    /// Incoming CSC slice `[start..end)`.
    Incoming {
        dst: u32,
        pos: usize,
        end: usize,
        index: Arc<IncomingCscIndex>,
        weights: &'a [f32],
    },
    Scan {
        dst: u32,
        all: CsrAllEdges<'a>,
    },
}

impl CsrVertexEdges<'_> {
    fn remaining(&self) -> usize {
        match self {
            Self::Incoming { pos, end, .. } | Self::Outgoing { pos, end, .. } => end - pos,
            Self::Scan { dst, all } => all.graph.indices[all.cur_edge..]
                .iter()
                .filter(|&&v| v == *dst)
                .count(),
        }
    }
}

impl<'a> Iterator for CsrVertexEdges<'a> {
    type Item = CsrEdgeRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Outgoing {
                src,
                pos,
                end,
                indices,
                weights,
            } => {
                if *pos < *end {
                    let p = *pos;
                    *pos += 1;
                    Some(CsrEdgeRef {
                        edge_idx: p,
                        src: *src,
                        dst: indices[p],
                        weight: &weights[p],
                    })
                } else {
                    None
                }
            }
            Self::Scan { dst, all } => all.find(|e| e.dst == *dst),
            Self::Incoming {
                dst,
                pos,
                end,
                index,
                weights,
            } => {
                if *pos < *end {
                    let p = *pos;
                    *pos += 1;
                    let eid = index.edge_ids[p];
                    Some(CsrEdgeRef {
                        edge_idx: eid,
                        src: index.srcs[p],
                        dst: *dst,
                        weight: &weights[eid],
                    })
                } else {
                    None
                }
            }
        }
    }
}

impl<'a> IntoEdges for &'a CsrGraph {
    type Edges = CsrVertexEdges<'a>;

    #[inline]
    fn edges(self, a: Self::NodeId) -> Self::Edges {
        let u = a as usize;
        if u >= self.num_nodes {
            return CsrVertexEdges::Outgoing {
                src: a,
                pos: 0,
                end: 0,
                indices: &[],
                weights: &[],
            };
        }
        let s = self.indptr[u] as usize;
        let e = self.indptr[u + 1] as usize;
        CsrVertexEdges::Outgoing {
            src: a,
            pos: s,
            end: e,
            indices: &self.indices,
            weights: &self.weights,
        }
    }
}

impl<'a> IntoEdgesDirected for &'a CsrGraph {
    type EdgesDirected = CsrVertexEdges<'a>;

    #[inline]
    fn edges_directed(self, a: Self::NodeId, dir: Direction) -> Self::EdgesDirected {
        match dir {
            Direction::Outgoing => self.edges(a),
            Direction::Incoming => {
                let u = a as usize;
                if u >= self.num_nodes {
                    return CsrVertexEdges::Outgoing {
                        src: a,
                        pos: 0,
                        end: 0,
                        indices: &[],
                        weights: &[],
                    };
                }
                let Ok(csc) = self.incoming_csc() else {
                    return CsrVertexEdges::Scan {
                        dst: a,
                        all: self.edge_references(),
                    };
                };
                let s = csc.indptr[u];
                let e = csc.indptr[u + 1];
                CsrVertexEdges::Incoming {
                    dst: a,
                    pos: s,
                    end: e,
                    index: csc,
                    weights: &self.weights,
                }
            }
        }
    }
}

/// Full-graph zero-copy edge reference iterator across all CSR rows.
pub struct CsrAllEdges<'a> {
    graph: &'a CsrGraph,
    cur_node: usize,
    cur_edge: usize,
    total_edges: usize,
}

impl<'a> Iterator for CsrAllEdges<'a> {
    type Item = CsrEdgeRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur_edge >= self.total_edges {
            return None;
        }
        while self.cur_node < self.graph.num_nodes
            && (self.graph.indptr[self.cur_node + 1] as usize) <= self.cur_edge
        {
            self.cur_node += 1;
        }
        let p = self.cur_edge;
        self.cur_edge += 1;
        Some(CsrEdgeRef {
            edge_idx: p,
            src: self.cur_node as u32,
            dst: self.graph.indices[p],
            weight: &self.graph.weights[p],
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.total_edges - self.cur_edge;
        (rem, Some(rem))
    }
}

impl<'a> ExactSizeIterator for CsrAllEdges<'a> {}

impl<'a> IntoEdgeReferences for &'a CsrGraph {
    type EdgeRef = CsrEdgeRef<'a>;
    type EdgeReferences = CsrAllEdges<'a>;

    #[inline]
    fn edge_references(self) -> Self::EdgeReferences {
        CsrAllEdges {
            graph: self,
            cur_node: 0,
            cur_edge: 0,
            total_edges: self.indices.len(),
        }
    }
}

/// Zero-copy [`petgraph::Undirected`] adapter view over a symmetric [`CsrGraph`].
///
/// Useful for downstream `petgraph` ecosystem functions constrained by
/// `GraphProp<EdgeType = petgraph::Undirected>`. For each undirected edge `{u, v}`,
/// [`IntoEdgeReferences`] emits only the canonical half `u <= v` once while [`IntoEdges`]
/// emits all incident edges of a queried vertex.
#[derive(Debug, Clone, Copy)]
pub struct UndirectedCsrView<'a>(pub &'a CsrGraph);

impl<'a> GraphBase for UndirectedCsrView<'a> {
    type NodeId = u32;
    type EdgeId = usize;
}

impl<'a> Data for UndirectedCsrView<'a> {
    type NodeWeight = ();
    type EdgeWeight = f32;
}

impl<'a> GraphProp for UndirectedCsrView<'a> {
    type EdgeType = petgraph::Undirected;

    #[inline]
    fn is_directed(&self) -> bool {
        false
    }
}

impl<'a> NodeCount for UndirectedCsrView<'a> {
    #[inline]
    fn node_count(&self) -> usize {
        self.0.num_nodes
    }
}

impl<'a> NodeIndexable for UndirectedCsrView<'a> {
    #[inline]
    fn node_bound(&self) -> usize {
        self.0.num_nodes
    }

    #[inline]
    fn to_index(&self, a: Self::NodeId) -> usize {
        a as usize
    }

    #[inline]
    fn from_index(&self, i: usize) -> Self::NodeId {
        i as u32
    }
}

impl<'a> NodeCompactIndexable for UndirectedCsrView<'a> {}

impl<'a> EdgeCount for UndirectedCsrView<'a> {
    #[inline]
    fn edge_count(&self) -> usize {
        self.0.indices.len() / 2
    }
}

impl<'a> EdgeIndexable for UndirectedCsrView<'a> {
    #[inline]
    fn edge_bound(&self) -> usize {
        self.0.indices.len()
    }

    #[inline]
    fn to_index(&self, a: Self::EdgeId) -> usize {
        a
    }

    #[inline]
    fn from_index(&self, i: usize) -> Self::EdgeId {
        i
    }
}

impl<'a> Visitable for UndirectedCsrView<'a> {
    type Map = BitVisitMap;

    #[inline]
    fn visit_map(&self) -> Self::Map {
        self.0.visit_map()
    }

    #[inline]
    fn reset_map(&self, map: &mut Self::Map) {
        self.0.reset_map(map);
    }
}

impl IntoNodeIdentifiers for &UndirectedCsrView<'_> {
    type NodeIdentifiers = std::ops::Range<u32>;

    #[inline]
    fn node_identifiers(self) -> Self::NodeIdentifiers {
        0..(self.0.num_nodes as u32)
    }
}

impl IntoNodeReferences for &UndirectedCsrView<'_> {
    type NodeRef = (u32, &'static ());
    type NodeReferences = CsrNodeRefs;

    #[inline]
    fn node_references(self) -> Self::NodeReferences {
        self.0.node_references()
    }
}

impl<'a> IntoNeighbors for &UndirectedCsrView<'a> {
    type Neighbors = std::iter::Copied<std::slice::Iter<'a, u32>>;

    #[inline]
    fn neighbors(self, a: Self::NodeId) -> Self::Neighbors {
        <&'a CsrGraph as IntoNeighbors>::neighbors(self.0, a)
    }
}

impl<'a> IntoNeighborsDirected for &UndirectedCsrView<'a> {
    type NeighborsDirected = CsrDirectedNeighbors<'a>;

    #[inline]
    fn neighbors_directed(self, n: Self::NodeId, d: Direction) -> Self::NeighborsDirected {
        self.0.neighbors_directed(n, d)
    }
}

impl<'a> IntoEdges for &UndirectedCsrView<'a> {
    type Edges = CsrVertexEdges<'a>;

    #[inline]
    fn edges(self, a: Self::NodeId) -> Self::Edges {
        self.0.edges(a)
    }
}

impl<'a> IntoEdgesDirected for &UndirectedCsrView<'a> {
    type EdgesDirected = CsrVertexEdges<'a>;

    #[inline]
    fn edges_directed(self, a: Self::NodeId, dir: Direction) -> Self::EdgesDirected {
        self.0.edges_directed(a, dir)
    }
}

/// Canonical undirected edge iterator emitting only `src <= dst` entries from a symmetric CSR.
pub struct CsrUndirectedCanonicalEdges<'a> {
    graph: &'a CsrGraph,
    cur_node: usize,
    cur_edge: usize,
    total_edges: usize,
}

impl<'a> Iterator for CsrUndirectedCanonicalEdges<'a> {
    type Item = CsrEdgeRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.cur_edge < self.total_edges {
            while self.cur_node < self.graph.num_nodes
                && (self.graph.indptr[self.cur_node + 1] as usize) <= self.cur_edge
            {
                self.cur_node += 1;
            }
            let p = self.cur_edge;
            self.cur_edge += 1;
            let src = self.cur_node as u32;
            let dst = self.graph.indices[p];
            if src <= dst {
                return Some(CsrEdgeRef {
                    edge_idx: p,
                    src,
                    dst,
                    weight: &self.graph.weights[p],
                });
            }
        }
        None
    }
}

impl<'a> IntoEdgeReferences for &UndirectedCsrView<'a> {
    type EdgeRef = CsrEdgeRef<'a>;
    type EdgeReferences = CsrUndirectedCanonicalEdges<'a>;

    #[inline]
    fn edge_references(self) -> Self::EdgeReferences {
        CsrUndirectedCanonicalEdges {
            graph: self.0,
            cur_node: 0,
            cur_edge: 0,
            total_edges: self.0.indices.len(),
        }
    }
}
