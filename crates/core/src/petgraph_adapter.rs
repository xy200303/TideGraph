//! Zero-copy read-only `petgraph::visit` trait implementation over [`CsrGraph`].
//!
//! Enables `rustworkx-core` and `petgraph` algorithms (Brandes betweenness, closeness, A*,
//! Bellman-Ford, Kruskal MST, articulation points) to operate directly on 64-byte aligned
//! TideGraph CSR buffers without copying edges into an adjacency list.

use petgraph::visit::{
    Data, EdgeCount, EdgeIndexable, EdgeRef, GraphBase, GraphProp, IntoEdgeReferences, IntoEdges,
    IntoEdgesDirected, IntoNeighbors, IntoNeighborsDirected, IntoNodeIdentifiers,
    IntoNodeReferences, NodeCompactIndexable, NodeCount, NodeIndexable, VisitMap, Visitable,
};
use petgraph::{Directed, Direction};

use crate::graph::CsrGraph;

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

/// Directed neighbor iterator supporting both `Outgoing` ($O(1)$ CSR slice) and `Incoming` ($O(1)$ lazy CSC slice).
pub struct CsrDirectedNeighbors<'a> {
    inner: std::slice::Iter<'a, u32>,
}

impl<'a> Iterator for CsrDirectedNeighbors<'a> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().copied()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<'a> ExactSizeIterator for CsrDirectedNeighbors<'a> {}

impl<'a> IntoNeighborsDirected for &'a CsrGraph {
    type NeighborsDirected = CsrDirectedNeighbors<'a>;

    #[inline]
    fn neighbors_directed(self, n: Self::NodeId, d: Direction) -> Self::NeighborsDirected {
        let u = n as usize;
        if u >= self.num_nodes {
            return CsrDirectedNeighbors { inner: [].iter() };
        }
        match d {
            Direction::Outgoing => {
                let s = self.indptr[u] as usize;
                let e = self.indptr[u + 1] as usize;
                CsrDirectedNeighbors {
                    inner: self.indices[s..e].iter(),
                }
            }
            Direction::Incoming => {
                if !self.directed {
                    let s = self.indptr[u] as usize;
                    let e = self.indptr[u + 1] as usize;
                    CsrDirectedNeighbors {
                        inner: self.indices[s..e].iter(),
                    }
                } else {
                    let csc = self.incoming_csc();
                    let s = csc.indptr[u];
                    let e = csc.indptr[u + 1];
                    CsrDirectedNeighbors {
                        inner: csc.srcs[s..e].iter(),
                    }
                }
            }
        }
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
        srcs: &'a [u32],
        edge_ids: &'a [usize],
        weights: &'a [f32],
    },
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
            Self::Incoming {
                dst,
                pos,
                end,
                srcs,
                edge_ids,
                weights,
            } => {
                if *pos < *end {
                    let p = *pos;
                    *pos += 1;
                    let eid = edge_ids[p];
                    Some(CsrEdgeRef {
                        edge_idx: eid,
                        src: srcs[p],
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
                let csc = self.incoming_csc();
                let s = csc.indptr[u];
                let e = csc.indptr[u + 1];
                CsrVertexEdges::Incoming {
                    dst: a,
                    pos: s,
                    end: e,
                    srcs: &csc.srcs,
                    edge_ids: &csc.edge_ids,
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
