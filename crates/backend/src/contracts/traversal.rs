//! Pre-bound traversal inputs and mutable state. The runtime supplies
//! capacity for all fixed columns, the heap owns its growth policy.
use crate::AnalyticsOp;
use std::cmp::Ordering;
use std::sync::atomic::AtomicU32;
use tg_core::{CsrGraph, Result, catalog::SelectedRows, workspace::PriorityQueue};

pub const CONTRACT_VERSION: u16 = 1;

#[derive(Clone, Copy)]
pub struct Distance {
    pub cost: f32,
    pub node: u32,
}

impl PartialEq for Distance {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for Distance {}
impl PartialOrd for Distance {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Distance {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Distance column starts at infinity except for the source. The initial
/// heap entry is (0, source). Empty graphs with no source are rejected.
pub struct Paths<'a> {
    pub dist: &'a mut [f32],
    pub queue: &'a mut PriorityQueue<Distance>,
}

/// Dense minima start at infinity, seen flags are clear. All ID lists
/// have room for min(nodes, edges + 1) entries.
pub struct Waves<'a> {
    pub best: &'a [AtomicU32],
    pub touched: &'a [AtomicU32],
    pub seen: &'a mut [bool],
    pub wave: &'a mut Vec<u32>,
    pub settled: &'a mut Vec<u32>,
}

/// Each frame stores the row and its next local edge index. Both fit u32.
pub struct Tarjan<'a> {
    pub discovery: &'a mut [u32],
    pub low: &'a mut [u32],
    pub stack: &'a mut Vec<u32>,
    pub frames: &'a mut Vec<(u32, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dijkstra,
    DeltaStepping,
    DiskDijkstra,
    Toposort,
    DiskToposort,
    Tarjan,
    UndirectedComponents,
}

impl Kind {
    pub fn operation(self) -> AnalyticsOp {
        match self {
            Self::Dijkstra | Self::DeltaStepping | Self::DiskDijkstra => AnalyticsOp::Sssp,
            Self::Toposort | Self::DiskToposort => AnalyticsOp::Toposort,
            Self::Tarjan | Self::UndirectedComponents => AnalyticsOp::Scc,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Entry {
    Dijkstra(fn(&CsrGraph, Paths<'_>) -> Result<()>),
    DeltaStepping(fn(&CsrGraph, Paths<'_>, f32, Waves<'_>) -> Result<()>),
    DiskDijkstra(fn(&mut SelectedRows<'_>, Paths<'_>) -> Result<()>),
    Toposort(fn(&CsrGraph, &mut [u32], &mut [u32]) -> Result<()>),
    DiskToposort(fn(&mut SelectedRows<'_>, &mut [u32], &mut [u32]) -> Result<()>),
    Tarjan(fn(&CsrGraph, &mut [u32], Tarjan<'_>) -> Result<()>),
    UndirectedComponents(fn(&CsrGraph, &mut [u32]) -> Result<()>),
}

#[derive(Clone, Copy)]
pub struct Kernel {
    pub name: &'static str,
    pub contract_version: u16,
    pub entry: Entry,
}

impl Kernel {
    pub fn kind(self) -> Kind {
        match self.entry {
            Entry::Dijkstra(_) => Kind::Dijkstra,
            Entry::DeltaStepping(_) => Kind::DeltaStepping,
            Entry::DiskDijkstra(_) => Kind::DiskDijkstra,
            Entry::Toposort(_) => Kind::Toposort,
            Entry::DiskToposort(_) => Kind::DiskToposort,
            Entry::Tarjan(_) => Kind::Tarjan,
            Entry::UndirectedComponents(_) => Kind::UndirectedComponents,
        }
    }
}
