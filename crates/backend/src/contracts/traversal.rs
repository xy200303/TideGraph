//! Traversal operators borrow an output slice and choose their own temporary state.
use crate::AnalyticsOp;
use std::cmp::Ordering;
use tg_core::{CsrGraph, Result, Workspace, catalog::SelectedRows};

pub const CONTRACT_VERSION: u16 = 2;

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
    Dijkstra(fn(&CsrGraph, u32, &mut [f32], &Workspace) -> Result<()>),
    DeltaStepping(fn(&CsrGraph, u32, &mut [f32], f32, &Workspace) -> Result<()>),
    DiskDijkstra(fn(&mut SelectedRows<'_>, u32, &mut [f32], &Workspace) -> Result<()>),
    Toposort(fn(&CsrGraph, &mut [u32], &mut [u32]) -> Result<()>),
    DiskToposort(fn(&mut SelectedRows<'_>, &mut [u32], &mut [u32]) -> Result<()>),
    Tarjan(fn(&CsrGraph, &mut [u32], &Workspace) -> Result<()>),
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
