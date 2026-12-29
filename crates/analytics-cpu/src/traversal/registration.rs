//! Typed `Implementation::Traversal` kernel descriptors for `BackendRegistry`.

use super::{components, disk, shortest};
use tg_backend::{
    Implementation,
    traversal::{CONTRACT_VERSION, Entry, Kernel},
};

const fn kernel(name: &'static str, entry: Entry) -> Implementation {
    Implementation::Traversal(Kernel {
        name,
        entry,
        contract_version: CONTRACT_VERSION,
    })
}

pub(crate) const DIJKSTRA: Implementation =
    kernel("dijkstra_cpu", Entry::Dijkstra(shortest::dijkstra_cpu));
pub(crate) const DELTA: Implementation = kernel(
    "delta_stepping_cpu_rayon",
    Entry::DeltaStepping(shortest::delta_stepping_cpu_rayon),
);
pub(crate) const DISK_DIJKSTRA: Implementation = kernel(
    "dijkstra_ooc_stream",
    Entry::DiskDijkstra(shortest::dijkstra_ooc_stream),
);
pub(crate) const TOPO: Implementation = kernel("toposort_cpu", Entry::Toposort(disk::toposort_cpu));
pub(crate) const DISK_TOPO: Implementation = kernel(
    "toposort_ooc_stream",
    Entry::DiskToposort(disk::toposort_ooc_stream),
);
pub(crate) const TARJAN: Implementation =
    kernel("scc_tarjan_cpu", Entry::Tarjan(components::scc_tarjan_cpu));
pub(crate) const UNDIRECTED: Implementation = kernel(
    "scc_undirected_cpu_rayon",
    Entry::UndirectedComponents(components::scc_undirected_cpu_rayon),
);
