//! CPU BFS kernel registrations, shared frontier sizing, and submodule wiring.

mod direction;
mod ordered;
#[cfg(test)]
mod tests;

pub(super) use tg_backend::UNREACHABLE_HOP;
use tg_backend::{BfsEntry, BfsKernel, Implementation};

pub(super) const RESIDENT: Implementation = Implementation::Bfs(BfsKernel {
    name: "bfs_ordered_cpu",
    entry: BfsEntry::Csr {
        ordered: ordered::bfs_ordered_cpu,
        column: direction::bfs_queue_cpu_rayon,
    },
    workspace_bytes: ordered::workspace_bytes,
});

pub(super) const CHUNKS: Implementation = Implementation::Bfs(BfsKernel {
    name: "bfs_ordered_ooc_on_demand",
    entry: BfsEntry::Chunks {
        flat: ordered::bfs_flat_ooc_on_demand,
        paged: ordered::bfs_paged_ooc_on_demand,
    },
    workspace_bytes: ordered::workspace_bytes,
});
