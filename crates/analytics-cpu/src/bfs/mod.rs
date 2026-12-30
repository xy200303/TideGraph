//! CPU BFS kernel registrations, shared frontier sizing, and submodule wiring.

mod direction;
mod ordered;
#[cfg(test)]
mod tests;

pub(super) use tg_backend::UNREACHABLE_HOP;
use tg_backend::{BfsEntry, BfsKernel, Implementation, bfs::BFS_CONTRACT_VERSION};
use tg_core::{Result, workspace::PAGE_NODES};

pub(super) const RESIDENT: Implementation = Implementation::Bfs(BfsKernel {
    contract_version: BFS_CONTRACT_VERSION,
    name: "bfs_ordered_cpu",
    entry: BfsEntry::Csr {
        ordered: ordered::bfs_ordered_cpu,
        column: direction::bfs_queue_cpu_rayon,
    },
    workspace_bytes,
});

pub(super) const CHUNKS: Implementation = Implementation::Bfs(BfsKernel {
    contract_version: BFS_CONTRACT_VERSION,
    name: "bfs_ordered_ooc_on_demand",
    entry: BfsEntry::Chunks {
        flat: ordered::bfs_flat_ooc_on_demand,
        paged: ordered::bfs_paged_ooc_on_demand,
    },
    workspace_bytes,
});

fn workspace_bytes(nodes: usize) -> Result<usize> {
    let words = nodes.div_ceil(PAGE_NODES).div_ceil(64);
    Ok(
        2 * (size_of::<ordered::Frontier>() + words * size_of::<u64>())
            + size_of::<[u64; ordered::WORDS]>(),
    )
}
