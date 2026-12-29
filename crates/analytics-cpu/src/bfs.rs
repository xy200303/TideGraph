//! Ordered push traversal for bounded output. Sparse layers store IDs;
//! wider layers mark pages and recover membership from the current depth.
//! A layer is always consumed in node order, so one graph chunk suffices.
mod direction;

use tg_backend::{
    BfsEntry, BfsKernel, BfsWork, Implementation, UNREACHABLE_HOP, bfs::BFS_CONTRACT_VERSION,
};
use tg_core::{
    CancellationToken, CsrGraph, Error, Result,
    catalog::{ChunkIo, RowSelection, SelectedRows},
    workspace::{PAGE_NODES, VertexPages},
};

pub(super) const RESIDENT: Implementation = Implementation::Bfs(BfsKernel {
    contract_version: BFS_CONTRACT_VERSION,
    name: "bfs_ordered_cpu",
    entry: BfsEntry::Csr {
        ordered: bfs_ordered_cpu,
        queue: direction::bfs_queue_cpu_rayon,
    },
    workspace_bytes,
});
pub(super) const CHUNKS: Implementation = Implementation::Bfs(BfsKernel {
    contract_version: BFS_CONTRACT_VERSION,
    name: "bfs_ordered_ooc_on_demand",
    entry: BfsEntry::Chunks {
        flat: bfs_flat_ooc_on_demand,
        paged: bfs_paged_ooc_on_demand,
    },
    workspace_bytes,
});

// Fixed stack space covers the sparse fast path even on a chain with a large ID span.
const SPARSE: usize = 128;
const WORDS: usize = PAGE_NODES.div_ceil(64);
struct Frontier {
    sparse: [u32; SPARSE],
    pages: Vec<u64>,
    count: usize,
}
fn workspace_bytes(nodes: usize) -> Result<usize> {
    let words = nodes.div_ceil(PAGE_NODES).div_ceil(64);
    Ok(2 * (size_of::<Frontier>() + words * size_of::<u64>()) + size_of::<[u64; WORDS]>())
}
impl Frontier {
    fn new(nodes: usize) -> Result<Self> {
        let words = nodes.div_ceil(PAGE_NODES).div_ceil(64);
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(words)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        pages.resize(words, 0);
        Ok(Self {
            sparse: [0; SPARSE],
            pages,
            count: 0,
        })
    }
    #[inline]
    fn mark(&mut self, node: u32) {
        let page = node as usize / PAGE_NODES;
        self.pages[page / 64] |= 1 << (page % 64);
    }
    #[inline]
    fn push(&mut self, node: u32) {
        if self.count < SPARSE {
            self.sparse[self.count] = node;
        } else {
            if self.count == SPARSE {
                for i in 0..SPARSE {
                    self.mark(self.sparse[i]);
                }
            }
            self.mark(node);
        }
        self.count += 1;
    }
}

trait State {
    fn discover(&mut self, node: u32, depth: u32) -> Result<bool>;
    fn values(&mut self, page: usize) -> Result<&[u32]>;
}
impl State for [u32] {
    #[inline]
    fn discover(&mut self, node: u32, depth: u32) -> Result<bool> {
        let d = &mut self[node as usize];
        if *d != UNREACHABLE_HOP {
            return Ok(false);
        }
        *d = depth;
        Ok(true)
    }
    fn values(&mut self, page: usize) -> Result<&[u32]> {
        let start = page * PAGE_NODES;
        Ok(&self[start..start.saturating_add(PAGE_NODES).min(self.len())])
    }
}
impl State for VertexPages {
    #[inline]
    fn discover(&mut self, node: u32, depth: u32) -> Result<bool> {
        self.set_if_initial(node, depth)
    }
    fn values(&mut self, page: usize) -> Result<&[u32]> {
        self.page(page)
    }
}

/// Traverse one immutable BFS layer in source order. Keep only a bit mask
/// of the current distance page. Discovering a neighbor may evict that page.
struct Layer<'a, S: ?Sized> {
    current: &'a mut Frontier,
    next: &'a mut Frontier,
    state: &'a mut S,
    depth: u32,
    cancel: &'a CancellationToken,
    position: usize,
    page: usize,
    word: usize,
    mask: [u64; WORDS],
    edges: u64,
}

impl<S: State + ?Sized> RowSelection for Layer<'_, S> {
    fn next_source(&mut self) -> Result<Option<usize>> {
        if self.current.count <= SPARSE {
            let id = self.current.sparse[..self.current.count].get(self.position);
            self.position += 1;
            return Ok(id.map(|&u| u as usize));
        }
        loop {
            while self.word < WORDS {
                let bits = &mut self.mask[self.word];
                if *bits != 0 {
                    let u =
                        self.page * PAGE_NODES + self.word * 64 + bits.trailing_zeros() as usize;
                    *bits &= *bits - 1;
                    return Ok(Some(u));
                }
                self.word += 1;
            }
            let Some(bits) = self.current.pages.get_mut(self.position) else {
                return Ok(None);
            };
            if *bits == 0 {
                self.position += 1;
                continue;
            }
            self.page = self.position * 64 + bits.trailing_zeros() as usize;
            *bits &= *bits - 1;
            self.cancel.check()?;
            // Every word has been drained before reusing this mask.
            self.word = 0;
            for (i, &value) in self.state.values(self.page)?.iter().enumerate() {
                if value == self.depth {
                    self.mask[i / 64] |= 1 << (i % 64);
                }
            }
        }
    }

    fn accept(&mut self, _: usize, ids: &[u32], _: &[f32]) -> Result<()> {
        self.edges += ids.len() as u64;
        for group in ids.chunks(PAGE_NODES) {
            self.cancel.check()?;
            for &v in group {
                if self.state.discover(v, self.depth + 1)? {
                    self.next.push(v);
                }
            }
        }
        Ok(())
    }
}

fn bfs_ordered<S: State + ?Sized>(
    nodes: usize,
    mut visit: impl FnMut(&mut Layer<'_, S>) -> Result<ChunkIo>,
    state: &mut S,
    source: u32,
    cancel: &CancellationToken,
) -> Result<BfsWork> {
    if source as usize >= nodes {
        return Err(Error::InvalidArgument("BFS source out of range".into()));
    }
    if !state.discover(source, 0)? {
        return Err(Error::Internal("BFS state was not cleared".into()));
    }
    let mut work = BfsWork::default();
    let mut current = Frontier::new(nodes)?;
    let mut next = Frontier::new(nodes)?;
    current.push(source);
    let mut depth = 0u32;
    while current.count != 0 {
        cancel.check()?;
        work.levels += 1;
        work.visited_nodes += current.count;
        if current.count <= SPARSE {
            work.sparse_levels += 1;
            current.sparse[..current.count].sort_unstable();
        } else {
            work.dense_levels += 1;
        }
        if work.visited_nodes == nodes {
            break;
        }
        let mut layer = Layer {
            current: &mut current,
            next: &mut next,
            state,
            depth,
            cancel,
            position: 0,
            page: 0,
            word: WORDS,
            mask: [0; WORDS],
            edges: 0,
        };
        let io = visit(&mut layer)?;
        work.edges_scanned += layer.edges;
        work.chunks_read = io.reads;
        work.pages_read = io.pages_read;
        work.chunk_cache_hits = io.cache_hits;
        work.chunk_cache_peak_bytes = io.cache_peak_bytes;
        work.chunk_cache_pressure_releases = io.pressure_releases;
        current.count = 0;
        std::mem::swap(&mut current, &mut next);
        depth += 1;
    }
    Ok(work)
}

fn bfs_ordered_cpu(
    graph: &CsrGraph,
    source: u32,
    dist: &mut [u32],
    cancel: &CancellationToken,
) -> Result<BfsWork> {
    bfs_ordered(
        graph.num_nodes,
        |layer| {
            while let Some(u) = layer.next_source()? {
                let (ids, weights) = graph.neighbors(u)?;
                layer.accept(u, ids, weights)?;
            }
            Ok(ChunkIo::default())
        },
        dist,
        source,
        cancel,
    )
}
fn bfs_flat_ooc_on_demand(
    mut disk: SelectedRows<'_>,
    source: u32,
    dist: &mut [u32],
    cancel: &CancellationToken,
) -> Result<BfsWork> {
    bfs_ordered(
        disk.num_nodes(),
        |layer| {
            disk.visit(layer, cancel)?;
            Ok(disk.stats())
        },
        dist,
        source,
        cancel,
    )
}
fn bfs_paged_ooc_on_demand(
    mut disk: SelectedRows<'_>,
    source: u32,
    dist: &mut VertexPages,
    cancel: &CancellationToken,
) -> Result<BfsWork> {
    bfs_ordered(
        disk.num_nodes(),
        |layer| {
            disk.visit(layer, cancel)?;
            Ok(disk.stats())
        },
        dist,
        source,
        cancel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_bounds_work_inside_a_hub() -> Result<()> {
        #[derive(Default)]
        struct Counter {
            cancel: CancellationToken,
            examined: usize,
        }
        impl State for Counter {
            fn discover(&mut self, _: u32, _: u32) -> Result<bool> {
                self.examined += 1;
                if self.examined == 2 {
                    self.cancel.cancel();
                }
                Ok(false)
            }
            fn values(&mut self, _: usize) -> Result<&[u32]> {
                unreachable!()
            }
        }
        let mut state = Counter::default();
        let cancel = state.cancel.clone();
        let mut frontier = Frontier::new(3 * PAGE_NODES)?;
        let mut active = Frontier::new(3 * PAGE_NODES)?;
        let mut layer = Layer {
            current: &mut active,
            next: &mut frontier,
            state: &mut state,
            depth: 0,
            cancel: &cancel,
            position: 0,
            page: 0,
            word: WORDS,
            mask: [0; WORDS],
            edges: 0,
        };
        let result = layer.accept(0, &[1; 3 * PAGE_NODES], &[]);
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(state.examined, PAGE_NODES);
        Ok(())
    }
}
