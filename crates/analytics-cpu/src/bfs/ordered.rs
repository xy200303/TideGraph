//! Ordered push BFS layer traversal kernels over resident CSR and on-demand disk rows.

use tg_backend::{BfsWork, UNREACHABLE_HOP};
use tg_core::{
    CancellationToken, CsrGraph, Error, Result, WorkspaceBuffer, WorkspaceLease,
    catalog::{ChunkIo, RowSelection, SelectedRows},
    workspace::{PAGE_NODES, VertexPages},
};

// Fixed stack space covers the sparse fast path even on a chain with a large ID span.
pub(super) const SPARSE: usize = 128;
pub(super) const WORDS: usize = PAGE_NODES.div_ceil(64);

pub(super) struct Frontier {
    sparse: [u32; SPARSE],
    pages: WorkspaceBuffer<u64>,
    count: usize,
}

// The planner and the two live frontiers must use the same page rounding.
fn page_words(nodes: usize) -> usize {
    nodes.div_ceil(PAGE_NODES).div_ceil(64)
}

pub(super) fn workspace_bytes(nodes: usize) -> Result<usize> {
    Ok(
        2 * (size_of::<Frontier>() + page_words(nodes) * size_of::<u64>())
            + size_of::<[u64; WORDS]>(),
    )
}

impl Frontier {
    pub(super) fn new(nodes: usize, scratch: &mut WorkspaceLease) -> Result<Self> {
        let pages = scratch.filled(page_words(nodes), 0)?;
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

pub(super) trait State {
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
pub(super) struct Layer<'a, S: ?Sized> {
    pub(super) current: &'a mut Frontier,
    pub(super) next: &'a mut Frontier,
    pub(super) state: &'a mut S,
    pub(super) depth: u32,
    pub(super) cancel: &'a CancellationToken,
    pub(super) position: usize,
    pub(super) page: usize,
    pub(super) word: usize,
    pub(super) mask: [u64; WORDS],
    pub(super) edges: u64,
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
    scratch: &mut WorkspaceLease,
) -> Result<BfsWork> {
    if source as usize >= nodes {
        return Err(Error::InvalidArgument("BFS source out of range".into()));
    }
    if !state.discover(source, 0)? {
        return Err(Error::Internal("BFS state was not cleared".into()));
    }
    let mut work = BfsWork::default();
    let mut current = Frontier::new(nodes, scratch)?;
    let mut next = Frontier::new(nodes, scratch)?;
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

pub(super) fn bfs_ordered_cpu(
    graph: &CsrGraph,
    source: u32,
    dist: &mut [u32],
    cancel: &CancellationToken,
    scratch: &mut WorkspaceLease,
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
        scratch,
    )
}

pub(super) fn bfs_flat_ooc_on_demand(
    mut disk: SelectedRows<'_>,
    source: u32,
    dist: &mut [u32],
    cancel: &CancellationToken,
    scratch: &mut WorkspaceLease,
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
        scratch,
    )
}

pub(super) fn bfs_paged_ooc_on_demand(
    mut disk: SelectedRows<'_>,
    source: u32,
    dist: &mut VertexPages,
    cancel: &CancellationToken,
    scratch: &mut WorkspaceLease,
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
        scratch,
    )
}
