//! Minimum spanning forest over the undirected projection of all stored entries.
use rayon::prelude::*;
use std::cmp::Ordering;
use tg_backend::{ForestEdge, Implementation, MstAlgorithm, MstEntry, MstKernel, MstRun};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result, Workspace, WorkspaceBuffer};

macro_rules! register {
    ($algorithm:ident, $view:ident, $entry:ident, $estimate:ident) => {
        Implementation::Mst(MstKernel {
            algorithm: MstAlgorithm::$algorithm,
            name: stringify!($entry),
            entry: MstEntry::$view($entry),
            workspace_bytes: $estimate,
        })
    };
}

pub(crate) const BORUVKA: Implementation =
    register!(Boruvka, Csr, mst_boruvka_cpu, boruvka_workspace_bytes);
pub(crate) const BORUVKA_CHUNKS: Implementation = register!(
    Boruvka,
    Chunks,
    mst_boruvka_ooc_stream,
    boruvka_workspace_bytes
);
pub(crate) const KRUSKAL: Implementation =
    register!(Kruskal, Csr, mst_kruskal_cpu_rayon, kruskal_workspace_bytes);

fn workspace_bytes(nodes: usize, entries: usize, candidates: usize, width: usize) -> Result<usize> {
    if nodes < 2 || entries == 0 {
        return Ok(0);
    }
    let dsu = (size_of::<u32>() + size_of::<u8>()) as u128 * nodes as u128;
    usize::try_from(dsu + candidates as u128 * width as u128)
        .map_err(|_| Error::InvalidArgument("MST workspace size overflow".into()))
}

pub fn kruskal_workspace_bytes(nodes: usize, entries: usize) -> Result<usize> {
    workspace_bytes(nodes, entries, entries, size_of::<ForestEdge>())
}

pub fn boruvka_workspace_bytes(nodes: usize, entries: usize) -> Result<usize> {
    workspace_bytes(nodes, entries, nodes, size_of::<Option<ForestEdge>>())
}

struct DisjointSet {
    parent: WorkspaceBuffer<u32>,
    rank: WorkspaceBuffer<u8>,
}

impl DisjointSet {
    fn new(n: usize, ws: &Workspace) -> Result<Self> {
        let mut parent = ws.with_capacity(n)?;
        for id in 0..n as u32 {
            parent.push(id)?;
        }
        Ok(Self {
            parent,
            rank: ws.alloc_filled(n, 0)?,
        })
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra as usize].cmp(&self.rank[rb as usize]) {
            Ordering::Less => self.parent[ra as usize] = rb,
            Ordering::Greater => self.parent[rb as usize] = ra,
            Ordering::Equal => {
                self.parent[rb as usize] = ra;
                self.rank[ra as usize] = self.rank[ra as usize].saturating_add(1);
            }
        }
        true
    }
}

fn compare_mst_edges(x: &ForestEdge, y: &ForestEdge) -> Ordering {
    x.2.total_cmp(&y.2)
        .then_with(|| x.0.cmp(&y.0))
        .then_with(|| x.1.cmp(&y.1))
}

/// Minimum Spanning Forest (`*_cpu_rayon`) treating edges as undirected `(min(u,v), max(u,v), weight)`.
pub fn mst_kruskal_cpu_rayon(graph: &CsrGraph, ws: &Workspace) -> Result<MstRun> {
    let mut run = MstRun::default();
    let n = graph.num_nodes;
    if n <= 1 || graph.num_edges() == 0 {
        return Ok(run);
    }

    let candidates = graph
        .num_edges()
        .saturating_sub(graph.edge_counts().self_loops);
    if candidates == 0 {
        return Ok(run);
    }
    let mut edges = ws.with_capacity(candidates)?;
    for u in 0..n {
        let s = graph.indptr[u] as usize;
        let e = graph.indptr[u + 1] as usize;
        let u_u32 = u as u32;
        for pos in s..e {
            let v = graph.indices[pos];
            if u_u32 == v {
                continue;
            }
            let (a, b) = if u_u32 < v { (u_u32, v) } else { (v, u_u32) };
            edges.push((a, b, graph.weights[pos]))?;
        }
    }

    edges.par_sort_unstable_by(compare_mst_edges);

    let mut dsu = DisjointSet::new(n, ws)?;
    // Compact the accepted prefix in place. Only copy when the returned
    // forest would otherwise retain the entire sorted candidate list.
    let mut accepted = 0;
    for i in 0..edges.len() {
        let (u, v, w) = edges[i];
        if dsu.union(u, v) {
            edges[accepted] = (u, v, w);
            accepted += 1;
            if accepted == n - 1 {
                break;
            }
        }
    }
    drop(dsu);
    edges.truncate(accepted);
    if accepted < edges.capacity() {
        edges.shrink_to_fit()?;
    }
    run.edges = edges.into_result()?;
    run.passes = 1;
    Ok(run)
}

/// The two input adapters borrow the same slices. Only the chunk adapter performs I/O.
pub fn mst_boruvka_cpu(graph: &CsrGraph, ws: &Workspace) -> Result<MstRun> {
    boruvka(graph.num_nodes, graph.num_edges(), ws, |round| {
        round.scan(0, &graph.indptr, &graph.indices, &graph.weights);
        Ok(())
    })
}

pub fn mst_boruvka_ooc_stream(catalog: &DiskGraphCatalog, ws: &Workspace) -> Result<MstRun> {
    let _window = if catalog.num_nodes >= 2 && catalog.num_edges != 0 {
        Some(ws.lease_bytes(catalog.chunk_window_bytes()?)?)
    } else {
        None
    };
    boruvka(catalog.num_nodes, catalog.num_edges, ws, |round| {
        catalog.stream_chunks_ping_pong(|chunk| {
            round.scan(
                chunk.start_node,
                &chunk.indptr,
                &chunk.indices,
                &chunk.weights,
            );
            round.chunks_read += 1;
            Ok(())
        })
    })
}

struct Round {
    dsu: DisjointSet,
    best: WorkspaceBuffer<Option<ForestEdge>>,
    chunks_read: usize,
}

impl Round {
    fn scan(&mut self, start_node: usize, indptr: &[i64], indices: &[u32], weights: &[f32]) {
        for (local, row) in indptr.windows(2).enumerate() {
            let u = (start_node + local) as u32;
            let a = self.dsu.find(u);
            let range = row[0] as usize..row[1] as usize;
            for (&v, &weight) in indices[range.clone()].iter().zip(&weights[range]) {
                let b = self.dsu.find(v);
                if a == b {
                    continue;
                }
                // Both components see a directed edge. No reverse CSR is required.
                let edge = (u.min(v), u.max(v), weight);
                for root in [a, b] {
                    let slot = &mut self.best[root as usize];
                    if slot
                        .as_ref()
                        .is_none_or(|old| compare_mst_edges(&edge, old).is_lt())
                    {
                        *slot = Some(edge);
                    }
                }
            }
        }
    }
}

fn boruvka(
    nodes: usize,
    entries: usize,
    ws: &Workspace,
    mut scan: impl FnMut(&mut Round) -> Result<()>,
) -> Result<MstRun> {
    let mut run = MstRun::default();
    if nodes < 2 || entries == 0 {
        return Ok(run);
    }
    let mut round = Round {
        dsu: DisjointSet::new(nodes, ws)?,
        best: ws.alloc_filled(nodes, None)?,
        chunks_read: 0,
    };
    let mut edges = ws.buffer()?;
    let mut passes = 0;
    loop {
        round.best.fill(None);
        scan(&mut round)?;
        passes += 1;
        let before = edges.len();
        let mut accepted = 0;
        for slot in &mut round.best {
            if let Some((u, v, _)) = *slot {
                if round.dsu.union(u, v) {
                    accepted += 1;
                } else {
                    *slot = None;
                }
            }
        }
        edges.try_reserve_exact(accepted)?;
        for &edge in round.best.iter().flatten() {
            edges.push(edge)?;
        }
        if edges.len() == before || edges.len() == nodes - 1 {
            break;
        }
    }
    edges.sort_unstable_by(compare_mst_edges);
    run.edges = edges.into_result()?;
    run.passes = passes;
    run.chunks_read = round.chunks_read;
    Ok(run)
}
