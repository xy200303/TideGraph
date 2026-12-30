//! Multi-source Voronoi + Kruskal metric-closure 2-approximation Steiner tree (`compute_steiner_tree_cpu`).

use crate::projection::SimpleUndirCsr;
use crate::traversal::yen::HeapEntry64;
use rayon::prelude::*;
use std::cmp::Ordering;
use tg_core::{CsrGraph, Error, Result};
use tg_core::{Workspace, WorkspaceBuffer};

// ============================================================================
// 9. PARALLEL TERMINAL-CLOSURE STEINER MINIMUM TREE (`steiner_tree`)
// ============================================================================

struct SimpleDsu {
    parent: WorkspaceBuffer<usize>,
    rank: WorkspaceBuffer<u8>,
}

impl SimpleDsu {
    fn new(n: usize, ws: &Workspace) -> Result<Self> {
        Ok(Self {
            parent: ws.collect(0..n)?,
            rank: ws.alloc_filled(n, 0)?,
        })
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            Ordering::Less => self.parent[ra] = rb,
            Ordering::Greater => self.parent[rb] = ra,
            Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] = self.rank[ra].saturating_add(1);
            }
        }
        true
    }
}

/// Parallel terminal-only Kou-Markowsky-Berman (KMB) 2-approximation Steiner Minimum Tree
/// running $|T|$ Dijkstras (rather than $N$ all-pairs Dijkstras) over non-negative undirected CSR.
pub fn compute_steiner_tree_cpu(
    graph: &CsrGraph,
    terminals: &[u32],
) -> Result<Vec<(u32, u32, f32)>> {
    let ws = graph.workspace();
    let n = graph.num_nodes;
    let mut terms = ws.with_capacity::<u32>(terminals.len())?;
    for &t in terminals {
        if (t as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "steiner_tree terminal {} >= num_nodes {}",
                t, n
            )));
        }
        terms.push(t)?;
    }
    for &w in &graph.weights {
        if !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidArgument(
                "steiner_tree requires finite non-negative edge weights".into(),
            ));
        }
    }

    terms.sort_unstable();
    terms.dedup();
    let t_len = terms.len();
    if t_len <= 1 {
        return Ok(Default::default());
    }

    let sym = SimpleUndirCsr::from_csr(graph, false)?;
    let mut is_terminal = ws.alloc_filled(n, false)?;
    for &t in &terms {
        is_terminal[t as usize] = true;
    }

    // 1. Run |T| parallel Dijkstras from each terminal `terms[ti]`:
    let mut dijkstra_trees = ws.with_capacity(t_len)?;
    for _ in 0..t_len {
        dijkstra_trees.push((
            ws.alloc_filled(n, f64::INFINITY)?,
            ws.alloc_filled(n, u32::MAX)?,
        ))?;
    }
    dijkstra_trees
        .par_iter_mut()
        .zip(terms.par_iter())
        .try_for_each(|((dist, parent), &src)| -> Result<()> {
            let mut closed = ws.alloc_filled(n, false)?;
            let mut heap = ws.priority_queue()?;
            dist[src as usize] = 0.0;
            heap.try_push(HeapEntry64 {
                cost: 0.0,
                node: src,
            })?;

            while let Some(HeapEntry64 { cost, node: u_u32 }) = heap.pop() {
                let u = u_u32 as usize;
                if closed[u] {
                    continue;
                }
                closed[u] = true;
                let (nbrs, wts) = sym.row(u);
                for (&v_u32, &w) in nbrs.iter().zip(wts.iter()) {
                    let v = v_u32 as usize;
                    let cand = cost + (w as f64);
                    let tol = 1e-12 * (1.0 + cand.abs());
                    let better = if (cand - dist[v]).abs() <= tol {
                        u_u32 < parent[v]
                    } else {
                        cand < dist[v]
                    };
                    if better {
                        dist[v] = cand;
                        parent[v] = u_u32;
                        heap.try_push(HeapEntry64 {
                            cost: cand,
                            node: v_u32,
                        })?;
                    }
                }
            }
            Ok(())
        })?;

    // 2. Build Kruskal MST over the |T| x |T| terminal metric closure:
    let mut closure_edges = ws.with_capacity::<(usize, usize, f64)>(t_len * (t_len - 1) / 2)?;
    for i in 0..t_len {
        let (ref dist_i, _) = dijkstra_trees[i];
        for (j, &tj) in terms.iter().enumerate().skip(i + 1) {
            let d = dist_i[tj as usize];
            if d.is_finite() {
                closure_edges.push((i, j, d))?;
            }
        }
    }
    closure_edges.sort_unstable_by(|a, b| {
        a.2.total_cmp(&b.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut term_dsu = SimpleDsu::new(t_len, &ws)?;
    let mut merged_terms = 0_usize;
    let mut in_steiner_sub = ws.alloc_filled(n, false)?;
    for &t in &terms {
        in_steiner_sub[t as usize] = true;
    }

    for (ti, tj, _) in closure_edges.iter().copied() {
        if term_dsu.union(ti, tj) {
            merged_terms += 1;
            let (_, ref parent_i) = dijkstra_trees[ti];
            let src = terms[ti];
            let mut cur = terms[tj];
            while cur != src && cur != u32::MAX {
                in_steiner_sub[cur as usize] = true;
                cur = parent_i[cur as usize];
            }
        }
    }
    if merged_terms + 1 < t_len {
        return Err(Error::InvalidArgument(
            "steiner_tree terminals belong to disconnected graph components".into(),
        ));
    }

    // 3. Extract induced subgraph over `in_steiner_sub` and compute its MST:
    let mut sub_edges = ws.buffer::<(u32, u32, f32)>()?;
    for u in 0..n {
        if !in_steiner_sub[u] {
            continue;
        }
        let u_u32 = u as u32;
        let (nbrs, wts) = sym.row(u);
        for (&v_u32, &w) in nbrs.iter().zip(wts.iter()) {
            if u_u32 < v_u32 && in_steiner_sub[v_u32 as usize] {
                sub_edges.push((u_u32, v_u32, w))?;
            }
        }
    }
    sub_edges.sort_unstable_by(|a, b| {
        a.2.total_cmp(&b.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut node_dsu = SimpleDsu::new(n, &ws)?;
    let mut mst_edges = ws.buffer::<(u32, u32, f32)>()?;
    let mut tree_deg = ws.alloc_filled(n, 0_u32)?;
    let mut adj_xor = ws.alloc_filled(n, 0_u32)?; // leaf neighbor tracker: XOR of incident alive neighbors!

    for &(u, v, w) in &sub_edges {
        if node_dsu.union(u as usize, v as usize) {
            mst_edges.push((u, v, w))?;
            tree_deg[u as usize] += 1;
            tree_deg[v as usize] += 1;
            adj_xor[u as usize] ^= v;
            adj_xor[v as usize] ^= u;
        }
    }

    // 4. Prune non-terminal leaves in O(|V_sub|) using XOR-linked leaf peeling:
    let mut leaf_q = ws.deque(n)?;
    let mut removed_node = ws.alloc_filled(n, false)?;
    for u in 0..n {
        if in_steiner_sub[u] && !is_terminal[u] && tree_deg[u] == 1 {
            leaf_q.push_back(u as u32)?;
        }
    }
    while let Some(u_u32) = leaf_q.pop_front() {
        let u = u_u32 as usize;
        if tree_deg[u] != 1 || is_terminal[u] {
            continue;
        }
        removed_node[u] = true;
        tree_deg[u] = 0;
        let parent_u32 = adj_xor[u];
        let p = parent_u32 as usize;
        adj_xor[p] ^= u_u32;
        tree_deg[p] = tree_deg[p].saturating_sub(1);
        if !is_terminal[p] && tree_deg[p] == 1 {
            leaf_q.push_back(parent_u32)?;
        }
    }

    mst_edges.retain(|&(u, v, _)| !removed_node[u as usize] && !removed_node[v as usize]);
    mst_edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok(mst_edges.into_column())
}
