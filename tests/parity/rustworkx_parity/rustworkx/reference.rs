//! `petgraph` reference graph builders and definition-exact combinatorial ground-truth solvers.
#![allow(unused_imports)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use petgraph::algo::{
    astar as pg_astar, bellman_ford as pg_bellman_ford, dijkstra as pg_dijkstra, ford_fulkerson,
    min_spanning_tree, tarjan_scc,
};
use petgraph::data::FromElements;
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use petgraph::visit::EdgeRef;
use tidegraph::{self as tg, CsrGraph, Graph, LinkPredictionMetric, UndirectedCsrView};

pub(super) fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn build_petgraph_di(n: usize, edges: &[(u32, u32, f32)]) -> DiGraph<(), f32> {
    let mut g = DiGraph::<(), f32>::with_capacity(n, edges.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(u, v, w) in edges {
        g.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
    }
    g
}

pub(super) fn build_petgraph_un_simple(
    n: usize,
    edges: &[(u32, u32, f32)],
    keep_max: bool,
) -> UnGraph<(), f32> {
    let mut map: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    for &(u, v, w) in edges {
        if u == v {
            continue;
        }
        let key = if u < v { (u, v) } else { (v, u) };
        map.entry(key)
            .and_modify(|cur| {
                if (keep_max && w > *cur) || (!keep_max && w < *cur) {
                    *cur = w;
                }
            })
            .or_insert(w);
    }
    let mut g = UnGraph::<(), f32>::with_capacity(n, map.len());
    for _ in 0..n {
        g.add_node(());
    }
    for ((u, v), w) in map {
        g.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
    }
    g
}

/// Definition-exact unweighted shortest-path distances and path counts `(dist, sigma)` from `src`.
fn bfs_dist_and_sigma(adj: &[Vec<usize>], src: usize) -> (Vec<usize>, Vec<f64>) {
    let n = adj.len();
    let mut dist = vec![usize::MAX; n];
    let mut sigma = vec![0.0_f64; n];
    let mut q = VecDeque::with_capacity(n);
    dist[src] = 0;
    sigma[src] = 1.0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let next_d = dist[u] + 1;
        let su = sigma[u];
        for &v in &adj[u] {
            if dist[v] == usize::MAX {
                dist[v] = next_d;
                sigma[v] = su;
                q.push_back(v);
            } else if dist[v] == next_d {
                sigma[v] += su;
            }
        }
    }
    (dist, sigma)
}

/// Textbook definition-exact betweenness centrality ($\sum_{s \neq v \neq t} \sigma_{sv}\sigma_{vt}/\sigma_{st}$)
/// without reusing Brandes's backward dependency recurrence.
pub(super) fn exact_reference_betweenness(
    n: usize,
    edges: &[(u32, u32, f32)],
    directed: bool,
    normalized: bool,
) -> Vec<f64> {
    let mut out_adj = vec![BTreeSet::new(); n];
    let mut in_adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        let (u, v) = (u as usize, v as usize);
        if u == v {
            continue;
        }
        out_adj[u].insert(v);
        in_adj[v].insert(u);
        if !directed {
            out_adj[v].insert(u);
            in_adj[u].insert(v);
        }
    }
    let fwd: Vec<Vec<usize>> = out_adj
        .into_iter()
        .map(|s| s.into_iter().collect())
        .collect();
    let rev: Vec<Vec<usize>> = in_adj
        .into_iter()
        .map(|s| s.into_iter().collect())
        .collect();

    let all_fwd: Vec<(Vec<usize>, Vec<f64>)> =
        (0..n).map(|s| bfs_dist_and_sigma(&fwd, s)).collect();
    let all_rev: Vec<(Vec<usize>, Vec<f64>)> =
        (0..n).map(|t| bfs_dist_and_sigma(&rev, t)).collect();

    let mut bc = vec![0.0_f64; n];
    for s in 0..n {
        let (ds, sig_s) = &all_fwd[s];
        for t in 0..n {
            if s == t || ds[t] == usize::MAX || sig_s[t] == 0.0 {
                continue;
            }
            let (dt, sig_t) = &all_rev[t];
            let dst = ds[t];
            let denom = sig_s[t];
            for v in 0..n {
                if v != s
                    && v != t
                    && ds[v] != usize::MAX
                    && dt[v] != usize::MAX
                    && ds[v] + dt[v] == dst
                {
                    bc[v] += (sig_s[v] * sig_t[v]) / denom;
                }
            }
        }
    }
    if !directed {
        for x in &mut bc {
            *x *= 0.5;
        }
    }
    if normalized && n > 2 {
        let scale = if directed {
            1.0 / (((n - 1) * (n - 2)) as f64)
        } else {
            2.0 / (((n - 1) * (n - 2)) as f64)
        };
        for x in &mut bc {
            *x *= scale;
        }
    }
    bc
}

/// Wasserman-Faust improved outgoing closeness centrality reference.
pub(super) fn exact_reference_closeness(
    n: usize,
    edges: &[(u32, u32, f32)],
    directed: bool,
) -> Vec<f64> {
    if n <= 1 {
        return vec![0.0; n];
    }
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        let (u, v) = (u as usize, v as usize);
        if u != v {
            adj[u].insert(v);
            if !directed {
                adj[v].insert(u);
            }
        }
    }
    let adj_vec: Vec<Vec<usize>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();
    (0..n)
        .map(|u| {
            let (dist, _) = bfs_dist_and_sigma(&adj_vec, u);
            let mut reachable = 0_usize;
            let mut total_dist = 0_usize;
            for (v, &d) in dist.iter().enumerate() {
                if v != u && d != usize::MAX {
                    reachable += 1;
                    total_dist += d;
                }
            }
            if reachable == 0 || total_dist == 0 {
                0.0
            } else {
                let r = reachable as f64;
                (r / (total_dist as f64)) * (r / ((n - 1) as f64))
            }
        })
        .collect()
}

/// Definition-exact articulation points via vertex deletion and neighbor-reachability BFS.
pub(super) fn exact_reference_articulation_points(n: usize, edges: &[(u32, u32, f32)]) -> Vec<u32> {
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        let (u, v) = (u as usize, v as usize);
        if u != v {
            adj[u].insert(v);
            adj[v].insert(u);
        }
    }
    let adj_vec: Vec<Vec<usize>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();
    let mut aps = Vec::new();
    let mut seen = vec![false; n];
    let mut q = VecDeque::new();
    for cut in 0..n {
        let nbrs = &adj_vec[cut];
        if nbrs.len() < 2 {
            continue;
        }
        seen.fill(false);
        seen[cut] = true;
        seen[nbrs[0]] = true;
        q.clear();
        q.push_back(nbrs[0]);
        while let Some(u) = q.pop_front() {
            for &w in &adj_vec[u] {
                if !seen[w] {
                    seen[w] = true;
                    q.push_back(w);
                }
            }
        }
        if nbrs[1..].iter().any(|&x| !seen[x]) {
            aps.push(cut as u32);
        }
    }
    aps
}

/// Definition-exact bridges via single-edge deletion reachability BFS.
pub(super) fn exact_reference_bridges(n: usize, edges: &[(u32, u32, f32)]) -> Vec<(u32, u32)> {
    let mut edge_mult: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        let (u, v) = (u as usize, v as usize);
        if u == v {
            continue;
        }
        let key = if u < v { (u, v) } else { (v, u) };
        *edge_mult.entry(key).or_insert(0) += 1;
        adj[u].insert(v);
        adj[v].insert(u);
    }
    let adj_vec: Vec<Vec<usize>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();
    let mut out = Vec::new();
    let mut seen = vec![false; n];
    let mut q = VecDeque::new();
    for ((a, b), mult) in edge_mult {
        if mult > 1 {
            continue;
        }
        seen.fill(false);
        seen[a] = true;
        q.clear();
        q.push_back(a);
        while let Some(u) = q.pop_front() {
            for &w in &adj_vec[u] {
                if (u == a && w == b) || (u == b && w == a) {
                    continue;
                }
                if !seen[w] {
                    seen[w] = true;
                    q.push_back(w);
                }
            }
        }
        if !seen[b] {
            out.push((a as u32, b as u32));
        }
    }
    out
}

/// Definition-exact iterative vertex peeling for simple undirected k-core numbers.
pub(super) fn exact_reference_core_numbers(n: usize, edges: &[(u32, u32, f32)]) -> Vec<u32> {
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        let (u, v) = (u as usize, v as usize);
        if u != v {
            adj[u].insert(v);
            adj[v].insert(u);
        }
    }
    let mut active = vec![true; n];
    let mut core = vec![0_u32; n];
    let mut remaining = n;
    let mut k = 0_usize;
    while remaining > 0 {
        loop {
            let mut peeled_any = false;
            for u in 0..n {
                if !active[u] {
                    continue;
                }
                let deg = adj[u].iter().filter(|&&w| active[w]).count();
                if deg <= k {
                    active[u] = false;
                    core[u] = k as u32;
                    remaining -= 1;
                    peeled_any = true;
                }
            }
            if !peeled_any {
                break;
            }
        }
        k += 1;
    }
    core
}

/// Independent largest-first degree-ordered greedy vertex coloring reference.
pub(super) fn reference_greedy_node_color(pg: &UnGraph<(), f32>) -> Vec<usize> {
    let n = pg.node_count();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        pg.neighbors(NodeIndex::new(b))
            .count()
            .cmp(&pg.neighbors(NodeIndex::new(a)).count())
            .then_with(|| a.cmp(&b))
    });
    let mut colors = vec![usize::MAX; n];
    let mut used = Vec::new();
    for u in order {
        used.clear();
        for w in pg.neighbors(NodeIndex::new(u)) {
            let c = colors[w.index()];
            if c != usize::MAX {
                used.push(c);
            }
        }
        used.sort_unstable();
        used.dedup();
        let mut c = 0_usize;
        for &taken in &used {
            if taken == c {
                c += 1;
            } else if taken > c {
                break;
            }
        }
        colors[u] = c;
    }
    colors
}

/// Exact general non-bipartite maximum-weight matching solver for `n <= 30` via
/// connected-component bitmask decomposition, memoization, and odd-set 2-matching branch-and-bound.
/// Returns `(matched_edge_count, exact_total_weight)`.
pub(super) fn exact_max_weight_matching(
    n: usize,
    simple_max: &HashMap<(u32, u32), f32>,
    max_cardinality: bool,
) -> (usize, i64) {
    assert!(n <= 30, "bitmask exact matching reference expects n <= 30");
    if n < 2 || simple_max.is_empty() {
        return (0, 0);
    }
    const CARD_SHIFT: i64 = 1_000_000;
    let mut adj_mask = vec![0_u32; n];
    let mut weights = vec![vec![0_i64; n]; n];
    let mut sorted_nbrs: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];

    for (&(u32_a, u32_b), &w_f32) in simple_max {
        let (a, b) = (u32_a as usize, u32_b as usize);
        let w_raw = w_f32.round() as i64;
        let shifted = if max_cardinality {
            CARD_SHIFT + w_raw
        } else {
            w_raw
        };
        if shifted <= 0 {
            continue;
        }
        adj_mask[a] |= 1_u32 << b;
        adj_mask[b] |= 1_u32 << a;
        weights[a][b] = shifted;
        weights[b][a] = shifted;
        sorted_nbrs[a].push((b, shifted));
        sorted_nbrs[b].push((a, shifted));
    }
    for nbrs in &mut sorted_nbrs {
        nbrs.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    }

    struct Solver<'a> {
        adj_mask: &'a [u32],
        weights: &'a [Vec<i64>],
        sorted_nbrs: &'a [Vec<(usize, i64)>],
        memo: HashMap<u32, i64>,
    }

    impl Solver<'_> {
        fn solve_mask(&mut self, mut mask: u32) -> i64 {
            // Strip degree-0 vertices in induced subgraph
            loop {
                let mut stripped = mask;
                let mut cur = mask;
                while cur != 0 {
                    let u = cur.trailing_zeros() as usize;
                    cur &= cur - 1;
                    if (self.adj_mask[u] & mask) == 0 {
                        stripped &= !(1_u32 << u);
                    }
                }
                if stripped == mask {
                    break;
                }
                mask = stripped;
            }
            if mask == 0 {
                return 0;
            }
            if let Some(&cached) = self.memo.get(&mask) {
                return cached;
            }

            // Connected-component decomposition
            let seed = mask.trailing_zeros() as usize;
            let mut comp = 1_u32 << seed;
            let mut frontier = comp;
            while frontier != 0 {
                let u = frontier.trailing_zeros() as usize;
                frontier &= frontier - 1;
                let newly = self.adj_mask[u] & mask & !comp;
                comp |= newly;
                frontier |= newly;
            }
            if comp != mask {
                let ans = self.solve_mask(comp) + self.solve_mask(mask & !comp);
                if mask.count_ones() <= 22 {
                    self.memo.insert(mask, ans);
                }
                return ans;
            }

            let ans = if comp.count_ones() <= 20 {
                self.solve_connected_dp(comp)
            } else {
                let mut best = 0_i64;
                self.bnb(comp, 0, &mut best);
                best
            };
            if comp.count_ones() <= 22 {
                self.memo.insert(comp, ans);
            }
            ans
        }

        fn solve_connected_dp(&mut self, mask: u32) -> i64 {
            if mask == 0 {
                return 0;
            }
            if let Some(&cached) = self.memo.get(&mask) {
                return cached;
            }
            // Check forced degree-1 leaf or pick min-degree vertex
            let mut pick_u = 0_usize;
            let mut min_deg = usize::MAX;
            let mut cur = mask;
            while cur != 0 {
                let u = cur.trailing_zeros() as usize;
                cur &= cur - 1;
                let deg = (self.adj_mask[u] & mask).count_ones() as usize;
                if deg == 0 {
                    let ans = self.solve_connected_dp(mask & !(1_u32 << u));
                    self.memo.insert(mask, ans);
                    return ans;
                }
                if deg < min_deg {
                    min_deg = deg;
                    pick_u = u;
                    if deg == 1 {
                        break;
                    }
                }
            }

            let without_u = mask & !(1_u32 << pick_u);
            let mut best = self.solve_mask(without_u);
            let mut nbr_bits = self.adj_mask[pick_u] & mask;
            while nbr_bits != 0 {
                let v = nbr_bits.trailing_zeros() as usize;
                nbr_bits &= nbr_bits - 1;
                let cand = self.weights[pick_u][v] + self.solve_mask(without_u & !(1_u32 << v));
                if cand > best {
                    best = cand;
                }
            }
            self.memo.insert(mask, best);
            best
        }

        fn upper_bound_and_pivot(&self, mask: u32) -> (i64, usize) {
            let mut sum_max = 0_i64;
            let mut min_max = i64::MAX;
            let mut pivot = 0_usize;
            let mut pivot_best = -1_i64;
            let mut active_cnt = 0_u32;
            let mut cur = mask;
            while cur != 0 {
                let u = cur.trailing_zeros() as usize;
                cur &= cur - 1;
                let mut best_w = 0_i64;
                for &(v, w) in &self.sorted_nbrs[u] {
                    if (mask & (1_u32 << v)) != 0 {
                        best_w = w;
                        break;
                    }
                }
                if best_w > 0 {
                    active_cnt += 1;
                    sum_max += best_w;
                    if best_w < min_max {
                        min_max = best_w;
                    }
                    if best_w > pivot_best {
                        pivot_best = best_w;
                        pivot = u;
                    }
                }
            }
            if active_cnt < 2 {
                return (0, pivot);
            }
            let ub = if active_cnt % 2 == 1 {
                (sum_max - min_max) / 2
            } else {
                sum_max / 2
            };
            (ub, pivot)
        }

        fn bnb(&mut self, mut mask: u32, acc: i64, best: &mut i64) {
            // Strip isolated vertices
            let mut cur = mask;
            while cur != 0 {
                let u = cur.trailing_zeros() as usize;
                cur &= cur - 1;
                if (self.adj_mask[u] & mask) == 0 {
                    mask &= !(1_u32 << u);
                }
            }
            if mask == 0 {
                if acc > *best {
                    *best = acc;
                }
                return;
            }
            if mask.count_ones() <= 20 {
                let cand = acc + self.solve_mask(mask);
                if cand > *best {
                    *best = cand;
                }
                return;
            }
            let (ub, pivot) = self.upper_bound_and_pivot(mask);
            if acc + ub <= *best {
                return;
            }
            let without_p = mask & !(1_u32 << pivot);
            for &(v, w) in &self.sorted_nbrs[pivot] {
                if (mask & (1_u32 << v)) != 0 {
                    self.bnb(without_p & !(1_u32 << v), acc + w, best);
                }
            }
            self.bnb(without_p, acc, best);
        }
    }

    let full_mask = if n == 32 { u32::MAX } else { (1_u32 << n) - 1 };
    let mut solver = Solver {
        adj_mask: &adj_mask,
        weights: &weights,
        sorted_nbrs: &sorted_nbrs,
        memo: HashMap::with_capacity(4096),
    };
    let best_shifted = solver.solve_mask(full_mask);
    if max_cardinality {
        // Rounding division by CARD_SHIFT recovers exact cardinality even with negative edge weights
        let count = ((best_shifted + CARD_SHIFT / 2) / CARD_SHIFT) as usize;
        let weight = best_shifted - (count as i64) * CARD_SHIFT;
        (count, weight)
    } else {
        (0, best_shifted)
    }
}

pub(super) fn enumerate_all_simple_paths_exact(
    n: usize,
    edges: &[(u32, u32, f32)],
    directed: bool,
    src: u32,
    dst: u32,
) -> Vec<(f32, Vec<u32>)> {
    let mut min_adj: Vec<BTreeMap<u32, f32>> = vec![BTreeMap::new(); n];
    for &(u, v, w) in edges {
        if u == v {
            continue;
        }
        min_adj[u as usize]
            .entry(v)
            .and_modify(|cur| {
                if w < *cur {
                    *cur = w;
                }
            })
            .or_insert(w);
        if !directed {
            min_adj[v as usize]
                .entry(u)
                .and_modify(|cur| {
                    if w < *cur {
                        *cur = w;
                    }
                })
                .or_insert(w);
        }
    }

    let mut out = Vec::new();
    let mut visited = vec![false; n];
    let mut cur_path = vec![src];
    visited[src as usize] = true;

    pub(super) fn dfs(
        u: u32,
        dst: u32,
        cost: f32,
        adj: &[BTreeMap<u32, f32>],
        visited: &mut [bool],
        cur_path: &mut Vec<u32>,
        out: &mut Vec<(f32, Vec<u32>)>,
    ) {
        if u == dst {
            out.push((cost, cur_path.clone()));
            return;
        }
        for (&v, &w) in &adj[u as usize] {
            if !visited[v as usize] {
                visited[v as usize] = true;
                cur_path.push(v);
                dfs(v, dst, cost + w, adj, visited, cur_path, out);
                cur_path.pop();
                visited[v as usize] = false;
            }
        }
    }

    dfs(
        src,
        dst,
        0.0,
        &min_adj,
        &mut visited,
        &mut cur_path,
        &mut out,
    );
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

/// Independent reference fixed-point K-Truss solver via iterative triangle recounting.
pub(super) fn naive_reference_k_truss(
    n: usize,
    edges: &[(u32, u32, f32)],
) -> BTreeMap<(u32, u32), u32> {
    let mut active: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(u, v, _) in edges {
        if u != v {
            let key = if u < v { (u, v) } else { (v, u) };
            active.insert(key);
        }
    }
    let mut trussness: BTreeMap<(u32, u32), u32> = active.iter().map(|&e| (e, 2)).collect();
    if active.is_empty() {
        return trussness;
    }

    let mut k = 3_u32;
    loop {
        // Iteratively remove any edge with < (k - 2) common neighbors in `active`
        loop {
            let mut adj: Vec<HashSet<u32>> = vec![HashSet::new(); n];
            for &(u, v) in &active {
                adj[u as usize].insert(v);
                adj[v as usize].insert(u);
            }
            let mut to_remove = Vec::new();
            for &(u, v) in &active {
                let (small, large) = if adj[u as usize].len() <= adj[v as usize].len() {
                    (&adj[u as usize], &adj[v as usize])
                } else {
                    (&adj[v as usize], &adj[u as usize])
                };
                let tri = small.iter().filter(|w| large.contains(w)).count() as u32;
                if tri + 2 < k {
                    to_remove.push((u, v));
                }
            }
            if to_remove.is_empty() {
                break;
            }
            for e in to_remove {
                active.remove(&e);
            }
        }
        if active.is_empty() {
            break;
        }
        for &e in &active {
            trussness.insert(e, k);
        }
        k += 1;
    }
    trussness
}
