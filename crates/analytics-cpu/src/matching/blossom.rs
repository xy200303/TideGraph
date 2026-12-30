//! Edmonds general-graph blossom primal-dual state machine (`BlossomSolver`).

use tg_core::{Result, Workspace, WorkspaceBuffer, workspace::Queue};

// ============================================================================
// 8. EDMONDS BLOSSOM MAXIMUM-WEIGHT GENERAL-GRAPH MATCHING (`max_weight_matching`)
// ============================================================================

pub(super) const NONE: usize = usize::MAX;

pub(super) struct BlossomSolver {
    ws: Workspace,
    n: usize,
    m: usize,
    max_cardinality: bool,
    ew: WorkspaceBuffer<f64>,
    endp: WorkspaceBuffer<usize>,
    indptr: WorkspaceBuffer<usize>,
    neighbend: WorkspaceBuffer<usize>,
    mate: WorkspaceBuffer<usize>,
    label: WorkspaceBuffer<u8>,
    label_end: WorkspaceBuffer<usize>,
    in_blossom: WorkspaceBuffer<usize>,
    blossom_parent: WorkspaceBuffer<usize>,
    blossom_childs: WorkspaceBuffer<WorkspaceBuffer<usize>>,
    blossom_base: WorkspaceBuffer<usize>,
    blossom_endps: WorkspaceBuffer<WorkspaceBuffer<usize>>,
    best_edge: WorkspaceBuffer<usize>,
    blossom_best_edges: WorkspaceBuffer<WorkspaceBuffer<usize>>,
    unused_blossoms: WorkspaceBuffer<usize>,
    dual_var: WorkspaceBuffer<f64>,
    allow_edge: WorkspaceBuffer<bool>,
    queue: Queue<usize>,
    eps: f64,
}

impl BlossomSolver {
    pub(super) fn new(
        ws: &Workspace,
        n: usize,
        edges: &[(usize, usize, f64)],
        max_cardinality: bool,
    ) -> Result<Self> {
        let m = edges.len();
        let mut ew = ws.with_capacity(m)?;
        let mut endp = ws.with_capacity(2 * m)?;
        let mut indptr = ws.alloc_filled(n + 1, 0usize)?;
        for &(u, v, _) in edges {
            indptr[u + 1] += 1;
            indptr[v + 1] += 1;
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        let mut cursor = ws.copy(&indptr[..n])?;
        let mut neighbend = ws.alloc_filled(2 * m, 0usize)?;
        let mut max_weight = 0.0_f64;
        let mut max_abs = 1.0_f64;

        for (k, &(u, v, w)) in edges.iter().enumerate() {
            ew.push(w)?;
            endp.push(u)?;
            endp.push(v)?;
            neighbend[cursor[u]] = 2 * k + 1;
            cursor[u] += 1;
            neighbend[cursor[v]] = 2 * k;
            cursor[v] += 1;
            if w > max_weight {
                max_weight = w;
            }
            if w.abs() > max_abs {
                max_abs = w.abs();
            }
        }

        let mut blossom_base = ws.alloc_filled(2 * n, NONE)?;
        for (v, slot) in blossom_base.iter_mut().enumerate().take(n) {
            *slot = v;
        }
        let mut dual_var = ws.alloc_filled(2 * n, 0.0_f64)?;
        for slot in dual_var.iter_mut().take(n) {
            *slot = max_weight;
        }

        let empty_rows = || -> Result<_> {
            let mut rows = ws.with_capacity(2 * n)?;
            for _ in 0..2 * n {
                rows.push(ws.buffer::<usize>()?)?;
            }
            Ok(rows)
        };
        Ok(Self {
            ws: ws.clone(),
            indptr,
            n,
            m,
            max_cardinality,
            ew,
            endp,
            neighbend,
            mate: ws.alloc_filled(n, NONE)?,
            label: ws.alloc_filled(2 * n, 0)?,
            label_end: ws.alloc_filled(2 * n, NONE)?,
            in_blossom: ws.collect(0..n)?,
            blossom_parent: ws.alloc_filled(2 * n, NONE)?,
            blossom_childs: empty_rows()?,
            blossom_base,
            blossom_endps: empty_rows()?,
            best_edge: ws.alloc_filled(2 * n, NONE)?,
            blossom_best_edges: empty_rows()?,
            unused_blossoms: ws.collect(n..2 * n)?,
            dual_var,
            allow_edge: ws.alloc_filled(m, false)?,
            queue: ws.deque(n)?,
            eps: 1e-10 * max_abs,
        })
    }

    #[inline]
    fn slack(&self, k: usize) -> f64 {
        let v = self.endp[2 * k];
        let w = self.endp[2 * k + 1];
        self.dual_var[v] + self.dual_var[w] - 2.0 * self.ew[k]
    }

    fn blossom_leaves(&self, b: usize, out: &mut WorkspaceBuffer<usize>) -> Result<()> {
        if b < self.n {
            out.push(b)?;
            return Ok(());
        }
        let mut stack = self.ws.buffer()?;
        stack.push(b)?;
        while let Some(cur) = stack.pop() {
            if cur < self.n {
                out.push(cur)?;
            } else {
                for &ch in self.blossom_childs[cur].iter().rev() {
                    stack.push(ch)?;
                }
            }
        }
        Ok(())
    }

    fn assign_label(&mut self, w: usize, t: u8, p: usize) -> Result<()> {
        let b = self.in_blossom[w];
        self.label[w] = t;
        self.label[b] = t;
        self.label_end[w] = p;
        self.label_end[b] = p;
        self.best_edge[w] = NONE;
        self.best_edge[b] = NONE;
        if t == 1 {
            let mut leaves = self.ws.buffer()?;
            self.blossom_leaves(b, &mut leaves)?;
            for &v in &leaves {
                self.queue.push_back(v)?;
            }
        } else if t == 2 {
            let base = self.blossom_base[b];
            let mp = self.mate[base];
            let partner = self.endp[mp];
            self.assign_label(partner, 1, mp ^ 1)?;
        }
        Ok(())
    }

    fn scan_blossom(&mut self, mut v: usize, mut w: usize) -> Result<usize> {
        let mut path = self.ws.buffer()?;
        let mut base = NONE;
        while v != NONE || w != NONE {
            if v == NONE {
                std::mem::swap(&mut v, &mut w);
            }
            let b = self.in_blossom[v];
            if (self.label[b] & 4) != 0 {
                base = self.blossom_base[b];
                break;
            }
            path.push(b)?;
            self.label[b] = 5;
            if self.label_end[b] == NONE {
                v = NONE;
            } else {
                let t_vert = self.endp[self.label_end[b]];
                let tb = self.in_blossom[t_vert];
                v = self.endp[self.label_end[tb]];
            }
            if w != NONE {
                std::mem::swap(&mut v, &mut w);
            }
        }
        for &b in &path {
            self.label[b] = 1;
        }
        Ok(base)
    }

    fn add_blossom(&mut self, base: usize, k: usize) -> Result<()> {
        let mut v = self.endp[2 * k];
        let mut w = self.endp[2 * k + 1];
        let bb = self.in_blossom[base];
        let mut bv = self.in_blossom[v];
        let mut bw = self.in_blossom[w];

        let Some(b) = self.unused_blossoms.pop() else {
            return Ok(());
        };
        self.blossom_base[b] = base;
        self.blossom_parent[b] = NONE;
        self.blossom_parent[bb] = b;

        let mut path1 = self.ws.buffer()?;
        let mut endps1 = self.ws.buffer()?;
        while bv != bb {
            self.blossom_parent[bv] = b;
            path1.push(bv)?;
            let le = self.label_end[bv];
            endps1.push(le)?;
            v = self.endp[le];
            bv = self.in_blossom[v];
        }

        let mut path2 = self.ws.buffer()?;
        let mut endps2 = self.ws.buffer()?;
        while bw != bb {
            self.blossom_parent[bw] = b;
            path2.push(bw)?;
            let le = self.label_end[bw];
            endps2.push(le ^ 1)?;
            w = self.endp[le];
            bw = self.in_blossom[w];
        }

        let mut childs = self.ws.with_capacity(1 + path1.len() + path2.len())?;
        childs.push(bb)?;
        for &ch in path1.iter().rev() {
            childs.push(ch)?;
        }
        childs.extend_from_slice(&path2)?;

        let mut endps = self.ws.with_capacity(endps1.len() + 1 + endps2.len())?;
        for &ep in endps1.iter().rev() {
            endps.push(ep)?;
        }
        endps.push(2 * k)?;
        endps.extend_from_slice(&endps2)?;

        self.blossom_childs[b] = childs;
        self.blossom_endps[b] = endps;
        self.label[b] = 1;
        self.label_end[b] = self.label_end[bb];
        self.dual_var[b] = 0.0;

        let mut leaves = self.ws.buffer()?;
        self.blossom_leaves(b, &mut leaves)?;
        for &u in &leaves {
            if self.label[self.in_blossom[u]] == 2 {
                self.queue.push_back(u)?;
            }
            self.in_blossom[u] = b;
        }

        // Compute best external edge per neighbor blossom:
        let mut best_edge_to = self.ws.alloc_filled(2 * self.n, NONE)?;
        let mut touched_nb = self.ws.buffer()?;
        for i in 0..self.blossom_childs[b].len() {
            let bv_ch = self.blossom_childs[b][i];
            let candidates: WorkspaceBuffer<usize> = if self.blossom_best_edges[bv_ch].is_empty() {
                let mut ch_leaves = self.ws.buffer()?;
                self.blossom_leaves(bv_ch, &mut ch_leaves)?;
                let mut c = self.ws.buffer()?;
                for &u in &ch_leaves {
                    for &p in &self.neighbend[self.indptr[u]..self.indptr[u + 1]] {
                        c.push(p >> 1)?;
                    }
                }
                c
            } else {
                std::mem::replace(&mut self.blossom_best_edges[bv_ch], self.ws.buffer()?)
            };

            for &ke in &candidates {
                let i = self.endp[2 * ke];
                let j = self.endp[2 * ke + 1];
                let mut bj = self.in_blossom[j];
                if bj == b {
                    bj = self.in_blossom[i];
                }
                if bj != b && self.label[bj] == 1 {
                    let cur = best_edge_to[bj];
                    if cur == NONE || self.slack(ke) < self.slack(cur) {
                        if cur == NONE {
                            touched_nb.push(bj)?;
                        }
                        best_edge_to[bj] = ke;
                    }
                }
            }
            self.best_edge[bv_ch] = NONE;
        }

        let mut b_best_list = self.ws.with_capacity(touched_nb.len())?;
        let mut overall_best = NONE;
        for &bj in &touched_nb {
            let ke = best_edge_to[bj];
            if ke != NONE {
                b_best_list.push(ke)?;
                if overall_best == NONE || self.slack(ke) < self.slack(overall_best) {
                    overall_best = ke;
                }
            }
        }
        self.blossom_best_edges[b] = b_best_list;
        self.best_edge[b] = overall_best;
        Ok(())
    }

    fn expand_blossom(&mut self, b: usize, endstage: bool) -> Result<()> {
        let childs = std::mem::replace(&mut self.blossom_childs[b], self.ws.buffer()?);
        let endps = std::mem::replace(&mut self.blossom_endps[b], self.ws.buffer()?);
        let num_ch = childs.len();

        for &s in &childs {
            self.blossom_parent[s] = NONE;
            if s < self.n {
                self.in_blossom[s] = s;
            } else if endstage && self.dual_var[s] <= self.eps {
                self.expand_blossom(s, endstage)?;
            } else {
                let mut leaves = self.ws.buffer()?;
                self.blossom_leaves(s, &mut leaves)?;
                for &v in &leaves {
                    self.in_blossom[v] = s;
                }
            }
        }

        if !endstage && self.label[b] == 2 {
            let entry_child = self.in_blossom[self.endp[self.label_end[b] ^ 1]];
            let mut j = childs.iter().position(|&x| x == entry_child).unwrap_or(0);
            let (jstep, endptrick): (isize, usize) = if (j & 1) != 0 { (1, 0) } else { (-1, 1) };
            let mut p = self.label_end[b];
            while j != 0 {
                self.label[self.endp[p ^ 1]] = 0;
                let idx_ep = if jstep == 1 {
                    j.wrapping_sub(endptrick) % num_ch
                } else {
                    (j + num_ch - 1) % num_ch
                };
                self.label[self.endp[endps[idx_ep] ^ endptrick ^ 1]] = 0;
                self.assign_label(self.endp[p ^ 1], 2, p)?;
                let allow_ep = if jstep == 1 {
                    j
                } else {
                    (j + num_ch - 1) % num_ch
                };
                self.allow_edge[endps[allow_ep] >> 1] = true;
                j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;

                let next_ep = if jstep == 1 {
                    j
                } else {
                    (j + num_ch - 1) % num_ch
                };
                p = endps[next_ep] ^ endptrick;
                self.allow_edge[p >> 1] = true;
                j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            }

            let mut bv = childs[j];
            self.label[self.endp[p ^ 1]] = 2;
            self.label[bv] = 2;
            self.label_end[self.endp[p ^ 1]] = p;
            self.label_end[bv] = p;
            self.best_edge[bv] = NONE;

            j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            while childs[j] != entry_child {
                bv = childs[j];
                if self.label[bv] == 1 {
                    j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
                    continue;
                }
                let mut leaves = self.ws.buffer()?;
                self.blossom_leaves(bv, &mut leaves)?;
                let mut chosen_v = leaves.first().copied().unwrap_or(0);
                for &cand_v in &leaves {
                    if self.label[cand_v] != 0 {
                        chosen_v = cand_v;
                        break;
                    }
                }
                if self.label[chosen_v] != 0 {
                    self.label[chosen_v] = 0;
                    self.label[self.endp[self.mate[self.blossom_base[bv]]]] = 0;
                    let prev_le = self.label_end[chosen_v];
                    self.assign_label(chosen_v, 2, prev_le)?;
                }
                j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            }
        }

        self.label[b] = 0;
        self.label_end[b] = NONE;
        self.blossom_base[b] = NONE;
        self.blossom_best_edges[b].clear();
        self.best_edge[b] = NONE;
        self.unused_blossoms.push(b)?;
        Ok(())
    }

    fn augment_blossom(&mut self, b: usize, v: usize) {
        let mut t = v;
        while self.blossom_parent[t] != b {
            t = self.blossom_parent[t];
        }
        if t >= self.n {
            self.augment_blossom(t, v);
        }

        let num_ch = self.blossom_childs[b].len();
        let i = self.blossom_childs[b]
            .iter()
            .position(|&x| x == t)
            .unwrap_or(0);
        let mut j = i;
        let (jstep, endptrick): (isize, usize) = if (i & 1) != 0 { (1, 0) } else { (-1, 1) };

        while j != 0 {
            j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            let t1 = self.blossom_childs[b][j];
            let ep_idx = if jstep == 1 {
                j
            } else {
                (j + num_ch - 1) % num_ch
            };
            let p = self.blossom_endps[b][ep_idx] ^ endptrick;
            if t1 >= self.n {
                self.augment_blossom(t1, self.endp[p]);
            }
            j = ((j as isize + jstep).rem_euclid(num_ch as isize)) as usize;
            let t2 = self.blossom_childs[b][j];
            if t2 >= self.n {
                self.augment_blossom(t2, self.endp[p ^ 1]);
            }
            self.mate[self.endp[p]] = p ^ 1;
            self.mate[self.endp[p ^ 1]] = p;
        }

        self.blossom_childs[b].rotate_left(i);
        self.blossom_endps[b].rotate_left(i);
        self.blossom_base[b] = self.blossom_base[self.blossom_childs[b][0]];
    }

    fn augment_matching(&mut self, k: usize) {
        let v = self.endp[2 * k];
        let w = self.endp[2 * k + 1];
        for &(mut s, mut p) in &[(v, 2 * k + 1), (w, 2 * k)] {
            loop {
                let bs = self.in_blossom[s];
                if bs >= self.n {
                    self.augment_blossom(bs, s);
                }
                self.mate[s] = p;
                if self.label_end[bs] == NONE {
                    break;
                }
                let t = self.endp[self.label_end[bs]];
                let bt = self.in_blossom[t];
                s = self.endp[self.label_end[bt]];
                let j = self.endp[self.label_end[bt] ^ 1];
                if bt >= self.n {
                    self.augment_blossom(bt, j);
                }
                self.mate[j] = self.label_end[bt];
                p = self.label_end[bt] ^ 1;
            }
        }
    }

    pub(super) fn solve(mut self) -> Result<WorkspaceBuffer<usize>> {
        for _stage in 0..self.n {
            self.label.fill(0);
            self.best_edge.fill(NONE);
            for b in self.n..(2 * self.n) {
                self.blossom_best_edges[b].clear();
            }
            self.allow_edge.fill(false);
            self.queue.clear();

            for v in 0..self.n {
                if self.mate[v] == NONE && self.label[self.in_blossom[v]] == 0 {
                    self.assign_label(v, 1, NONE)?;
                }
            }

            let mut augmented = false;
            loop {
                while let Some(v) = self.queue.pop_front() {
                    if self.label[self.in_blossom[v]] != 1 {
                        continue;
                    }
                    for i in self.indptr[v]..self.indptr[v + 1] {
                        let p = self.neighbend[i];
                        let k = p >> 1;
                        let w = self.endp[p];
                        if self.in_blossom[v] == self.in_blossom[w] {
                            continue;
                        }
                        let mut kslack = 0.0;
                        if !self.allow_edge[k] {
                            kslack = self.slack(k);
                            if kslack <= self.eps {
                                self.allow_edge[k] = true;
                            }
                        }
                        if self.allow_edge[k] {
                            if self.label[self.in_blossom[w]] == 0 {
                                self.assign_label(w, 2, p ^ 1)?;
                            } else if self.label[self.in_blossom[w]] == 1 {
                                let base = self.scan_blossom(v, w)?;
                                if base != NONE {
                                    self.add_blossom(base, k)?;
                                } else {
                                    self.augment_matching(k);
                                    augmented = true;
                                    break;
                                }
                            } else if self.label[w] == 0 {
                                let bw = self.in_blossom[w];
                                self.label[w] = 2;
                                self.label_end[w] = p ^ 1;
                                let _ = bw;
                            }
                        } else if self.label[self.in_blossom[w]] == 1 {
                            let b = self.in_blossom[v];
                            if self.best_edge[b] == NONE || kslack < self.slack(self.best_edge[b]) {
                                self.best_edge[b] = k;
                            }
                        } else if self.label[w] == 0
                            && (self.best_edge[w] == NONE || kslack < self.slack(self.best_edge[w]))
                        {
                            self.best_edge[w] = k;
                        }
                    }
                    if augmented {
                        break;
                    }
                }

                if augmented {
                    break;
                }

                // Compute primal-dual step `(delta_type, delta, delta_edge, delta_blossom)`:
                let mut delta_type = 0_u8;
                let mut delta = f64::INFINITY;
                let mut delta_edge = NONE;
                let mut delta_blossom = NONE;

                if !self.max_cardinality {
                    delta_type = 1;
                    for v in 0..self.n {
                        if self.dual_var[v] < delta {
                            delta = self.dual_var[v];
                        }
                    }
                }

                for v in 0..self.n {
                    if self.label[self.in_blossom[v]] == 0 && self.best_edge[v] != NONE {
                        let d = self.slack(self.best_edge[v]);
                        if delta_type == 0 || d < delta {
                            delta = d;
                            delta_type = 2;
                            delta_edge = self.best_edge[v];
                        }
                    }
                }

                for b in 0..(2 * self.n) {
                    if self.blossom_parent[b] == NONE
                        && self.label[b] == 1
                        && self.best_edge[b] != NONE
                    {
                        let d = 0.5 * self.slack(self.best_edge[b]);
                        if delta_type == 0 || d < delta {
                            delta = d;
                            delta_type = 3;
                            delta_edge = self.best_edge[b];
                        }
                    }
                }

                for b in self.n..(2 * self.n) {
                    if self.blossom_base[b] != NONE
                        && self.blossom_parent[b] == NONE
                        && self.label[b] == 2
                        && (delta_type == 0 || self.dual_var[b] < delta)
                    {
                        delta = self.dual_var[b];
                        delta_type = 4;
                        delta_blossom = b;
                    }
                }

                if delta_type == 0 {
                    // Maximum cardinality reached, no further dual progress possible:
                    break;
                }

                for v in 0..self.n {
                    match self.label[self.in_blossom[v]] {
                        1 => self.dual_var[v] -= delta,
                        2 => self.dual_var[v] += delta,
                        _ => {}
                    }
                }
                for b in self.n..(2 * self.n) {
                    if self.blossom_base[b] != NONE && self.blossom_parent[b] == NONE {
                        match self.label[b] {
                            1 => self.dual_var[b] += delta,
                            2 => self.dual_var[b] -= delta,
                            _ => {}
                        }
                    }
                }

                if delta_type == 1 {
                    break;
                } else if delta_type == 2 {
                    self.allow_edge[delta_edge] = true;
                    let mut i = self.endp[2 * delta_edge];
                    let mut j = self.endp[2 * delta_edge + 1];
                    if self.label[self.in_blossom[i]] == 0 {
                        std::mem::swap(&mut i, &mut j);
                    }
                    self.queue.push_back(i)?;
                } else if delta_type == 3 {
                    self.allow_edge[delta_edge] = true;
                    let i = self.endp[2 * delta_edge];
                    self.queue.push_back(i)?;
                } else if delta_type == 4 {
                    self.expand_blossom(delta_blossom, false)?;
                }
            }

            if !augmented {
                break;
            }

            for b in self.n..(2 * self.n) {
                if self.blossom_parent[b] == NONE
                    && self.blossom_base[b] != NONE
                    && self.label[b] == 1
                    && self.dual_var[b] <= self.eps
                {
                    self.expand_blossom(b, true)?;
                }
            }
        }

        let _ = self.m;
        Ok(self.mate)
    }
}
