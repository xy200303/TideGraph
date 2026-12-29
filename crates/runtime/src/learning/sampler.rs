//! Two passes allow exact admission after time filtering. Even for a hub,
//! bounded fanouts require scratch proportional to the requested sample only.
use super::{NeighborSampler, SampleDirection, Workspace, access::Edge, memory::overflow};
use tg_core::{Error, Result, sampling::splitmix64};

#[derive(Default)]
struct Row {
    degree: usize,
    seen: usize,
    next: usize,
    end: usize,
    rng: u64,
}

impl Row {
    /// Rejection avoids modulo bias for non-power-of-two row lengths.
    fn draw(&mut self, count: usize) -> usize {
        let n = count as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let value = splitmix64(self.rng);
            self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            if value >= threshold {
                return (value % n) as usize;
            }
        }
    }
}

fn changed() -> Error {
    Error::InvalidArgument("eligible rows changed during sampling".into())
}

impl NeighborSampler {
    fn hop(&self, roots: &[u32], hop: usize, work: &mut Workspace) -> Result<Vec<Edge>> {
        let opts = &self.options;
        let fanout = opts.fanouts[hop];
        let mut rows = work.vector::<Row>(roots.len())?;
        rows.resize_with(roots.len(), Row::default);
        self.visit(roots, &mut work.chunk_reads, |i, edge| {
            if edge.dst as usize >= self.nodes {
                return Err(Error::InvalidArgument(
                    "sampled edge has a nonlocal endpoint".into(),
                ));
            }
            rows[i].degree += 1;
            Ok(())
        })?;
        let replace = opts.replacement && fanout.is_some();
        let mut total = 0usize;
        for (row, &node) in rows.iter_mut().zip(roots) {
            let count = match fanout {
                None => row.degree,
                Some(k) if replace && row.degree != 0 => k,
                Some(k) => k.min(row.degree),
            };
            row.next = total;
            total = total.checked_add(count).ok_or_else(overflow)?;
            row.end = total;
            row.rng = splitmix64(splitmix64(opts.random_seed ^ hop as u64) ^ u64::from(node));
        }
        let mut edges = work.vector::<Edge>(total)?;
        edges.resize(total, Edge::default());
        if total != 0 {
            let mut draws = work.vector::<usize>(if replace { total } else { 0 })?;
            if replace {
                for row in &mut rows {
                    for _ in row.next..row.end {
                        draws.push(row.draw(row.degree));
                    }
                    draws[row.next..row.end].sort_unstable();
                }
            }
            self.visit(roots, &mut work.chunk_reads, |i, edge| {
                let row = &mut rows[i];
                if row.seen >= row.degree {
                    return Err(changed());
                }
                if replace {
                    while row.next < row.end && draws[row.next] == row.seen {
                        edges[row.next] = edge;
                        row.next += 1;
                    }
                } else {
                    let need = row.end - row.next;
                    let remaining = row.degree - row.seen;
                    if need == remaining || (need > 0 && row.draw(remaining) < need) {
                        edges[row.next] = edge;
                        row.next += 1;
                    }
                }
                row.seen += 1;
                Ok(())
            })?;
            if rows.iter().any(|r| r.seen != r.degree || r.next != r.end) {
                return Err(changed());
            }
            work.release(draws)?;
        }
        work.release(rows)?;
        Ok(edges)
    }

    pub(super) fn neighbor(&self, edge: &Edge) -> u32 {
        match self.options.direction {
            SampleDirection::Incoming => edge.src,
            SampleDirection::Outgoing => edge.dst,
        }
    }

    pub(super) fn sample_layers(
        &self,
        seeds: &[u32],
        work: &mut Workspace,
    ) -> Result<Vec<Vec<Edge>>> {
        let hops = self.options.fanouts.len();
        let mut layers = work.vector(hops)?;
        let mut roots = work.vector(seeds.len())?;
        roots.extend_from_slice(seeds);
        for hop in 0..hops {
            self.options.cancellation.check()?;
            roots.sort_unstable();
            roots.dedup();
            let edges = self.hop(&roots, hop, work)?;
            work.release(roots)?;
            roots = if hop + 1 < hops {
                let mut next = work.vector(edges.len())?;
                next.extend(edges.iter().map(|e| self.neighbor(e)));
                next
            } else {
                Vec::new()
            };
            layers.push(edges);
        }
        Ok(layers)
    }
}
