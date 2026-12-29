use super::{Dag, Output, Report, Traffic, Worker, invalid};
use crate::{memory::reserve, ops::rank::PAGE_ROWS};
use tg_backend::{symmetric::column, triangles::Intersection};
use tg_core::{Error, Result};

struct Join<'a> {
    worker: &'a Worker,
    dag: &'a Dag,
    kernel: Box<dyn Intersection>,
    counts: &'a mut [u64],
    // Reverse only those edges whose second endpoint needs a peer read.
    // Each remote row is fetched once for all of its owned predecessors.
    pending: Vec<(u32, u32)>,
}

impl Dag {
    // In u -> v -> w the terminal w must outrank v. The highest
    // neighbor of u can never be a right operand, even on degree ties.
    fn targets<'a>(&self, w: &Worker, row: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
        let last = row
            .iter()
            .copied()
            .max_by_key(|&v| (w.degree(v as usize, &self.remote_degrees), v));
        row.iter().copied().filter(move |&v| Some(v) != last)
    }
}

impl Worker {
    pub(crate) fn count(&self, local: Option<&[Self]>) -> Result<Report> {
        let dag = self
            .dag
            .get()
            .ok_or_else(|| invalid("count before orientation"))?;
        let _writer = self
            .projection
            .lock()
            .map_err(|_| invalid("phase lock poisoned"))?;
        if let Some(out) = self.output.get() {
            return Ok(out.report);
        }
        let m = self.degrees.len();
        let slots = m + self.mirrors.len();
        let grant = reserve(slots * 8 + self.mirrors.len() * 4)?;
        let mut counts = column(slots, 0u64)?;
        let mut report = Report::default();
        let mut largest = 0;
        let mut remote = 0;
        let mut candidates = 0;
        let mut max_right = 0;
        for u in 0..m {
            let row = dag.rows.row(u);
            if row.len() < 2 {
                continue;
            }
            largest = largest.max(row.len());
            candidates += row.len() - 1;
            for v in dag.targets(self, row) {
                if let Some(i) = self.remote_index(v as usize) {
                    remote += 1;
                    max_right = max_right.max((dag.remote_degrees[i] as usize).min(PAGE_ROWS));
                } else {
                    largest = largest.max(dag.rows.row(v as usize - self.cut).len());
                }
            }
        }
        if candidates > 0 {
            let _scratch =
                reserve(8 * remote + 4 * (max_right.min(slots) + 2 * remote.min(PAGE_ROWS)))?;
            let kernel: Box<dyn Intersection> = match &self.plugin {
                Some(plugin) => {
                    plugin.triangle_batches(slots, candidates, largest.max(max_right.min(slots)))?
                }
                None => tg_runtime::cpu_intersection(),
            };
            let mut pending = Vec::new();
            pending
                .try_reserve_exact(remote)
                .map_err(|e| Error::Runtime(e.to_string()))?;
            let mut join = Join {
                worker: self,
                dag,
                kernel,
                counts: &mut counts,
                pending,
            };
            join.owned()?;
            if remote != 0 {
                join.remote(local, max_right, &mut report)?;
            }
            join.kernel.finish(join.counts)?;
        }
        let sum = counts.iter().map(|&x| u128::from(x)).sum::<u128>();
        if !sum.is_multiple_of(3) {
            return Err(invalid("partial triangle count"));
        }
        report.total = u64::try_from(sum / 3).map_err(|_| invalid("triangle count overflow"))?;
        let mut increments = Vec::new();
        increments
            .try_reserve_exact(self.mirrors.len())
            .map_err(|e| Error::Runtime(e.to_string()))?;
        for i in 0..self.mirrors.len() {
            let slot = self.mirror_slot(i);
            if counts[slot] > 0 {
                increments.push(slot as u32);
            }
        }
        report.increments = increments.len();
        let quota = grant.into_resident(counts.capacity() * 8 + increments.capacity() * 4)?;
        self.output
            .set(Output {
                counts,
                increments,
                report,
                _quota: quota,
            })
            .map_err(|_| invalid("already counted"))?;
        Ok(report)
    }
}

// Both the subscription and pending edge groups are ordered by global ID.
// Merge them once. No per-mirror hash table or per-edge peer requests.
fn select(
    w: &Worker,
    dag: &Dag,
    slots: &[u32],
    next: &mut usize,
    mut pending: &[(u32, u32)],
    ordinals: &mut Vec<u32>,
) {
    let mut bound = 0;
    ordinals.clear();
    while *next < slots.len() {
        let i = slots[*next] as usize;
        let v = w.mirror_slot(i) as u32;
        if pending.first().is_some_and(|p| p.0 == v) {
            let d = dag.remote_degrees[i] as usize;
            if bound != 0 && d > PAGE_ROWS - bound {
                break;
            }
            ordinals.push(*next as u32);
            bound += d;
            pending = &pending[pending.partition_point(|p| p.0 == v)..];
        }
        *next += 1;
        if bound >= PAGE_ROWS {
            break;
        }
    }
}

#[derive(Default)]
struct Cursor {
    offset: usize,
    prior: Option<u32>,
    expected: Option<u32>,
}

impl Cursor {
    // Shared terminals are necessarily neighbors of the owned source.
    // Check order across continuations before dropping unrelated global IDs.
    fn remap(
        &mut self,
        w: &Worker,
        dag: &Dag,
        i: usize,
        len: u32,
        ids: &[u32],
        scratch: &mut Vec<u32>,
    ) -> Result<()> {
        let degree = dag.remote_degrees[i];
        if len > degree || self.expected.is_some_and(|n| n != len) {
            return Err(invalid("invalid forward length"));
        }
        let v = w.mirror_slot(i);
        scratch.clear();
        for &id in ids {
            if id as usize >= w.n || self.prior.is_some_and(|x| x >= id) {
                return Err(invalid("invalid forward IDs"));
            }
            self.prior = Some(id);
            if let Some(slot) = w.slot(id) {
                if (degree, v) >= (w.degree(slot as usize, &dag.remote_degrees), slot as usize) {
                    return Err(invalid("wrong forward orientation"));
                }
                scratch.push(slot);
            }
        }
        self.offset += ids.len();
        if self.offset < len as usize {
            self.expected = Some(len);
        } else {
            *self = Self::default();
        }
        Ok(())
    }
}

impl Join<'_> {
    fn owned(&mut self) -> Result<()> {
        let w = self.worker;
        for u in 0..w.degrees.len() {
            let a = self.dag.rows.row(u);
            if a.len() < 2 {
                continue;
            }
            let source = (w.cut + u) as u32;
            for v in self.dag.targets(w, a) {
                if w.remote_index(v as usize).is_some() {
                    self.pending.push((v, source));
                } else {
                    let b = self.dag.rows.row(v as usize - w.cut);
                    if !b.is_empty() {
                        self.kernel.push((source, v), a, b, self.counts)?
                    }
                }
            }
        }
        self.pending.sort_unstable();
        Ok(())
    }

    fn remote(
        &mut self,
        local: Option<&[Worker]>,
        max_right: usize,
        report: &mut Report,
    ) -> Result<()> {
        let w = self.worker;
        let mut pending = self.pending.as_slice();
        let mut ordinals = Vec::new();
        ordinals
            .try_reserve_exact(PAGE_ROWS.min(pending.len()))
            .map_err(|e| Error::Runtime(e.to_string()))?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(max_right.min(self.counts.len()))
            .map_err(|e| Error::Runtime(e.to_string()))?;
        let t = Traffic::default();
        let (mut batches, mut bytes) = (0, 0);
        // Owner ranges and the compact ID space have the same order.
        for (peer, route) in w.exchange.routes.incoming.iter().enumerate() {
            let mut next = 0;
            while next < route.slots.len() {
                select(w, self.dag, &route.slots, &mut next, pending, &mut ordinals);
                if ordinals.is_empty() {
                    continue;
                }
                let mut cursor = Cursor::default();
                loop {
                    let data = w.pull_rows(peer, &ordinals, cursor.offset, local, &t)?;
                    data.validate(ordinals.len(), cursor.offset)?;
                    batches += 1;
                    bytes += 4 * (ordinals.len() * 2 + data.indices.len()) as u64;
                    let mut pos = 0;
                    for (&ord, &len) in ordinals.iter().zip(data.lengths.values().iter()) {
                        let i = route.slots[ord as usize] as usize;
                        let v = w.mirror_slot(i) as u32;
                        let take = (len as usize - cursor.offset).min(PAGE_ROWS);
                        cursor.remap(
                            w,
                            self.dag,
                            i,
                            len,
                            &data.indices.values()[pos..pos + take],
                            &mut scratch,
                        )?;
                        pos += take;
                        let predecessors = pending.partition_point(|p| p.0 == v);
                        if predecessors == 0 {
                            return Err(invalid("wrong forward target"));
                        }
                        if !scratch.is_empty() {
                            for &(_, u) in &pending[..predecessors] {
                                self.kernel.push(
                                    (u, v),
                                    self.dag.rows.row(u as usize - w.cut),
                                    &scratch,
                                    self.counts,
                                )?;
                            }
                        }
                        if cursor.offset != 0 {
                            // A GPU dictionary entry for v names only this slice.
                            self.kernel.finish(self.counts)?;
                        } else {
                            pending = &pending[predecessors..];
                        }
                    }
                    if cursor.offset == 0 {
                        break;
                    }
                }
            }
        }
        if !pending.is_empty() {
            return Err(invalid("missing forward rows"));
        }
        report.stats = t.stats(batches, bytes);
        Ok(())
    }
}
