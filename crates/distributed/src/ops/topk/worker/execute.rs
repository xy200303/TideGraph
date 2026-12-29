//! Bound worker kernels share one heap for all source tiles. Row results
//! are either encoded once for transport or written to the assigned range.
use super::{Completion, Data, Job, Method, Task, Tile, invalid, ipc, reserve};
use bytes::Bytes;
use std::path::Path;
use tg_backend::{KernelPlugin, VectorPrecision};
use tg_core::{CancellationToken, CsrGraph, Result, workspace::BlockStore};

/// Share the active tile across its whole sweep. Dropping each incoming pin
/// before acquiring the next one keeps the minimum window at two tiles.
fn scan(
    candidates: &mut BlockStore<Tile>,
    tiles: usize,
    index: usize,
    anchor: &Tile,
    cancel: &CancellationToken,
    mut compare: impl FnMut(&Tile) -> Result<()>,
) -> Result<()> {
    for other in 0..tiles {
        cancel.check()?;
        if other == index {
            compare(anchor)?;
        } else {
            let incoming = candidates.pin(other)?;
            compare(&incoming)?;
        }
    }
    Ok(())
}

impl Job {
    pub(super) fn seal(
        &mut self,
        task: &Task<'_>,
        root: &Path,
        cancel: &CancellationToken,
    ) -> Result<Completion> {
        let plan = self.plan;
        let output = self
            .output
            .clone()
            .ok_or_else(|| invalid("resident job cannot write files"))?;
        if task.snapshot != self.snapshot
            || task.index != self.rank
            || self.received != plan.dictionary() + plan.pages()
        {
            return Err(invalid("incomplete input or stale output task"));
        }
        let chunks = tg_backend::top_k_range(plan.tiles(), plan.workers, self.rank)?;
        let _quota = reserve(tg_backend::top_k_writer_bytes(plan.tile_nodes, plan.top_k)?)?;
        // Verify the current write lease even when every tile can be restored.
        output.verify(root, &plan.identity()?, plan.nodes, plan.tile_nodes)?;
        let checkpoints = self.checkpoints(root)?;
        let mut checkpoint_hits = 0;
        let partition = output.write(root, chunks, cancel, |index| {
            let Some(store) = &checkpoints else {
                return self.calculate(index, cancel);
            };
            if let Some(tile) = store.load(index)? {
                checkpoint_hits += 1;
                return Ok(tile);
            }
            let tile = self.calculate(index, cancel)?;
            cancel.check()?;
            #[cfg(test)]
            if index + 1 == plan.tiles() {
                crate::ops::topk::tests::restart::interrupt_last_commit(plan, root)?;
            }
            store.publish(index, &tile)?;
            Ok(tile)
        })?;
        Ok(Completion {
            checkpoint_hits,
            kernel: self.kernel.name().to_owned(),
            snapshot: self.snapshot.clone(),
            partition,
        })
    }

    pub(super) fn run(&mut self, task: Task<'_>, cancel: &CancellationToken) -> Result<Bytes> {
        let plan = self.plan;
        let index = task.index;
        plan.range(index)?;
        let sequence = index / plan.workers;
        if self.output.is_some()
            || task.snapshot != self.snapshot
            || self.received != plan.dictionary() + plan.pages()
            || index % plan.workers != self.rank
            || sequence > self.completed
            || sequence + 1 < self.completed
        {
            return Err(invalid("incomplete input or stale task"));
        }
        let result = Data::rows(self.calculate(index, cancel)?, self.snapshot.clone());
        let body = ipc::encode(plan.job, index, result)?;
        self.completed = sequence + 1;
        Ok(body.into_bytes())
    }

    fn calculate(&mut self, index: usize, cancel: &CancellationToken) -> Result<CsrGraph> {
        let plan = self.plan;
        let rows = plan.range(index)?;
        self.heap.reset(rows.start as u32, rows.len())?;
        let tau = plan.threshold_tau;
        let ws = &mut self.heap;
        let kernel = self.kernel.as_ref();
        let candidates = &mut self.candidates;
        let anchor = candidates.pin(index)?;
        match &*anchor {
            Tile::Exact(a) => {
                let _quota = reserve(tg_backend::jaccard_scratch_bytes(
                    kernel.name(),
                    plan.tile_nodes,
                    plan.width,
                    self.largest_block_bytes,
                )?)?;
                scan(candidates, plan.tiles(), index, &anchor, cancel, |tile| {
                    let Tile::Exact(b) = tile else {
                        return Err(invalid("wrong feature tile"));
                    };
                    kernel.jaccard_tile(a, b, &self.idf, tau, ws)
                })?;
            }
            Tile::Signatures(a) => {
                scan(candidates, plan.tiles(), index, &anchor, cancel, |tile| {
                    let Tile::Signatures(b) = tile else {
                        return Err(invalid("wrong signature tile"));
                    };
                    kernel.minhash_tile(a, b, tau, ws)
                })?
            }
            Tile::Dense(a) => {
                let compare = match plan.method {
                    Method::Cosine {
                        precision: VectorPrecision::F16,
                    } => KernelPlugin::cosine_knn_f16_tile,
                    _ => KernelPlugin::cosine_knn_tile,
                };
                scan(candidates, plan.tiles(), index, &anchor, cancel, |tile| {
                    let Tile::Dense(b) = tile else {
                        return Err(invalid("wrong vector tile"));
                    };
                    compare(kernel, a, b, tau, ws)
                })?;
            }
        }
        ws.finish_tile()
    }
}
