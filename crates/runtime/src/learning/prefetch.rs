//! One producer, one ordered consumer. Credits cover both the active read
//! and queued batches. A credit returns only when a batch changes owners.
use super::{NeighborBatch, NeighborSampler, Workspace};
use std::{
    sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    thread::{Builder, JoinHandle},
    time::Duration,
};
use tg_core::{CancellationToken, Error, ExecutionWork, Resource, Result, ResultBuffer};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    pub produced_batches: usize,
    pub delivered_batches: usize,
    pub peak_pending_batches: usize,
    /// Owned seeds, unacknowledged columns and one active sampling workspace.
    /// Excludes thread/channel metadata and batches handed to the caller.
    pub peak_inflight_bytes: usize,
    pub chunk_reads: usize,
    pub work: ExecutionWork,
}

/// Dropping the iterator cancels and joins its reader. Call close explicitly
/// to inspect the worker's observations, including abandoned reads.
pub struct NeighborBatches {
    pending: Option<(Receiver<NeighborBatch>, Sender<usize>)>,
    worker: Option<JoinHandle<(PrefetchStats, Result<()>)>>,
    stop: CancellationToken,
    stats: PrefetchStats,
}

struct Producer {
    ready: Sender<NeighborBatch>,
    delivered: Receiver<usize>,
    pending: usize,
    live_bytes: usize,
    limit_bytes: usize,
    depth: usize,
}

impl NeighborSampler {
    /// Prefetch a finite window of global seed IDs. The byte ceiling includes
    /// the seed vector capacity. Per-batch and shared worker limits still apply.
    pub fn prefetch(
        &self,
        seeds: Vec<u32>,
        batch_size: usize,
        prefetch_batches: usize,
        max_inflight_bytes: usize,
    ) -> Result<NeighborBatches> {
        if batch_size == 0 || prefetch_batches == 0 {
            return Err(Error::InvalidArgument(
                "expected positive batch size and prefetch depth".into(),
            ));
        }
        self.validate_seeds(&seeds)?;
        let seed_bytes = seeds.capacity() * size_of::<u32>();
        if seed_bytes > max_inflight_bytes {
            return Err(Error::BudgetExceeded {
                worker: "neighbor prefetch seeds".into(),
                resource: Resource::Host,
                requested_bytes: seed_bytes,
                available_bytes: Some(max_inflight_bytes),
            });
        }
        let seeds = self
            .budget
            .reserve_output::<u32>(seeds.capacity())?
            .into_buffer(seeds)?;
        let mut sampler = self.clone();
        let stop = self.options.cancellation.child();
        sampler.options.cancellation = stop.clone();
        // Grow on demand even for a very large configured depth. Only the
        // producer issues credits, so neither channel can exceed depth.
        let (ready, pending) = channel();
        let (ack, delivered) = channel();
        let mut producer = Producer {
            ready,
            delivered,
            pending: 0,
            live_bytes: seed_bytes,
            limit_bytes: max_inflight_bytes,
            depth: prefetch_batches,
        };
        let worker = Builder::new().name("tg-neighbors".into()).spawn(move || {
            let before = ExecutionWork::current();
            let mut stats = PrefetchStats {
                peak_inflight_bytes: seed_bytes,
                ..Default::default()
            };
            let outcome = producer.run(&sampler, seeds, batch_size, &mut stats);
            stats.work = before.since();
            (stats, outcome)
        })?;
        Ok(NeighborBatches {
            pending: Some((pending, ack)),
            worker: Some(worker),
            stop,
            stats: PrefetchStats::default(),
        })
    }
}

impl Producer {
    fn wait_for_credit(&mut self, stop: &CancellationToken) -> Result<()> {
        loop {
            stop.check()?;
            match self.delivered.recv_timeout(Duration::from_millis(25)) {
                Ok(bytes) => {
                    self.live_bytes -= bytes;
                    self.pending -= 1;
                    return Ok(());
                }
                Err(RecvTimeoutError::Disconnected) => return Err(Error::Cancelled),
                Err(RecvTimeoutError::Timeout) => continue,
            }
        }
    }

    fn run(
        &mut self,
        sampler: &NeighborSampler,
        seeds: ResultBuffer<u32>,
        batch_size: usize,
        stats: &mut PrefetchStats,
    ) -> Result<()> {
        let stop = &sampler.options.cancellation;
        let mut remaining = &*seeds;
        let mut last_peak_bytes = 0;
        while !remaining.is_empty() {
            let mut count = remaining.len().min(batch_size);
            loop {
                stop.check()?;
                let room = self.limit_bytes - self.live_bytes;
                if self.pending == self.depth || (self.pending > 0 && room < last_peak_bytes) {
                    self.wait_for_credit(stop)?;
                    continue;
                }
                // A previous batch may still occupy the queue. Wait for its
                // handoff before splitting, so reader speed cannot shrink fanouts.
                let attempt = Workspace::new(
                    &sampler.budget,
                    room.min(sampler.options.max_bytes),
                    sampler.access.window_bytes(),
                )
                .and_then(|mut work| {
                    let result = sampler.read_into(&remaining[..count], None, &mut work);
                    stats.peak_inflight_bytes = stats
                        .peak_inflight_bytes
                        .max(self.live_bytes + work.peak_bytes);
                    stats.chunk_reads += work.chunk_reads;
                    result
                });
                match attempt {
                    Err(Error::BudgetExceeded { .. }) if self.pending > 0 => {
                        self.wait_for_credit(stop)?
                    }
                    Err(Error::BudgetExceeded { .. }) if count > 1 => count = count.div_ceil(2),
                    Err(err) => return Err(err),
                    Ok(batch) => {
                        stop.check()?;
                        last_peak_bytes = batch.peak_bytes;
                        self.live_bytes += batch.payload_bytes();
                        self.pending += 1;
                        self.ready.send(batch).map_err(|_| Error::Cancelled)?;
                        stats.produced_batches += 1;
                        stats.peak_pending_batches = stats.peak_pending_batches.max(self.pending);
                        remaining = &remaining[count..];
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

impl NeighborBatches {
    fn finish(&mut self) -> Result<()> {
        self.pending.take();
        if let Some(worker) = self.worker.take() {
            let (mut stats, result) = worker
                .join()
                .map_err(|_| Error::Runtime("neighbor reader panicked".into()))?;
            stats.delivered_batches = self.stats.delivered_batches;
            self.stats = stats;
            result?;
        }
        Ok(())
    }

    /// Release unconsumed buffers and join, even when the queue is full.
    pub fn close(&mut self) -> Result<PrefetchStats> {
        self.stop.cancel();
        match self.finish() {
            Ok(()) | Err(Error::Cancelled) => Ok(self.stats),
            Err(err) => Err(err),
        }
    }
}

impl Iterator for NeighborBatches {
    type Item = Result<NeighborBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let (pending, ack) = self.pending.as_ref()?;
        if self.stop.check().is_ok() {
            if let Ok(batch) = pending.recv() {
                if self.stop.check().is_ok() {
                    // A completed producer no longer needs credits.
                    let _ = ack.send(batch.payload_bytes());
                    self.stats.delivered_batches += 1;
                    return Some(Ok(batch));
                }
            } else {
                return self
                    .finish()
                    .and_then(|()| self.stop.check())
                    .err()
                    .map(Err);
            }
        }
        Some(Err(self.finish().err().unwrap_or(Error::Cancelled)))
    }
}

impl Drop for NeighborBatches {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
