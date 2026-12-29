//! Immutable job-local blocks. A file is created only on pressure. A borrowed
//! block stays pinned, including while a different job reclaims memory.
//! No filename, native byte layout or file position crosses the worker boundary.
mod backing;
use super::allocate;
use crate::{
    Error, Headroom, Reservation, Resident, Resource, ResourceBudget, Result, budget::Reclaimable,
};
use backing::{Backing, Region};
use std::{
    collections::VecDeque,
    io::{Read, Write},
    ops::Deref,
    path::Path,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

/// The layout is small, trusted and kept in RAM. The codec must allocate
/// exclusively from that layout. Each array contributes exactly its byte size.
pub trait SpillBlock: Sized + Send + Sync + 'static {
    type Layout: Copy + Send + Sync;
    fn layout(&self) -> Self::Layout;
    fn bytes(&self) -> usize;
    fn write(&self, dst: &mut impl Write) -> Result<()>;
    fn read(layout: Self::Layout, src: &mut impl Read) -> Result<Self>;
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct BlockIo {
    pub writes: u64,
    pub reads: u64,
    pub written_bytes: u64,
    pub read_bytes: u64,
    pub evictions: u64,
    pub hits: u64,
}

#[derive(Debug, Default)]
pub struct BlockCounters {
    writes: AtomicU64,
    reads: AtomicU64,
    written_bytes: AtomicU64,
    read_bytes: AtomicU64,
    evictions: AtomicU64,
    hits: AtomicU64,
}

impl BlockCounters {
    pub fn stats(&self) -> BlockIo {
        BlockIo {
            writes: self.writes.load(Relaxed),
            reads: self.reads.load(Relaxed),
            written_bytes: self.written_bytes.load(Relaxed),
            read_bytes: self.read_bytes.load(Relaxed),
            evictions: self.evictions.load(Relaxed),
            hits: self.hits.load(Relaxed),
        }
    }
}

struct Held<T> {
    block: T,
    _quota: Resident,
}

pub struct Pinned<T>(Arc<Held<T>>);

impl<T> Deref for Pinned<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.0.block
    }
}

struct Slot<T: SpillBlock> {
    layout: T::Layout,
    bytes: usize,
    live: Option<Arc<Held<T>>>,
    saved: Option<Region>,
}

struct Directory<T: SpillBlock> {
    slots: Vec<Slot<T>>,
    // Sequential all-pairs sweeps need no LRU mutation on each hit.
    live: VecDeque<usize>,
    backing: Backing,
    _metadata: Reservation,
}

struct Pool<T: SpillBlock> {
    state: Mutex<Directory<T>>,
    io: Arc<BlockCounters>,
}

fn mismatch() -> Error {
    Error::Internal("invalid scratch block directory".into())
}

impl<T: SpillBlock> Reclaimable for Pool<T> {
    fn idle_bytes(&self) -> usize {
        let Ok(state) = self.state.try_lock() else {
            return 0;
        };
        state
            .live
            .iter()
            .filter_map(|&i| {
                let slot = &state.slots[i];
                (Arc::strong_count(slot.live.as_ref()?) == 1).then_some(slot.bytes)
            })
            .sum()
    }

    fn release_idle(&self, target_bytes: usize) -> Result<usize> {
        let Ok(mut state) = self.state.try_lock() else {
            return Ok(0);
        };
        let Directory {
            slots,
            live,
            backing,
            ..
        } = &mut *state;
        let mut freed = 0;
        for _ in 0..live.len() {
            if freed >= target_bytes {
                break;
            }
            let index = *live.front().ok_or_else(mismatch)?;
            let slot = &mut slots[index];
            let current = slot.live.as_ref().ok_or_else(mismatch)?;
            if Arc::strong_count(current) != 1 {
                live.rotate_left(1);
                continue;
            }
            if slot.saved.is_none() {
                // Do not change live, the sole copy or its quota until all
                // bytes have reached the private scratch file.
                slot.saved = Some(backing.save(&current.block)?);
                self.io.writes.fetch_add(1, Relaxed);
                self.io.written_bytes.fetch_add(slot.bytes as u64, Relaxed);
            }
            slot.live = None;
            live.pop_front();
            freed += slot.bytes;
            self.io.evictions.fetch_add(1, Relaxed);
        }
        Ok(freed)
    }
}

/// One producer and one sequential consumer per job. Only eviction is
/// concurrent. Directory capacity is charged even when all blocks are cold.
pub struct BlockStore<T: SpillBlock> {
    pool: Arc<Pool<T>>,
    budget: Arc<ResourceBudget>,
    limit: usize,
    largest_bytes: usize,
    last_sample: Instant,
}

impl<T: SpillBlock> BlockStore<T> {
    pub fn new(
        count: usize,
        root: &Path,
        budget: &Arc<ResourceBudget>,
        io: Arc<BlockCounters>,
    ) -> Result<Self> {
        let per_block = size_of::<Slot<T>>() + size_of::<Held<T>>() + 3 * size_of::<usize>();
        let bytes = count.checked_mul(per_block).ok_or_else(mismatch)?;
        let metadata =
            budget.reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)?;
        let mut live = VecDeque::new();
        live.try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        let pool = Arc::new(Pool {
            state: Mutex::new(Directory {
                slots: allocate(count)?,
                live,
                backing: Backing::new(root, budget)?,
                _metadata: metadata,
            }),
            io,
        });
        budget.register_spillable(pool.clone())?;
        Ok(Self {
            pool,
            budget: Arc::clone(budget),
            limit: count,
            largest_bytes: 0,
            last_sample: Instant::now(),
        })
    }

    fn state(&self) -> Result<MutexGuard<'_, Directory<T>>> {
        self.pool.state.lock().map_err(|_| mismatch())
    }

    /// Take the already admitted payload from the decode reservation. Reject
    /// a malformed or oversized batch before publishing any of its blocks.
    pub fn append(&mut self, blocks: Vec<T>, mut quota: Reservation) -> Result<()> {
        let total = blocks
            .iter()
            .try_fold(0usize, |n, b| n.checked_add(b.bytes()))
            .ok_or_else(mismatch)?;
        if !Arc::ptr_eq(quota.budget(), &self.budget)
            || quota.held_bytes(Resource::Host) < total
            || blocks.iter().any(|b| b.bytes() == 0)
            || blocks.len() > self.limit.saturating_sub(self.state()?.slots.len())
        {
            return Err(mismatch());
        }
        self.largest_bytes = self
            .largest_bytes
            .max(blocks.iter().map(T::bytes).max().unwrap_or(0));
        let mut state = self.state()?;
        for block in blocks {
            let bytes = block.bytes();
            let held = quota.split(Resource::Host, bytes)?.into_resident(bytes)?;
            let index = state.slots.len();
            state.slots.push(Slot {
                layout: block.layout(),
                bytes,
                live: Some(Arc::new(Held {
                    block,
                    _quota: held,
                })),
                saved: None,
            });
            state.live.push_back(index);
        }
        Ok(())
    }

    pub fn pin(&mut self, index: usize) -> Result<Pinned<T>> {
        if self.last_sample.elapsed() >= Duration::from_millis(25) {
            self.last_sample = Instant::now();
            let now = Headroom::local(None).default_host_bytes();
            let shortage = self.budget.usage(Resource::Host)?.shortfall_bytes(now, 0);
            if shortage > 0 {
                self.budget.reclaim_host(shortage)?;
            }
        }
        let (layout, region, bytes) = {
            let state = self.state()?;
            let slot = state.slots.get(index).ok_or_else(mismatch)?;
            if let Some(block) = &slot.live {
                self.pool.io.hits.fetch_add(1, Relaxed);
                return Ok(Pinned(Arc::clone(block)));
            }
            (slot.layout, slot.saved.ok_or_else(mismatch)?, slot.bytes)
        };
        // Never hold the block mutex during a host request. It may reclaim
        // this job's other blocks to make room for the current comparison.
        let quota = self
            .budget
            .reserve_measured(&[(Resource::Host, bytes)], Headroom::measure_host)?;
        let mut state = self.state()?;
        let block = state.backing.load::<T>(region, layout, bytes)?;
        let held = Arc::new(Held {
            block,
            _quota: quota.into_resident(bytes)?,
        });
        self.pool.io.reads.fetch_add(1, Relaxed);
        self.pool.io.read_bytes.fetch_add(bytes as u64, Relaxed);
        // Let a one-pass scan bypass a nearly full cache. Reuse the copy
        // if headroom has recovered enough for the next two live windows.
        let free = Headroom::local(None).default_host_bytes();
        if self
            .budget
            .usage(Resource::Host)?
            .available_bytes(free)
            .is_some_and(|n| n >= self.largest_bytes.saturating_mul(2))
        {
            state.slots[index].live = Some(Arc::clone(&held));
            state.live.push_back(index);
        }
        Ok(Pinned(held))
    }
}

#[cfg(test)]
mod tests;
