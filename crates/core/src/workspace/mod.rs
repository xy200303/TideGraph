//! A job owns its mutable vertex values. Cold pages are written only on
//! eviction. Unseen pages have the initial value without a disk read.
use crate::{
    Error, Headroom, Reservation, Resident, Resource, ResourceBudget, Result, artifact::ScratchFile,
};
use serde::Serialize;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const PAGE_NODES: usize = 1024;

pub(crate) mod table;
pub use table::SearchMap;
mod cache;
pub use cache::PipelineCache;
mod blocks;
mod csr;
mod dynamic;
mod growth;
mod priority;
mod queue;
pub use queue::Queue;
mod pull;
pub use blocks::{BlockCounters, BlockIo, BlockStore, Pinned, SpillBlock};
pub use dynamic::{Workspace, WorkspaceBuffer, WorkspaceLease};
pub use priority::PriorityQueue;
pub use pull::PullWorkspace;
mod rows;
pub use rows::WorkspaceRows;
mod scalar;
pub mod staging;
pub use scalar::PageValue;
#[cfg(test)]
const PAGE_BYTES: usize = u32::PAGE_BYTES;
const NEW: u32 = u32::MAX;
const STORED: u32 = NEW - 1;

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct PageIo {
    pub reads: u64,
    pub writes: u64,
    pub read_bytes: u64,
    pub written_bytes: u64,
    pub evictions: u64,
    pub peak_frames: usize,
    pub pressure_releases: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct PageLayout<T = u32> {
    element: std::marker::PhantomData<T>,
    nodes: usize,
    frames: usize,
    minimum_bytes: usize,
    scratch_bytes: usize,
}
impl<T: PageValue> PageLayout<T> {
    /// Include the directory, a reusable I/O buffer and a single frame in the
    /// non-evictable minimum. Extra frames are admitted separately at runtime.
    pub fn fit(nodes: usize, available_bytes: usize) -> Result<Self> {
        if nodes == 0 || nodes > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "page layout requires 1..=u32::MAX nodes".into(),
            ));
        }
        Self::for_entries(nodes, available_bytes)
    }

    /// Edge projections may exceed the vertex ID space. Only the page
    /// number and frame ID use u32. Two directory codes are reserved.
    pub fn for_entries(nodes: usize, available_bytes: usize) -> Result<Self> {
        let pages = nodes.div_ceil(PAGE_NODES);
        if pages == 0 || pages > STORED as usize {
            return Err(Error::InvalidArgument("invalid entry page count".into()));
        }
        // One I/O buffer plus an output slice for untouched ranges.
        let fixed = pages * size_of::<u32>() + 2 * T::PAGE_BYTES;
        let frames = (available_bytes.saturating_sub(fixed)
            / (T::PAGE_BYTES + size_of::<Frame<T>>()))
        .clamp(1, pages);
        let scratch_bytes = pages
            .checked_mul(T::PAGE_BYTES)
            .ok_or_else(|| Error::InvalidArgument("vertex scratch size overflow".into()))?;
        Ok(Self {
            element: std::marker::PhantomData,
            nodes,
            frames,
            minimum_bytes: fixed + frames * size_of::<Frame<T>>() + T::PAGE_BYTES,
            scratch_bytes,
        })
    }
    pub fn minimum_bytes(self) -> usize {
        self.minimum_bytes
    }
    pub fn scratch_bytes(self) -> usize {
        self.scratch_bytes
    }
    pub fn max_frames(self) -> usize {
        self.frames
    }
    pub fn peak_bytes(self) -> usize {
        self.minimum_bytes + (self.frames - 1) * T::PAGE_BYTES
    }
}

struct Frame<T> {
    page: u32,
    values: Vec<T>,
    dirty: bool,
    backed: bool,
    recent: bool,
    _lease: Option<Resident>,
}

fn allocate<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|err| Error::Runtime(err.to_string()))?;
    Ok(v)
}

impl<T: PageValue> Frame<T> {
    fn empty(lease: Option<Resident>) -> Result<Self> {
        let mut values = allocate(PAGE_NODES)?;
        values.resize(PAGE_NODES, T::default());
        Ok(Self {
            page: NEW,
            values,
            dirty: false,
            backed: false,
            recent: false,
            _lease: lease,
        })
    }
}

/// The directory maps each page to NEW, STORED, or one live frame. A frame
/// cannot move or be evicted while a borrowed slice is held by an operator.
pub struct VertexPages<T = u32> {
    layout: PageLayout<T>,
    initial: T,
    directory: Vec<u32>,
    frames: Vec<Frame<T>>,
    hand: usize,
    buffer: Vec<u8>,
    untouched: Vec<T>,
    scratch: Option<ScratchFile>,
    root: PathBuf,
    budget: Arc<ResourceBudget>,
    _base: Resident,
    _scratch_reservation: Reservation,
    stats: PageIo,
    last_sample: Instant,
    previous_evictions: u64,
}

impl<T: PageValue> VertexPages<T> {
    pub fn new(
        layout: PageLayout<T>,
        initial: T,
        root: &Path,
        quota: &mut Reservation,
    ) -> Result<Self> {
        if quota.held_bytes(Resource::Scratch(0)) < layout.scratch_bytes {
            return Err(Error::InvalidArgument(
                "missing vertex scratch reservation".into(),
            ));
        }
        let budget = Arc::clone(quota.budget());
        let base = quota.split(Resource::Host, layout.minimum_bytes)?;
        let scratch = quota.split(Resource::Scratch(0), layout.scratch_bytes)?;
        let count = layout.nodes.div_ceil(PAGE_NODES);
        let mut directory = allocate(count)?;
        directory.resize(count, NEW);
        let mut buffer = allocate(T::PAGE_BYTES)?;
        buffer.resize(T::PAGE_BYTES, 0);
        let mut untouched = allocate(PAGE_NODES)?;
        untouched.resize(PAGE_NODES, initial);
        let mut frames = allocate(layout.frames)?;
        frames.push(Frame::empty(None)?);
        let mut pages = Self {
            layout,
            initial,
            directory,
            frames,
            hand: 0,
            buffer,
            untouched,
            scratch: None,
            root: root.to_owned(),
            budget,
            _base: base.into_resident(layout.minimum_bytes)?,
            _scratch_reservation: scratch,
            stats: PageIo {
                peak_frames: 1,
                ..Default::default()
            },
            last_sample: Instant::now(),
            previous_evictions: 0,
        };
        // Even a very large job starts with a bounded warm set.
        pages.grow(layout.frames.min(16))?;
        Ok(pages)
    }

    pub fn stats(&self) -> PageIo {
        self.stats
    }

    fn grow(&mut self, target: usize) -> Result<()> {
        let extra = target.saturating_sub(self.frames.len());
        if extra == 0 {
            return Ok(());
        }
        // Optional frames never displace another task. A partial warm set
        // can still prevent spills when the preferred growth would not fit.
        let request = |count| {
            self.budget.reserve_spare(
                &[(Resource::Host, count * T::PAGE_BYTES)],
                Headroom::measure_host,
            )
        };
        let mut grant = match request(extra) {
            Err(Error::BudgetExceeded {
                available_bytes: Some(bytes),
                ..
            }) if bytes >= T::PAGE_BYTES => match request((bytes / T::PAGE_BYTES).min(extra)) {
                Ok(grant) => grant,
                Err(Error::BudgetExceeded { .. }) => return Ok(()),
                Err(e) => return Err(e),
            },
            Ok(grant) => grant,
            Err(Error::BudgetExceeded { .. }) => return Ok(()),
            Err(e) => return Err(e),
        };
        let granted = grant.held_bytes(Resource::Host) / T::PAGE_BYTES;
        for _ in 0..granted {
            let lease = grant
                .split(Resource::Host, T::PAGE_BYTES)?
                .into_resident(T::PAGE_BYTES)?;
            self.frames.push(Frame::empty(Some(lease))?);
        }
        self.stats.peak_frames = self.stats.peak_frames.max(self.frames.len());
        Ok(())
    }

    /// Poll only at safe points, never per edge. Trigger a new growth attempt
    /// only after a miss evicted data and spare capacity has recovered.
    fn checkpoint(&mut self) -> Result<()> {
        if self.last_sample.elapsed() < Duration::from_millis(25) {
            return Ok(());
        }
        self.last_sample = Instant::now();
        let free = Headroom::local(None).default_host_bytes();
        self.adjust(free)
    }

    fn adjust(&mut self, free: Option<usize>) -> Result<()> {
        let usage = self.budget.usage(Resource::Host)?;
        let shortage = usage.shortfall_bytes(free, 0);
        let churn = self.stats.evictions > self.previous_evictions;
        if matches!(free, None | Some(0)) {
            // With no usable reading or no room, keep only the mandatory frame.
            self.release_frames(usize::MAX, |_| true)?;
        } else if shortage != 0 {
            // One pass per class at a safe point. Reclaim in page units and
            // account for whole caches released by the shared budget.
            let remaining = self.release_frames(shortage, |f| f.page == NEW)?;
            let remaining = self.release_frames(remaining, |f| !f.dirty)?;
            let clean = self.budget.reclaim_clean_host(remaining)?;
            let remaining = self.release_frames(remaining.saturating_sub(clean), |f| !f.recent)?;
            self.release_frames(remaining, |_| true)?;
        } else if churn && self.frames.len() < self.layout.frames {
            let extra = usage.available_bytes(free).unwrap_or(0) / (2 * T::PAGE_BYTES);
            let target = (self.frames.len() + extra.min(self.frames.len())).min(self.layout.frames);
            self.grow(target)?;
        }
        // A pressure release alone must not cause immediate readmission.
        self.previous_evictions = self.stats.evictions;
        Ok(())
    }

    /// Only entered with no outstanding page borrows. Keep slot zero covered
    /// by the base reservation, even when the victim is that slot.
    fn release_frames(
        &mut self,
        mut remaining_bytes: usize,
        eligible: impl Fn(&Frame<T>) -> bool,
    ) -> Result<usize> {
        for slot in (0..self.frames.len()).rev() {
            if remaining_bytes == 0 || self.frames.len() == 1 {
                break;
            }
            if !eligible(&self.frames[slot]) {
                continue;
            }
            // A failed write must leave the resident frame and mapping intact.
            self.evict(slot)?;
            let mut removed = self.frames.swap_remove(slot);
            if let Some(moved) = self.frames.get_mut(slot) {
                if slot == 0 {
                    removed._lease = moved._lease.take();
                }
                if moved.page != NEW {
                    self.directory[moved.page as usize] = slot as u32;
                }
            }
            self.hand %= self.frames.len();
            drop(removed);
            self.stats.pressure_releases += 1;
            remaining_bytes = remaining_bytes.saturating_sub(T::PAGE_BYTES);
        }
        Ok(remaining_bytes)
    }

    fn evict(&mut self, slot: usize) -> Result<()> {
        let frame = &mut self.frames[slot];
        if frame.page == NEW {
            return Ok(());
        }
        let page = frame.page as usize;
        if frame.dirty {
            if self.scratch.is_none() {
                self.scratch = Some(ScratchFile::create(&self.root)?);
            }
            let file = &mut self.scratch.as_mut().ok_or_else(missing)?.file;
            T::encode(&frame.values, &mut self.buffer);
            file.seek(SeekFrom::Start((page * T::PAGE_BYTES) as u64))?;
            file.write_all(&self.buffer)?;
            self.stats.writes += 1;
            self.stats.written_bytes += T::PAGE_BYTES as u64;
        }
        self.directory[page] = if frame.dirty || frame.backed {
            STORED
        } else {
            NEW
        };
        frame.page = NEW;
        frame.dirty = false;
        self.stats.evictions += 1;
        Ok(())
    }

    fn fault(&mut self, page: usize) -> Result<usize> {
        // No outstanding borrow here. Reclaim before choosing a victim, since
        // pressure can resize the frame table. Hits never touch the clock.
        self.checkpoint()?;
        let slot = loop {
            let slot = self.hand;
            self.hand = (self.hand + 1) % self.frames.len();
            let frame = &mut self.frames[slot];
            if !frame.recent || frame.page == NEW {
                break slot;
            }
            frame.recent = false;
        };
        self.evict(slot)?;
        let frame = &mut self.frames[slot];
        frame.backed = self.directory[page] == STORED;
        if frame.backed {
            let file = &mut self.scratch.as_mut().ok_or_else(missing)?.file;
            file.seek(SeekFrom::Start((page * T::PAGE_BYTES) as u64))?;
            file.read_exact(&mut self.buffer)?;
            T::decode(&self.buffer, &mut frame.values);
            self.stats.reads += 1;
            self.stats.read_bytes += T::PAGE_BYTES as u64;
        } else {
            frame.values.fill(self.initial);
            frame.dirty = false;
        }
        self.directory[page] = slot as u32;
        frame.page = page as u32;
        Ok(slot)
    }

    #[inline]
    fn frame(&mut self, page: usize) -> Result<&mut Frame<T>> {
        let index = *self
            .directory
            .get(page)
            .ok_or_else(|| Error::InvalidArgument("vertex page out of range".into()))?;
        let slot = if index >= STORED {
            self.fault(page)?
        } else {
            index as usize
        };
        let frame = &mut self.frames[slot];
        frame.recent = true;
        Ok(frame)
    }

    #[inline]
    pub fn set_if_initial(&mut self, id: u32, value: T) -> Result<bool> {
        let node = id as usize;
        if node >= self.layout.nodes || value == self.initial {
            return Err(Error::InvalidArgument(
                "invalid vertex or state value".into(),
            ));
        }
        let initial = self.initial;
        let frame = self.frame(node / PAGE_NODES)?;
        let elem = &mut frame.values[node % PAGE_NODES];
        if *elem != initial {
            return Ok(false);
        }
        *elem = value;
        frame.dirty = true;
        Ok(true)
    }

    /// Invalidate the previous round without reading or writing stale pages.
    /// Files remain private and reusable. A later fault must see initial values.
    pub fn reset(&mut self) {
        self.directory.fill(NEW);
        for frame in &mut self.frames {
            frame.page = NEW;
            frame.dirty = false;
            frame.recent = false;
        }
        self.hand = 0;
    }

    /// A mutable borrow pins this frame. Never expose padding on the final page.
    pub fn page_mut(&mut self, page: usize) -> Result<&mut [T]> {
        let len = self.page_len(page)?;
        let frame = self.frame(page)?;
        frame.dirty = true;
        Ok(&mut frame.values[..len])
    }

    fn page_len(&self, page: usize) -> Result<usize> {
        let len = self
            .layout
            .nodes
            .saturating_sub(page.saturating_mul(PAGE_NODES))
            .min(PAGE_NODES);
        if len == 0 {
            return Err(Error::InvalidArgument("vertex page out of range".into()));
        }
        Ok(len)
    }

    pub fn page(&mut self, page: usize) -> Result<&[T]> {
        let len = self.page_len(page)?;
        Ok(&self.frame(page)?.values[..len])
    }

    /// Borrow one ordered output page. Unseen ranges share a stable initial
    /// slice, so reading a hole cannot evict a live page or require a write.
    pub fn output_page(&mut self, page: usize) -> Result<&[T]> {
        self.checkpoint()?;
        if self.directory.get(page) == Some(&NEW) {
            let len = (self.layout.nodes - page * PAGE_NODES).min(PAGE_NODES);
            return Ok(&self.untouched[..len]);
        }
        self.page(page)
    }

    pub fn visit(&mut self, emit: &mut dyn FnMut(usize, &[T]) -> Result<()>) -> Result<()> {
        for page in 0..self.directory.len() {
            emit(page * PAGE_NODES, self.output_page(page)?)?;
        }
        Ok(())
    }
}

fn missing() -> Error {
    Error::Internal("missing scratch for stored vertex page".into())
}

#[cfg(test)]
mod tests;
