//! Admission control for one process or worker. No per-edge locking.
//! A reservation covers both promised and already allocated bytes. Share
//! an `Arc<Reservation>` when several views borrow the same allocation.

mod output;
pub use output::ResultBuffer;
mod reclaim;
use crate::{catalog::ChunkCache, graph::csc::CscCache};
use reclaim::Directory;
pub(crate) use reclaim::Reclaimable;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex};

use crate::{Error, Result};

/// Share the same safety margin across graph arrays, decoding and compute.
pub const DEFAULT_MEMORY_WATERMARK_PCT: u8 = 80;

/// Device and scratch volume identifiers are local to a worker.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Resource {
    Host,
    Device(u32),
    Scratch(u32),
    /// Process-wide sublimit on worker exchange payloads. Each allocation
    /// also needs Host capacity, which applies the memory watermark once.
    Flight,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetUsage {
    /// None means there is no usable capacity estimate for this resource.
    pub limit_bytes: Option<usize>,
    /// Memory uses the worker policy. Scratch keeps its explicit disk limit.
    pub watermark_pct: u8,
    pub reserved_bytes: usize,
    pub peak_bytes: usize,
    /// Charged to the quota and already reflected in physical memory readings.
    pub resident_bytes: usize,
}

#[derive(Debug)]
pub struct ResourceBudget {
    worker: String,
    memory_watermark_pct: u8,
    state: Mutex<BTreeMap<Resource, BudgetUsage>>,
    incoming: Directory<CscCache>,
    chunks: Directory<ChunkCache>,
    spillable: Directory<dyn Reclaimable + Send + Sync>,
}

/// Only the host starts with an unrestricted administrative quota. This is
/// independent of available physical memory and the per-conversion ceiling.
/// Imports share one conservative scratch quota across all local volumes.
/// Each import also checks the actual destination volume before creating it.
pub fn process_budget() -> &'static Arc<ResourceBudget> {
    static LOCAL: LazyLock<Arc<ResourceBudget>> = LazyLock::new(|| {
        ResourceBudget::new(
            "local",
            [
                (Resource::Host, usize::MAX),
                (Resource::Scratch(0), usize::MAX),
                (Resource::Flight, 512 << 20),
            ],
        )
    });
    &LOCAL
}

impl BudgetUsage {
    /// Apply one floor to the raw capacity, including per-import ceilings.
    pub fn usable_bytes(self, raw_bytes: usize) -> usize {
        ((raw_bytes as u128 * u128::from(self.watermark_pct)) / 100) as usize
    }

    /// OS free memory already excludes resident allocations. Restore them
    /// before applying the watermark, then deduct all promises exactly once.
    /// Otherwise many small imports could progressively consume the margin.
    pub fn available_bytes(self, headroom_bytes: Option<usize>) -> Option<usize> {
        Some(
            self.effective_bytes(headroom_bytes)?
                .saturating_sub(self.reserved_bytes),
        )
    }

    fn effective_bytes(self, headroom_bytes: Option<usize>) -> Option<usize> {
        let pool = self
            .limit_bytes?
            .min(headroom_bytes?.saturating_add(self.resident_bytes));
        Some(self.usable_bytes(pool))
    }

    /// Fully subscribed is still healthy. When live capacity drops below
    /// existing promises the next request must cover that deficit as well.
    pub(crate) fn shortfall_bytes(
        self,
        headroom_bytes: Option<usize>,
        request_bytes: usize,
    ) -> usize {
        let effective = self.effective_bytes(headroom_bytes).unwrap_or(0);
        if self.reserved_bytes > effective {
            (self.reserved_bytes - effective).saturating_add(request_bytes)
        } else {
            request_bytes.saturating_sub(effective - self.reserved_bytes)
        }
    }
}

impl ResourceBudget {
    pub fn new(
        worker: impl Into<String>,
        limits: impl IntoIterator<Item = (Resource, usize)>,
    ) -> Arc<Self> {
        Self::create(worker, limits, DEFAULT_MEMORY_WATERMARK_PCT)
    }

    /// Set the memory policy once per worker. A live planner cannot relax
    /// the policy between preflight and admission.
    pub fn with_memory_watermark(
        worker: impl Into<String>,
        limits: impl IntoIterator<Item = (Resource, usize)>,
        memory_watermark_pct: u8,
    ) -> Result<Arc<Self>> {
        if !(1..=99).contains(&memory_watermark_pct) {
            return Err(Error::InvalidArgument(
                "memory watermark must be 1..=99 percent".into(),
            ));
        }
        Ok(Self::create(worker, limits, memory_watermark_pct))
    }

    fn empty_usage(resource: Resource, memory_watermark_pct: u8) -> BudgetUsage {
        BudgetUsage {
            watermark_pct: match resource {
                Resource::Host | Resource::Device(_) => memory_watermark_pct,
                Resource::Scratch(_) | Resource::Flight => 100,
            },
            ..Default::default()
        }
    }

    fn create(
        worker: impl Into<String>,
        limits: impl IntoIterator<Item = (Resource, usize)>,
        memory_watermark_pct: u8,
    ) -> Arc<Self> {
        let state = limits
            .into_iter()
            .map(|(resource, limit_bytes)| {
                (
                    resource,
                    BudgetUsage {
                        limit_bytes: Some(limit_bytes),
                        ..Self::empty_usage(resource, memory_watermark_pct)
                    },
                )
            })
            .collect();
        Arc::new(Self {
            worker: worker.into(),
            memory_watermark_pct,
            state: Mutex::new(state),
            incoming: Directory::new(),
            chunks: Directory::new(),
            spillable: Directory::new(),
        })
    }

    pub fn usage(&self, resource: Resource) -> Result<BudgetUsage> {
        let state = self
            .state
            .lock()
            .map_err(|_| Error::Internal("budget lock poisoned".into()))?;
        Ok(state
            .get(&resource)
            .copied()
            .unwrap_or_else(|| Self::empty_usage(resource, self.memory_watermark_pct)))
    }

    pub(crate) fn register_csc(&self, slot: &Arc<CscCache>) -> Result<()> {
        self.incoming.register(slot)
    }

    pub(crate) fn register_chunks(&self, slot: &Arc<ChunkCache>) -> Result<()> {
        self.chunks.register(slot)
    }

    pub(crate) fn register_spillable(
        &self,
        store: Arc<dyn Reclaimable + Send + Sync>,
    ) -> Result<()> {
        self.spillable.register(&store)
    }

    /// Planning cannot evict data. Execution rechecks access and fresh headroom.
    pub fn plannable_host_bytes(&self, free_bytes: Option<usize>) -> Result<Option<usize>> {
        let mut usage = self.usage(Resource::Host)?;
        usage.reserved_bytes = usage
            .reserved_bytes
            .saturating_sub(self.chunks.idle_bytes()?)
            .saturating_sub(self.incoming.idle_bytes()?)
            .saturating_sub(self.spillable.idle_bytes()?);
        Ok(usage.available_bytes(free_bytes))
    }

    pub fn release_idle_csc(&self, target_bytes: usize) -> Result<usize> {
        self.incoming.release(target_bytes)
    }

    /// Drop optional decoded blocks before a whole incoming index. The mandatory
    /// read window covers one borrowed block even after removal from the LRU.
    pub(crate) fn reclaim_clean_host(&self, target_bytes: usize) -> Result<usize> {
        let chunks = self.chunks.release(target_bytes)?;
        let indexes = self.incoming.release(target_bytes.saturating_sub(chunks))?;
        Ok(chunks.saturating_add(indexes))
    }

    pub(crate) fn reclaim_host(&self, target_bytes: usize) -> Result<usize> {
        let clean = self.reclaim_clean_host(target_bytes)?;
        let spilled = self.spillable.release(target_bytes.saturating_sub(clean))?;
        Ok(clean.saturating_add(spilled))
    }

    /// Install the local device policy at first use without racing an
    /// operator-supplied limit. Explicitly unknown capacity stays unknown.
    pub fn register_device_limit(&self, device: u32, limit_bytes: usize) -> Result<()> {
        let resource = Resource::Device(device);
        self.state
            .lock()
            .map_err(|_| Error::Internal("budget lock poisoned".into()))?
            .entry(resource)
            .or_insert_with(|| BudgetUsage {
                limit_bytes: Some(limit_bytes),
                ..Self::empty_usage(resource, self.memory_watermark_pct)
            });
        Ok(())
    }

    /// Never evict a live allocation when a quota is lowered.
    pub fn set_limit(&self, resource: Resource, limit_bytes: Option<usize>) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Internal("budget lock poisoned".into()))?;
        let usage = state
            .entry(resource)
            .or_insert_with(|| Self::empty_usage(resource, self.memory_watermark_pct));
        if usage.usable_bytes(limit_bytes.unwrap_or(0)) < usage.reserved_bytes {
            return Err(Error::InvalidArgument(
                "quota below active reservations".into(),
            ));
        }
        usage.limit_bytes = limit_bytes;
        Ok(())
    }

    /// Optional caches cannot displace another layout for speculative reuse.
    pub fn reserve_spare<const N: usize>(
        self: &Arc<Self>,
        requests: &[(Resource, usize)],
        measure: impl FnOnce() -> [(Resource, usize); N],
    ) -> Result<Reservation> {
        let mut token = Reservation {
            budget: Arc::clone(self),
            held: BTreeMap::new(),
        };
        token.grow_spare(requests, measure)?;
        Ok(token)
    }

    /// Validate every resource under one lock before changing even one counter.
    pub fn reserve(self: &Arc<Self>, requests: &[(Resource, usize)]) -> Result<Reservation> {
        self.reserve_measured(requests, || [])
    }

    /// Sample headroom under the quota lock so that a pending allocation cannot
    /// become resident between sampling and admission. The probe must not call
    /// this budget recursively or wait on the storage/compute workers.
    /// A host shortage may trigger one further sample after reclaiming idle caches.
    pub fn reserve_measured<const N: usize>(
        self: &Arc<Self>,
        requests: &[(Resource, usize)],
        measure: impl FnMut() -> [(Resource, usize); N],
    ) -> Result<Reservation> {
        let mut token = Reservation {
            budget: Arc::clone(self),
            held: BTreeMap::new(),
        };
        token.grow_measured(requests, measure)?;
        Ok(token)
    }
}

#[must_use = "dropping a reservation returns its quota"]
#[derive(Debug)]
pub struct Reservation {
    budget: Arc<ResourceBudget>,
    held: BTreeMap<Resource, usize>,
}

impl Reservation {
    pub(crate) fn budget(&self) -> &Arc<ResourceBudget> {
        &self.budget
    }

    /// Additional bytes must be admitted before resizing a buffer.
    pub fn grow(&mut self, requests: &[(Resource, usize)]) -> Result<()> {
        self.grow_measured(requests, || [])
    }

    /// Add a stage to an admitted operation, rechecking live capacity under
    /// the same lock as the initial reservation.
    pub fn grow_measured<const N: usize>(
        &mut self,
        requests: &[(Resource, usize)],
        mut measure: impl FnMut() -> [(Resource, usize); N],
    ) -> Result<()> {
        let mut free_bytes = usize::MAX;
        let attempt = self.grow_spare(requests, || {
            let sample = measure();
            for &(resource, bytes) in &sample {
                if resource == Resource::Host {
                    free_bytes = free_bytes.min(bytes);
                }
            }
            sample
        });
        if let Err(Error::BudgetExceeded {
            resource: Resource::Host,
            requested_bytes,
            available_bytes: Some(_),
            ..
        }) = &attempt
            // A job that cannot fit even after eviction must leave warm
            // indexes intact, e.g. a full queue probing before compact BFS.
            && self.budget.plannable_host_bytes(Some(free_bytes))?
                .is_some_and(|room| *requested_bytes <= room)
            && self
                .budget
                .reclaim_host(self.budget.usage(Resource::Host)?.shortfall_bytes(Some(free_bytes), *requested_bytes))?
                > 0
        {
            return self.grow_spare(requests, measure);
        }
        attempt
    }

    pub(crate) fn grow_spare<const N: usize>(
        &mut self,
        requests: &[(Resource, usize)],
        measure: impl FnOnce() -> [(Resource, usize); N],
    ) -> Result<()> {
        // Empty handles allocate no capacity. In particular, a new dynamic
        // buffer must not queue behind an unrelated worker's host probe.
        if requests.iter().all(|&(_, bytes)| bytes == 0) {
            return Ok(());
        }
        // Only joint requests need merging and reverse resource ordering.
        let mut changes = BTreeMap::new();
        for &(resource, bytes) in requests.iter().filter(|_| requests.len() > 1) {
            if bytes != 0 {
                let total = changes.entry(resource).or_insert(0usize);
                *total = total
                    .checked_add(bytes)
                    .ok_or_else(|| Error::InvalidArgument("reservation size overflow".into()))?;
            }
        }
        let mut state = self
            .budget
            .state
            .lock()
            .map_err(|_| Error::Internal("budget lock poisoned".into()))?;
        let headroom = measure();
        // A host shortfall can trigger eviction after releasing this lock.
        // Check the other requirements first: reclaiming host pages cannot
        // fix missing device memory, scratch space or a Flight sublimit.
        let entries = || {
            requests
                .iter()
                .take(usize::from(requests.len() == 1))
                .copied()
                .chain(changes.iter().rev().map(|(&r, &n)| (r, n)))
        };
        for (resource, requested_bytes) in entries() {
            let usage = state.get(&resource).copied().unwrap_or_default();
            let observed = headroom
                .iter()
                .filter(|(r, _)| *r == resource)
                .map(|(_, n)| *n)
                .min();
            let available_bytes = usage.available_bytes(Some(observed.unwrap_or(usize::MAX)));
            if available_bytes.is_none_or(|available| requested_bytes > available) {
                return Err(Error::BudgetExceeded {
                    worker: self.budget.worker.clone(),
                    resource,
                    requested_bytes,
                    available_bytes,
                });
            }
        }
        for (resource, bytes) in entries() {
            let usage = state.entry(resource).or_default();
            usage.reserved_bytes += bytes;
            usage.peak_bytes = usage.peak_bytes.max(usage.reserved_bytes);
            *self.held.entry(resource).or_default() += bytes;
        }
        Ok(())
    }

    /// Match a host allocation to its backing capacity without charging
    /// the live prefix twice. Exact ownership transfers still use split.
    pub(crate) fn resize_host_to(&mut self, bytes: usize) -> Result<()> {
        let held = self.held_bytes(Resource::Host);
        if bytes > held {
            self.grow_measured(
                &[(Resource::Host, bytes - held)],
                crate::Headroom::measure_host,
            )?;
        } else if bytes < held {
            self.shrink_host_to(bytes)?;
        }
        Ok(())
    }

    /// Transfer a decoded array after measuring its live, variable-sized fields.
    pub fn retain_decoded(mut self, bytes: usize) -> Result<Resident> {
        if bytes > self.held_bytes(Resource::Host) {
            self.resize_host_to(bytes)?;
        }
        self.into_resident(bytes)
    }

    /// Keep only live host arrays after intermediate workspaces are dropped.
    pub fn into_resident(mut self, bytes: usize) -> Result<Resident> {
        // Empty shards and empty mirror columns have no reservation entry.
        // Dropping self still releases any temporary workspace.
        if bytes == 0 {
            return Ok(Resident {
                budget: Arc::clone(&self.budget),
                bytes,
            });
        }
        let host = self
            .held
            .get_mut(&Resource::Host)
            .filter(|n| **n >= bytes)
            .ok_or_else(|| {
                Error::InvalidArgument("resident allocation exceeded reservation".into())
            })?;
        let mut state = self
            .budget
            .state
            .lock()
            .map_err(|_| Error::Internal("budget lock poisoned".into()))?;
        let usage = state
            .get_mut(&Resource::Host)
            .ok_or_else(|| Error::Internal("missing host quota".into()))?;
        usage.resident_bytes += bytes;
        *host -= bytes;
        drop(state);
        Ok(Resident {
            budget: Arc::clone(&self.budget),
            bytes,
        })
    }

    pub(crate) fn held_bytes(&self, resource: Resource) -> usize {
        self.held.get(&resource).copied().unwrap_or(0)
    }

    /// Return quota for discarded cache entries without allocating a
    /// second reservation while the worker is already short of memory.
    pub fn shrink_host_to(&mut self, retained: usize) -> Result<usize> {
        let held = self
            .held
            .get_mut(&Resource::Host)
            .filter(|h| **h >= retained)
            .ok_or_else(|| Error::Internal("cache exceeds host reservation".into()))?;
        let released = *held - retained;
        let mut state = self
            .budget
            .state
            .lock()
            .map_err(|_| Error::Internal("budget lock poisoned".into()))?;
        let usage = state
            .get_mut(&Resource::Host)
            .ok_or_else(|| Error::Internal("missing host quota".into()))?;
        usage.reserved_bytes -= released;
        *held = retained;
        Ok(released)
    }

    /// Transfer part of the workspace to a result without a temporary release.
    pub fn split(&mut self, resource: Resource, bytes: usize) -> Result<Self> {
        let held = self
            .held
            .get_mut(&resource)
            .filter(|held| **held >= bytes)
            .ok_or_else(|| Error::InvalidArgument("split exceeds reservation".into()))?;
        *held -= bytes;
        Ok(Self {
            budget: Arc::clone(&self.budget),
            held: BTreeMap::from([(resource, bytes)]),
        })
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.held.values().all(|&bytes| bytes == 0) {
            return;
        }
        let mut state = self.budget.state.lock().unwrap_or_else(|e| e.into_inner());
        for (resource, bytes) in &self.held {
            if let Some(usage) = state.get_mut(resource) {
                usage.reserved_bytes -= bytes;
            }
        }
    }
}

#[derive(Debug)]
pub struct Resident {
    budget: Arc<ResourceBudget>,
    bytes: usize,
}

impl Resident {
    pub fn budget(&self) -> &Arc<ResourceBudget> {
        &self.budget
    }
}

impl Drop for Resident {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(usage) = state.get_mut(&Resource::Host) {
            usage.resident_bytes -= self.bytes;
            usage.reserved_bytes -= self.bytes;
        }
    }
}

#[cfg(test)]
mod tests;
