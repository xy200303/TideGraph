//! A worker only keeps weak references. Discard clean copies before spilling.
//! The quota lock is released before consulting the directory. Reclamation
//! skips busy caches so a window can grow without waiting on another reader.
use super::{Error, Result};
use std::sync::{Arc, Mutex, Weak};

pub(crate) trait Reclaimable {
    fn idle_bytes(&self) -> usize;
    /// Release at least the remaining shortage if possible. Rebuildable
    /// indexes are indivisible, decoded caches can shrink by whole blocks.
    fn release_idle(&self, target_bytes: usize) -> Result<usize>;
}

pub(super) struct Directory<T: ?Sized>(Mutex<Vec<Weak<T>>>);

impl<T: ?Sized> std::fmt::Debug for Directory<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Directory").finish_non_exhaustive()
    }
}

impl<T: Reclaimable + ?Sized> Directory<T> {
    pub(super) fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    fn entries(&self) -> Result<std::sync::MutexGuard<'_, Vec<Weak<T>>>> {
        self.0
            .lock()
            .map_err(|_| Error::Internal("cache directory lock poisoned".into()))
    }

    pub(super) fn register(&self, slot: &Arc<T>) -> Result<()> {
        let mut slots = self.entries()?;
        if slots.len() == slots.capacity() {
            slots.retain(|entry| entry.strong_count() != 0);
            slots
                .try_reserve(1)
                .map_err(|e| Error::Runtime(e.to_string()))?;
        }
        slots.push(Arc::downgrade(slot));
        Ok(())
    }

    pub(super) fn idle_bytes(&self) -> Result<usize> {
        Ok(self
            .entries()?
            .iter()
            .filter_map(Weak::upgrade)
            .map(|slot| slot.idle_bytes())
            .fold(0, usize::saturating_add))
    }

    pub(super) fn release(&self, target_bytes: usize) -> Result<usize> {
        if target_bytes == 0 {
            return Ok(0);
        }
        // A spill may wait for storage. Do not hold a registry lock across
        // that I/O or prevent the registration of other live jobs.
        let caches = {
            let mut entries = self.entries()?;
            let mut live = Vec::new();
            live.try_reserve(entries.len())
                .map_err(|e| Error::Runtime(e.to_string()))?;
            entries.retain(|weak| {
                if let Some(slot) = weak.upgrade() {
                    live.push(slot);
                    true
                } else {
                    false
                }
            });
            live
        };
        let mut released = 0usize;
        let mut failure = None;
        for slot in caches {
            if released >= target_bytes {
                break;
            }
            match slot.release_idle(target_bytes - released) {
                Ok(bytes) => released = released.saturating_add(bytes),
                Err(e) => failure = Some(e),
            }
        }
        if released < target_bytes
            && let Some(e) = failure
        {
            return Err(e);
        }
        Ok(released)
    }
}
