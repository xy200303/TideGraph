//! One cache namespace per immutable graph snapshot. A clone shares it until
//! the first mutation. The map lock is never held across device allocation.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use tg_core::{Error, Result};

/// Projection policy identifies the loop, duplicate and weight reduction rules.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum CacheLayout {
    #[default]
    Native,
    Csr,
    Csc,
    Undirected {
        policy: &'static str,
    },
}

/// Identifies a derived representation inside a single snapshot.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CacheScope {
    /// Backend and device instance. None denotes a host/session object.
    pub device: Option<(&'static str, usize)>,
    pub layout: CacheLayout,
    pub precision_bits: u8,
    pub partition_version: u64,
    pub feature_version: Option<u64>,
}

type Value = Arc<dyn Any + Send + Sync>;
type Key = (TypeId, CacheScope);

#[derive(Default)]
struct Slot {
    building: Mutex<()>,
    ready: OnceLock<Value>,
}

#[derive(Clone, Default)]
pub struct BackendCache {
    slots: Arc<RwLock<HashMap<Key, Arc<Slot>>>>,
}

impl std::fmt::Debug for BackendCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackendCache")
            .field("cached_entries", &self.len())
            .finish()
    }
}

fn poisoned() -> Error {
    Error::Internal("poisoned backend cache map".into())
}

impl BackendCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.slots
            .read()
            .map(|m| m.values().filter(|s| s.ready.get().is_some()).count())
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn has_device_entries(&self) -> bool {
        self.slots.read().is_ok_and(|map| {
            map.iter()
                .any(|((_, scope), slot)| scope.device.is_some() && slot.ready.get().is_some())
        })
    }

    pub fn contains<T: Send + Sync + 'static>(&self) -> bool {
        self.get::<T>().is_some()
    }

    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.get_scoped(CacheScope::default())
    }

    pub fn get_scoped<T: Send + Sync + 'static>(&self, scope: CacheScope) -> Option<Arc<T>> {
        let guard = self.slots.read().ok()?;
        guard
            .get(&(TypeId::of::<T>(), scope))?
            .ready
            .get()?
            .clone()
            .downcast()
            .ok()
    }

    pub fn insert<T: Send + Sync + 'static>(&self, value: Arc<T>) -> Result<()> {
        let key = (TypeId::of::<T>(), CacheScope::default());
        let slot = Arc::new(Slot {
            building: Mutex::new(()),
            ready: OnceLock::from(value as Value),
        });
        let old = self
            .slots
            .write()
            .map_err(|_| poisoned())?
            .insert(key, slot);
        tg_core::ExecutionWork::cache_published();
        drop(old);
        Ok(())
    }

    pub fn get_or_try_init<T: Send + Sync + 'static, F: FnOnce() -> Result<Arc<T>>>(
        &self,
        init: F,
    ) -> Result<Arc<T>> {
        self.get_or_try_init_scoped(CacheScope::default(), init)
    }

    /// A failed initializer leaves no value. Waiting callers retry in order under
    /// the same slot guard. Eviction detaches the slot even during initialization.
    pub fn get_or_try_init_scoped<T: Send + Sync + 'static, F: FnOnce() -> Result<Arc<T>>>(
        &self,
        scope: CacheScope,
        init: F,
    ) -> Result<Arc<T>> {
        if let Some(value) = self.get_scoped(scope) {
            return Ok(value);
        }
        let key = (TypeId::of::<T>(), scope);
        let slot = self
            .slots
            .write()
            .map_err(|_| poisoned())?
            .entry(key)
            .or_default()
            .clone();
        let _building = slot
            .building
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(value) = slot.ready.get() {
            return value
                .clone()
                .downcast()
                .map_err(|_| Error::Internal("cache type mismatch".into()));
        }
        match init() {
            Ok(value) => {
                slot.ready
                    .set(value.clone())
                    .map_err(|_| Error::Internal("cache already populated".into()))?;
                tg_core::ExecutionWork::cache_published();
                Ok(value)
            }
            Err(err) => {
                let mut map = self.slots.write().map_err(|_| poisoned())?;
                // With no waiters only the map and this function own the slot.
                if Arc::strong_count(&slot) == 2
                    && map.get(&key).is_some_and(|s| Arc::ptr_eq(s, &slot))
                {
                    map.remove(&key);
                }
                Err(err)
            }
        }
    }

    pub fn remove<T: Send + Sync + 'static>(&self) -> bool {
        let key = (TypeId::of::<T>(), CacheScope::default());
        let removed = self.slots.write().ok().and_then(|mut map| map.remove(&key));
        removed.is_some()
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.slots.write() {
            let entries = std::mem::take(&mut *guard);
            drop(guard);
            drop(entries);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
    };
    use std::thread;

    #[test]
    fn concurrent_readers_share_one_successful_build() {
        let cache = BackendCache::new();
        let readers = Barrier::new(16);
        let attempts = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    readers.wait();
                    let result = cache
                        .get_or_try_init(|| {
                            attempts.fetch_add(1, Ordering::Relaxed);
                            // Another key can be initialized without waiting for this builder.
                            cache.get_or_try_init(|| Ok(Arc::new(1u32)))?;
                            thread::sleep(std::time::Duration::from_millis(10));
                            Ok(Arc::new(42usize))
                        })
                        .unwrap();
                    assert_eq!(*result, 42);
                });
            }
        });
        assert_eq!(attempts.load(Ordering::Relaxed), 1);
        assert_eq!(cache.len(), 2);
        assert!(!cache.has_device_entries());
    }

    #[test]
    fn scoped_retry_holds_one_reservation_until_the_last_reader() -> Result<()> {
        use tg_core::{Reservation, Resource, ResourceBudget};
        let cache = BackendCache::new();
        let device = Resource::Device(0);
        // Exactly one projection fits below the 80% watermark. The device
        // quota is real, but no physical GPU is required for this test.
        let budget = ResourceBudget::new("cache-test", [(device, 1280)]);
        let key = CacheScope {
            device: Some(("wgpu", 0)),
            layout: CacheLayout::Csr,
            precision_bits: 32,
            ..Default::default()
        };
        let readers = Barrier::new(16);
        let attempts = AtomicUsize::new(0);
        let results = thread::scope(|scope| {
            let handles: Vec<_> = (0..16)
                .map(|_| {
                    scope.spawn(|| {
                        readers.wait();
                        cache.get_or_try_init_scoped(key, || {
                            let lease = budget.reserve(&[(device, 1024)])?;
                            if attempts.fetch_add(1, Ordering::Relaxed) == 0 {
                                return Err(Error::Internal("injected upload failure".into()));
                            }
                            Ok(Arc::new(lease))
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(attempts.load(Ordering::Relaxed), 2);
        let pinned = cache.get_scoped::<Reservation>(key).unwrap();
        let mut failed = 0;
        for result in results {
            match result {
                Ok(value) => assert!(Arc::ptr_eq(&pinned, &value)),
                Err(Error::Internal(reason)) if reason == "injected upload failure" => failed += 1,
                Err(other) => return Err(other),
            }
        }
        assert_eq!(failed, 1);
        assert_eq!(budget.usage(device)?.peak_bytes, 1024);
        cache.clear();
        assert!(cache.get_scoped::<Reservation>(key).is_none());
        assert_eq!(budget.usage(device)?.reserved_bytes, 1024);
        drop(pinned);
        assert_eq!(budget.usage(device)?.reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn failed_initialization_can_retry_without_cross_scope_hits() {
        let cache = BackendCache::new();
        let base = CacheScope {
            device: Some(("wgpu", 0)),
            layout: CacheLayout::Csr,
            precision_bits: 32,
            ..Default::default()
        };
        assert!(
            cache
                .get_or_try_init_scoped::<u64, _>(base, || Err(Error::Internal(
                    "injected device failure".into()
                )))
                .is_err()
        );
        assert!(cache.slots.read().unwrap().is_empty());
        let pinned = cache
            .get_or_try_init_scoped(base, || Ok(Arc::new(17u64)))
            .unwrap();
        assert!(cache.has_device_entries());
        for scope in [
            CacheScope {
                device: Some(("wgpu", 1)),
                ..base
            },
            CacheScope {
                device: Some(("cuda", 0)),
                ..base
            },
            CacheScope {
                layout: CacheLayout::Csc,
                ..base
            },
            CacheScope {
                precision_bits: 16,
                ..base
            },
            CacheScope {
                partition_version: 1,
                ..base
            },
            CacheScope {
                feature_version: Some(1),
                ..base
            },
            CacheScope {
                layout: CacheLayout::Undirected {
                    policy: "max-with-loops",
                },
                ..base
            },
            CacheScope {
                layout: CacheLayout::Undirected {
                    policy: "sum-no-loops",
                },
                ..base
            },
        ] {
            assert!(cache.get_scoped::<u64>(scope).is_none());
            cache
                .get_or_try_init_scoped(scope, || Ok(Arc::new(13u64)))
                .unwrap();
        }
        assert_eq!(cache.len(), 9);
        assert!(Arc::ptr_eq(
            &pinned,
            &cache.get_scoped::<u64>(base).unwrap()
        ));
        cache.clear();
        assert_eq!(*pinned, 17);
        assert!(!cache.has_device_entries());
    }
}
